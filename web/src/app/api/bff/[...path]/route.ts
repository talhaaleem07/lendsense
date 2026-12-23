import { NextRequest, NextResponse } from "next/server";
import { callUpstreamApi, fetchUpstreamStream } from "@/lib/api-server";
import {
  buildSafeErrorEnvelope,
  clearSessionCookie,
  extractVisitorIpFromHeaders,
  filterQueryString,
  matchBffRoute,
  sanitizeRequestId,
  validateCsrfRequest,
} from "@/lib/bff-security";
import { MAX_BFF_UPLOAD_BYTES, SESSION_COOKIE_NAME } from "@/lib/constants";

export const maxDuration = 60;

const MULTIPART_OVERHEAD_LIMIT = MAX_BFF_UPLOAD_BYTES + 128 * 1024;
const JSON_BODY_LIMIT = 256 * 1024;

async function readStreamWithLimit(
  stream: ReadableStream<Uint8Array> | null,
  maxBytes: number
): Promise<{ ok: true; buffer: ArrayBuffer } | { ok: false }> {
  if (!stream) {
    return { ok: true, buffer: new ArrayBuffer(0) };
  }
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        return { ok: false };
      }
      chunks.push(value);
    }
  } catch {
    return { ok: false };
  }

  const combined = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    combined.set(c, offset);
    offset += c.byteLength;
  }
  return { ok: true, buffer: combined.buffer };
}

async function handleBff(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  const reqId = sanitizeRequestId(request.headers.get("x-request-id"));
  const { path } = await context.params;
  const matched = matchBffRoute(request.method, path ?? []);

  if (!matched) {
    return NextResponse.json(
      buildSafeErrorEnvelope("not_found", "Requested BFF endpoint is not exposed.", reqId),
      {
        status: 404,
        headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
      }
    );
  }

  if (request.method !== "GET") {
    const csrf = validateCsrfRequest(request);
    if (!csrf.ok) {
      return NextResponse.json(
        buildSafeErrorEnvelope("csrf_rejected", csrf.reason, reqId),
        {
          status: 403,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }
  }

  const token = request.cookies.get(SESSION_COOKIE_NAME)?.value ?? null;
  if (matched.requiresAuth && !token) {
    const res = NextResponse.json(
      buildSafeErrorEnvelope("unauthorized", "Missing authentication session.", reqId),
      {
        status: 401,
        headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
      }
    );
    clearSessionCookie(res);
    return res;
  }

  const query = filterQueryString(new URL(request.url).searchParams, matched.allowedQueryKeys);
  const upstreamPath = `${matched.upstreamPath}${query}`;

  if (matched.isBinaryStream) {
    try {
      const streamRes = await fetchUpstreamStream(upstreamPath, {
        method: request.method,
        token,
        timeoutMs: matched.timeoutMs,
        requestId: reqId,
        clientIp: extractVisitorIpFromHeaders(request.headers),
      });
      if (!streamRes.ok) {
        let errJson: unknown = null;
        try {
          errJson = await streamRes.json();
        } catch {
          errJson = null;
        }
        const safeErr = buildSafeErrorEnvelope(
          streamRes.status === 404
            ? "not_found"
            : streamRes.status === 403
              ? "forbidden"
              : streamRes.status === 401
                ? "unauthorized"
                : "invalid_state",
          typeof errJson === "object" &&
            errJson !== null &&
            "error" in errJson &&
            typeof (errJson as { error?: { message?: unknown } }).error?.message === "string"
            ? (errJson as { error: { message: string } }).error.message
            : "Unable to stream requested document.",
          reqId
        );
        return NextResponse.json(safeErr, {
          status: streamRes.status,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        });
      }
      const headers = new Headers({
        "Content-Type": streamRes.headers.get("content-type") ?? "application/pdf",
        "Content-Disposition": streamRes.headers.get("content-disposition") ?? 'inline; filename="document.pdf"',
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox",
        "Cache-Control": "no-store",
        "X-Request-ID": streamRes.headers.get("x-request-id") ?? reqId,
      });
      return new NextResponse(streamRes.body, { status: streamRes.status, headers });
    } catch {
      return NextResponse.json(
        buildSafeErrorEnvelope("backend_unreachable", "Unable to stream document from backend.", reqId),
        { status: 503, headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" } }
      );
    }
  }

  let upstreamBody: BodyInit | null = null;
  const upstreamHeaders: Record<string, string> = {};

  if (matched.isMultipartUpload) {
    const contentLengthHeader = request.headers.get("content-length");
    if (contentLengthHeader) {
      const declaredLen = Number.parseInt(contentLengthHeader, 10);
      if (Number.isFinite(declaredLen) && declaredLen > MULTIPART_OVERHEAD_LIMIT) {
        return NextResponse.json(
          buildSafeErrorEnvelope(
            "payload_too_large",
            "Uploaded file exceeds the 2 MB maximum limit.",
            reqId
          ),
          {
            status: 413,
            headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
          }
        );
      }
    }

    const contentType = request.headers.get("content-type") ?? "";
    if (!contentType.toLowerCase().includes("multipart/form-data")) {
      return NextResponse.json(
        buildSafeErrorEnvelope(
          "unsupported_media_type",
          "Expected multipart/form-data upload.",
          reqId
        ),
        {
          status: 415,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }

    const bounded = await readStreamWithLimit(request.body, MULTIPART_OVERHEAD_LIMIT);
    if (!bounded.ok) {
      return NextResponse.json(
        buildSafeErrorEnvelope(
          "payload_too_large",
          "Uploaded file exceeds the 2 MB maximum limit.",
          reqId
        ),
        {
          status: 413,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }

    let form: FormData;
    try {
      form = await new Response(bounded.buffer, {
        headers: { "content-type": contentType },
      }).formData();
    } catch {
      return NextResponse.json(
        buildSafeErrorEnvelope("validation_error", "Malformed multipart upload payload.", reqId),
        {
          status: 422,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }

    const fileEntry = form.get("file");
    if (!(fileEntry instanceof File)) {
      return NextResponse.json(
        buildSafeErrorEnvelope("validation_error", "A PDF file field is required.", reqId),
        {
          status: 422,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }
    if (fileEntry.size === 0) {
      return NextResponse.json(
        buildSafeErrorEnvelope("validation_error", "Uploaded file is empty.", reqId),
        {
          status: 422,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }
    if (fileEntry.size > MAX_BFF_UPLOAD_BYTES) {
      return NextResponse.json(
        buildSafeErrorEnvelope(
          "payload_too_large",
          "Uploaded file exceeds the BFF maximum size limit.",
          reqId
        ),
        {
          status: 413,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }

    const outgoingForm = new FormData();
    outgoingForm.append("file", fileEntry, fileEntry.name || "salary_slip.pdf");
    upstreamBody = outgoingForm;
  } else if (request.method !== "GET") {
    const bounded = await readStreamWithLimit(request.body, JSON_BODY_LIMIT);
    if (!bounded.ok) {
      return NextResponse.json(
        buildSafeErrorEnvelope("payload_too_large", "JSON request payload is too large.", reqId),
        {
          status: 413,
          headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
        }
      );
    }
    if (bounded.buffer.byteLength > 0) {
      upstreamHeaders["Content-Type"] = "application/json";
      upstreamBody = bounded.buffer;
    }
  }

  const upstream = await callUpstreamApi(upstreamPath, {
    method: request.method,
    token,
    headers: upstreamHeaders,
    body: upstreamBody,
    timeoutMs: matched.timeoutMs,
    requestId: reqId,
    clientIp: extractVisitorIpFromHeaders(request.headers),
  });

  const respHeaders: Record<string, string> = {
    "X-Request-ID": upstream.requestId,
    "Cache-Control": "no-store",
  };
  if (upstream.retryAfter) {
    respHeaders["Retry-After"] = upstream.retryAfter;
  }
  if (upstream.xCache) {
    respHeaders["X-Cache"] = upstream.xCache;
  }

  const response = NextResponse.json(upstream.data, {
    status: upstream.status,
    headers: respHeaders,
  });
  if (upstream.status === 401) {
    clearSessionCookie(response);
  }
  return response;
}

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  return handleBff(request, context);
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  return handleBff(request, context);
}

export async function PUT(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  return handleBff(request, context);
}

export async function PATCH(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  return handleBff(request, context);
}

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  return handleBff(request, context);
}
