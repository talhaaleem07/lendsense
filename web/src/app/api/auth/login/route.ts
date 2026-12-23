import { NextRequest, NextResponse } from "next/server";
import { callUpstreamApi } from "@/lib/api-server";
import {
  applySessionCookie,
  buildSafeErrorEnvelope,
  extractVisitorIpFromHeaders,
  sanitizeRequestId,
  validateCsrfRequest,
} from "@/lib/bff-security";
import {
  BffSessionResponseSchema,
  LoginRequestSchema,
  UpstreamLoginResponseSchema,
} from "@/lib/schemas";

export const maxDuration = 30;

export async function POST(request: NextRequest): Promise<NextResponse> {
  const reqId = sanitizeRequestId(request.headers.get("x-request-id"));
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

  let rawBody: unknown;
  try {
    rawBody = await request.json();
  } catch {
    return NextResponse.json(
      buildSafeErrorEnvelope("validation_error", "Malformed JSON request body.", reqId),
      {
        status: 422,
        headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
      }
    );
  }

  const parsedInput = LoginRequestSchema.safeParse(rawBody);
  if (!parsedInput.success) {
    return NextResponse.json(
      buildSafeErrorEnvelope("validation_error", "Valid email and password are required.", reqId),
      {
        status: 422,
        headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
      }
    );
  }

  const upstream = await callUpstreamApi("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(parsedInput.data),
    timeoutMs: 30_000,
    requestId: reqId,
    clientIp: extractVisitorIpFromHeaders(request.headers),
  });

  if (!upstream.ok) {
    const errHeaders: Record<string, string> = {
      "X-Request-ID": upstream.requestId,
      "Cache-Control": "no-store",
    };
    if (upstream.retryAfter) {
      errHeaders["Retry-After"] = upstream.retryAfter;
    }
    return NextResponse.json(upstream.data, {
      status: upstream.status,
      headers: errHeaders,
    });
  }

  const tokenParsed = UpstreamLoginResponseSchema.safeParse(upstream.data);
  if (!tokenParsed.success) {
    console.error("[lendsense-bff] invalid_upstream_response:auth_login");
    return NextResponse.json(
      buildSafeErrorEnvelope(
        "invalid_upstream_response",
        "Authentication server returned an unexpected response.",
        upstream.requestId
      ),
      {
        status: 502,
        headers: { "X-Request-ID": upstream.requestId, "Cache-Control": "no-store" },
      }
    );
  }

  const up = tokenParsed.data;
  const expiresAt = new Date(Date.now() + up.expires_in * 1000).toISOString();
  const safeBody = BffSessionResponseSchema.parse({
    officerId: up.officer_id,
    email: up.email,
    fullName: up.full_name,
    role: up.role,
    mustChangePassword: up.must_change_password,
    expiresAt,
  });

  const response = NextResponse.json(safeBody, {
    status: 200,
    headers: {
      "X-Request-ID": upstream.requestId,
      "Cache-Control": "no-store",
    },
  });
  applySessionCookie(response, up.access_token, up.expires_in);
  return response;
}
