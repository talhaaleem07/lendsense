import { NextRequest, NextResponse } from "next/server";
import { callUpstreamApi } from "@/lib/api-server";
import {
  buildSafeErrorEnvelope,
  clearSessionCookie,
  extractVisitorIpFromHeaders,
  sanitizeRequestId,
  validateCsrfRequest,
} from "@/lib/bff-security";
import { SESSION_COOKIE_NAME } from "@/lib/constants";
import { ChangePasswordRequestSchema, ChangePasswordResponseSchema } from "@/lib/schemas";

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

  const token = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  if (!token) {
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

  const parsedInput = ChangePasswordRequestSchema.safeParse(rawBody);
  if (!parsedInput.success) {
    return NextResponse.json(
      buildSafeErrorEnvelope("validation_error", "Current and new passwords are required.", reqId),
      {
        status: 422,
        headers: { "X-Request-ID": reqId, "Cache-Control": "no-store" },
      }
    );
  }

  const upstream = await callUpstreamApi("/auth/change-password", {
    method: "POST",
    token,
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

  const parsed = ChangePasswordResponseSchema.safeParse(upstream.data);
  if (!parsed.success) {
    console.error("[lendsense-bff] invalid_upstream_response:auth_change_password");
    return NextResponse.json(
      buildSafeErrorEnvelope(
        "invalid_upstream_response",
        "Unexpected password-change response from backend.",
        upstream.requestId
      ),
      {
        status: 502,
        headers: { "X-Request-ID": upstream.requestId, "Cache-Control": "no-store" },
      }
    );
  }

  const res = NextResponse.json(parsed.data, {
    status: 200,
    headers: {
      "X-Request-ID": upstream.requestId,
      "Cache-Control": "no-store",
    },
  });
  clearSessionCookie(res);
  return res;
}
