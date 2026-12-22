import { NextRequest, NextResponse } from "next/server";
import { callUpstreamApi } from "@/lib/api-server";
import {
  buildSafeErrorEnvelope,
  clearSessionCookie,
  extractVisitorIpFromHeaders,
  sanitizeRequestId,
} from "@/lib/bff-security";
import { SESSION_COOKIE_NAME } from "@/lib/constants";
import { OfficerProfileSchema } from "@/lib/schemas";

export const maxDuration = 15;

export async function GET(request: NextRequest): Promise<NextResponse> {
  const reqId = sanitizeRequestId(request.headers.get("x-request-id"));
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

  const upstream = await callUpstreamApi("/auth/me", {
    method: "GET",
    token,
    timeoutMs: 15_000,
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
    const res = NextResponse.json(upstream.data, {
      status: upstream.status,
      headers: errHeaders,
    });
    if (upstream.status === 401) {
      clearSessionCookie(res);
    }
    return res;
  }

  const parsed = OfficerProfileSchema.safeParse(upstream.data);
  if (!parsed.success) {
    console.error("[lendsense-bff] invalid_upstream_response:auth_me");
    return NextResponse.json(
      buildSafeErrorEnvelope(
        "invalid_upstream_response",
        "Unexpected profile response format from backend.",
        upstream.requestId
      ),
      {
        status: 502,
        headers: { "X-Request-ID": upstream.requestId, "Cache-Control": "no-store" },
      }
    );
  }

  return NextResponse.json(parsed.data, {
    status: 200,
    headers: {
      "X-Request-ID": upstream.requestId,
      "Cache-Control": "no-store",
    },
  });
}
