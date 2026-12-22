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

export const maxDuration = 15;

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
  if (token) {
    await callUpstreamApi("/auth/logout", {
      method: "POST",
      token,
      timeoutMs: 15_000,
      requestId: reqId,
      clientIp: extractVisitorIpFromHeaders(request.headers),
    });
  }

  const response = NextResponse.json(
    { loggedOut: true },
    {
      status: 200,
      headers: {
        "X-Request-ID": reqId,
        "Cache-Control": "no-store",
      },
    }
  );
  clearSessionCookie(response);
  return response;
}
