import { NextResponse, type NextRequest } from "next/server";
import { sanitizeNextPath } from "@/lib/bff-security";
import { SESSION_COOKIE_NAME } from "@/lib/constants";
import { getApiBaseUrl } from "@/lib/env.server";
import { OfficerProfileSchema } from "@/lib/schemas";

export interface RoleCheckResult {
  status: number;
  role: string | null;
}

export type RoleVerifier = (token: string) => Promise<RoleCheckResult>;

async function defaultVerifyOfficer(token: string): Promise<RoleCheckResult> {
  try {
    const res = await fetch(`${getApiBaseUrl()}/auth/me`, {
      method: "GET",
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
      signal: AbortSignal.timeout(8_000),
    });
    if (!res.ok) {
      return { status: res.status, role: null };
    }
    const raw = await res.json();
    const parsed = OfficerProfileSchema.safeParse(raw);
    if (!parsed.success) {
      return { status: 502, role: null };
    }
    return { status: 200, role: parsed.data.role };
  } catch {
    return { status: 503, role: null };
  }
}

export function generateCspNonce(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  let bin = "";
  for (const b of bytes) {
    bin += String.fromCharCode(b);
  }
  return btoa(bin);
}

export function buildContentSecurityPolicy(nonce: string, isProd: boolean): string {
  const scriptSrc = isProd
    ? `script-src 'self' 'nonce-${nonce}'`
    : `script-src 'self' 'nonce-${nonce}' 'unsafe-eval'`;
  const styleSrc = isProd ? "style-src 'self' 'unsafe-inline'" : "style-src 'self' 'unsafe-inline'";
  return [
    "default-src 'self'",
    scriptSrc,
    styleSrc,
    "img-src 'self' data:",
    "font-src 'self'",
    "connect-src 'self'",
    "frame-ancestors 'none'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
  ].join("; ");
}

function isStaticAsset(pathname: string): boolean {
  return (
    pathname.startsWith("/_next/") ||
    pathname.startsWith("/demo/") ||
    pathname === "/favicon.ico"
  );
}

function applySecurityHeaders(
  response: NextResponse,
  {
    nonce,
    pathname,
    hasSession,
    isProd,
  }: { nonce: string; pathname: string; hasSession: boolean; isProd: boolean }
): NextResponse {
  response.headers.set("Content-Security-Policy", buildContentSecurityPolicy(nonce, isProd));
  response.headers.set("X-Content-Type-Options", "nosniff");
  response.headers.set("Referrer-Policy", "no-referrer");
  response.headers.set("X-Frame-Options", "DENY");
  response.headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");

  const isAuthPageOrApi =
    pathname.startsWith("/api/") ||
    pathname === "/" ||
    pathname.startsWith("/applications") ||
    pathname.startsWith("/admin") ||
    hasSession;
  if (isAuthPageOrApi) {
    response.headers.set("Cache-Control", "no-store, no-cache, must-revalidate");
  }
  return response;
}

export async function handleProxyRequest(
  request: NextRequest,
  verifyOfficer: RoleVerifier = defaultVerifyOfficer
): Promise<NextResponse> {
  const { pathname, search } = request.nextUrl;
  if (isStaticAsset(pathname)) {
    return NextResponse.next();
  }

  const isProd = process.env.NODE_ENV === "production";
  const nonce = generateCspNonce();
  const sessionToken = request.cookies.get(SESSION_COOKIE_NAME)?.value ?? "";
  const hasSession = sessionToken.length > 0;

  if (pathname.startsWith("/api/")) {
    const reqHeaders = new Headers(request.headers);
    reqHeaders.set("x-nonce", nonce);
    const res = NextResponse.next({ request: { headers: reqHeaders } });
    return applySecurityHeaders(res, { nonce, pathname, hasSession, isProd });
  }

  if (pathname === "/accept-invite" || pathname === "/reset-password") {
    const reqHeaders = new Headers(request.headers);
    reqHeaders.set("x-nonce", nonce);
    const res = NextResponse.next({ request: { headers: reqHeaders } });
    return applySecurityHeaders(res, { nonce, pathname, hasSession, isProd });
  }

  if (pathname === "/login") {
    if (hasSession) {
      const check = await verifyOfficer(sessionToken);
      if (check.status === 200) {
        const dest = check.role === "admin" ? "/admin" : "/applications";
        const redirectRes = NextResponse.redirect(new URL(dest, request.url));
        return applySecurityHeaders(redirectRes, { nonce, pathname, hasSession, isProd });
      }
      if (check.status === 401) {
        const reqHeaders = new Headers(request.headers);
        reqHeaders.set("x-nonce", nonce);
        const res = NextResponse.next({ request: { headers: reqHeaders } });
        res.cookies.set(SESSION_COOKIE_NAME, "", {
          httpOnly: true,
          secure: isProd,
          sameSite: "strict",
          path: "/",
          maxAge: 0,
        });
        return applySecurityHeaders(res, { nonce, pathname, hasSession: false, isProd });
      }
    }
    const reqHeaders = new Headers(request.headers);
    reqHeaders.set("x-nonce", nonce);
    const res = NextResponse.next({ request: { headers: reqHeaders } });
    return applySecurityHeaders(res, { nonce, pathname, hasSession, isProd });
  }

  if (!hasSession) {
    const targetNext = sanitizeNextPath(`${pathname}${search}`);
    const loginUrl = new URL("/login", request.url);
    if (targetNext !== "/applications") {
      loginUrl.searchParams.set("next", targetNext);
    }
    const redirectRes = NextResponse.redirect(loginUrl);
    return applySecurityHeaders(redirectRes, { nonce, pathname, hasSession: false, isProd });
  }

  // Admin-only routes are enforced by upstream role before SSR
  if (pathname.startsWith("/admin")) {
    const check = await verifyOfficer(sessionToken);
    if (check.status === 401) {
      const loginUrl = new URL("/login?reason=expired", request.url);
      const redirectRes = NextResponse.redirect(loginUrl);
      redirectRes.cookies.set(SESSION_COOKIE_NAME, "", {
        httpOnly: true,
        secure: isProd,
        sameSite: "strict",
        path: "/",
        maxAge: 0,
      });
      return applySecurityHeaders(redirectRes, { nonce, pathname, hasSession: false, isProd });
    }
    if (check.status === 200 && check.role !== "admin") {
      const redirectRes = NextResponse.redirect(new URL("/applications", request.url));
      return applySecurityHeaders(redirectRes, { nonce, pathname, hasSession, isProd });
    }
  }

  const reqHeaders = new Headers(request.headers);
  reqHeaders.set("x-nonce", nonce);
  const res = NextResponse.next({ request: { headers: reqHeaders } });
  return applySecurityHeaders(res, { nonce, pathname, hasSession, isProd });
}

export async function proxy(request: NextRequest): Promise<NextResponse> {
  return handleProxyRequest(request);
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico|demo/).*)"],
};
