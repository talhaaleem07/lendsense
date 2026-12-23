import type { NextResponse } from "next/server";
import {
  ALLOWED_APPLICATION_ID_RE,
  ALLOWED_RULE_ID_RE,
  CSRF_HEADER_NAME,
  CSRF_HEADER_VALUE,
  SESSION_COOKIE_NAME,
} from "@/lib/constants";
import { ErrorResponseSchema, type ErrorResponse } from "@/lib/schemas";

const REQUEST_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "host",
  "cookie",
  "set-cookie",
]);

const SAFE_ERROR_CODES = new Set([
  "not_found",
  "invalid_state",
  "conflict",
  "payload_too_large",
  "unsupported_media_type",
  "validation_error",
  "too_short",
  "too_long",
  "missing_uppercase",
  "missing_special",
  "common_password",
  "invalid_format",
  "demo_document_rejected",
  "document_encrypted",
  "document_active_content",
  "document_no_text",
  "document_too_many_pages",
  "document_quota_exceeded",
  "document_scan_rejected",
  "decision_refused",
  "rate_limited",
  "daily_quota_reached",
  "gateway_required",
  "unauthorized",
  "forbidden",
  "service_unavailable",
  "timeout",
  "internal_error",
  "backend_unreachable",
  "upstream_timeout",
  "csrf_rejected",
  "invalid_upstream_response",
]);

const IPV4_RE = /^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$/;
const IPV6_RE = /^[0-9a-fA-F:]{2,45}$/;

function isValidIpLiteral(candidate: string): boolean {
  if (IPV4_RE.test(candidate)) return true;
  if (candidate.includes(":") && IPV6_RE.test(candidate) && candidate.split(":").length >= 3) {
    return true;
  }
  return false;
}

function isPublicIp(ip: string): boolean {
  if (IPV4_RE.test(ip)) {
    const parts = ip.split(".").map((n) => Number(n));
    const a = parts[0] ?? 0;
    const b = parts[1] ?? 0;
    if (a === 10 || a === 127 || a === 0) return false;
    if (a === 169 && b === 254) return false;
    if (a === 172 && b >= 16 && b <= 31) return false;
    if (a === 192 && b === 168) return false;
    if (a === 100 && b >= 64 && b <= 127) return false;
    return true;
  }
  const low = ip.toLowerCase();
  if (low === "::1" || low === "::" || low.startsWith("fe80:") || low.startsWith("fc") || low.startsWith("fd")) {
    return false;
  }
  return true;
}

/**
 * Extract visitor IP from Vercel/proxy headers:
 * leftmost valid public IP in x-forwarded-for, else x-real-ip if valid.
 */
export function extractVisitorIpFromHeaders(headers: Headers): string | null {
  const xff = (headers.get("x-forwarded-for") ?? "").trim();
  if (xff) {
    const parts = xff.split(",").map((p) => p.trim()).filter(Boolean);
    for (const part of parts) {
      if (isValidIpLiteral(part) && isPublicIp(part)) {
        return part;
      }
    }
    for (const part of parts) {
      if (isValidIpLiteral(part)) {
        return part;
      }
    }
  }
  const xReal = (headers.get("x-real-ip") ?? "").trim();
  if (xReal && isValidIpLiteral(xReal)) {
    return xReal;
  }
  return null;
}

export function sanitizeRequestId(candidate: string | null | undefined): string {
  if (candidate) {
    const trimmed = candidate.trim();
    if (REQUEST_ID_RE.test(trimmed)) {
      return trimmed;
    }
  }
  return crypto.randomUUID();
}

export function sanitizeNextPath(candidate: string | null | undefined): string {
  if (!candidate) {
    return "/applications";
  }
  const trimmed = candidate.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > 200 ||
    !trimmed.startsWith("/") ||
    trimmed.startsWith("//") ||
    trimmed.includes("\\") ||
    trimmed.includes("\r") ||
    trimmed.includes("\n") ||
    trimmed.startsWith("/api/") ||
    trimmed.startsWith("/login")
  ) {
    return "/applications";
  }
  return trimmed;
}

export interface BffRouteMatch {
  upstreamPath: string;
  requiresAuth: boolean;
  isMultipartUpload: boolean;
  isBinaryStream?: boolean;
  allowedQueryKeys: readonly string[];
  timeoutMs: number;
}

/**
 * Strict method + path allow-list for /api/bff/[...path].
 * Auth routes (/auth/*) are deliberately excluded here and handled only by /api/auth/*.
 */
export function matchBffRoute(
  method: string,
  rawSegments: string[]
): BffRouteMatch | null {
  const m = method.toUpperCase();
  const segments = rawSegments.map((s) => s.trim());
  if (segments.some((s) => !s || s === "." || s === ".." || s.includes("/"))) {
    return null;
  }

  if (
    m === "POST" &&
    segments.length === 2 &&
    segments[0] === "auth" &&
    (segments[1] === "accept-invite" ||
      segments[1] === "forgot-password" ||
      segments[1] === "reset-password")
  ) {
    return {
      upstreamPath: `/auth/${segments[1]}`,
      requiresAuth: false,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 15_000,
    };
  }

  if (m === "GET" && segments.length === 1 && segments[0] === "health") {
    return {
      upstreamPath: "/health",
      requiresAuth: false,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 12_000,
    };
  }

  if (m === "GET" && segments.length === 1 && segments[0] === "config") {
    return {
      upstreamPath: "/config",
      requiresAuth: false,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 12_000,
    };
  }

  if (segments.length === 1 && segments[0] === "applications") {
    if (m === "GET") {
      return {
        upstreamPath: "/applications",
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: ["status", "my_queue", "q", "zone", "sort", "limit", "offset"],
        timeoutMs: 25_000,
      };
    }
    if (m === "POST") {
      return {
        upstreamPath: "/applications",
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
    return null;
  }

  if (segments.length === 2 && segments[0] === "applications") {
    const appId = segments[1]!;
    if (!ALLOWED_APPLICATION_ID_RE.test(appId)) {
      return null;
    }
    if (m === "GET") {
      return {
        upstreamPath: `/applications/${encodeURIComponent(appId)}`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
    return null;
  }

  if (
    m === "GET" &&
    segments.length === 5 &&
    segments[0] === "applications" &&
    ALLOWED_APPLICATION_ID_RE.test(segments[1]!) &&
    segments[2] === "documents" &&
    /^\d{1,4}$/.test(segments[3]!) &&
    segments[4] === "file"
  ) {
    return {
      upstreamPath: `/applications/${encodeURIComponent(segments[1]!)}/documents/${encodeURIComponent(segments[3]!)}/file`,
      requiresAuth: true,
      isMultipartUpload: false,
      isBinaryStream: true,
      allowedQueryKeys: [],
      timeoutMs: 30_000,
    };
  }

  if (segments.length === 3 && segments[0] === "applications") {
    const appId = segments[1]!;
    const sub = segments[2]!;
    if (!ALLOWED_APPLICATION_ID_RE.test(appId)) {
      return null;
    }
    const base = `/applications/${encodeURIComponent(appId)}`;
    if (m === "POST" && sub === "documents") {
      return {
        upstreamPath: `${base}/documents`,
        requiresAuth: true,
        isMultipartUpload: true,
        allowedQueryKeys: [],
        timeoutMs: 40_000,
      };
    }
    if (m === "POST" && sub === "score") {
      return {
        upstreamPath: `${base}/score`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: ["force", "wait"],
        timeoutMs: 130_000,
      };
    }
    if (m === "GET" && sub === "review") {
      return {
        upstreamPath: `${base}/review`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
    if (m === "POST" && sub === "decision") {
      return {
        upstreamPath: `${base}/decision`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 45_000,
      };
    }
    if (m === "GET" && sub === "audit") {
      return {
        upstreamPath: `${base}/audit`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
    return null;
  }

  if (m === "GET" && segments[0] === "policy" && segments[1] === "rules") {
    if (segments.length === 2) {
      return {
        upstreamPath: "/policy/rules",
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 15_000,
      };
    }
    if (segments.length === 3 && ALLOWED_RULE_ID_RE.test(segments[2]!)) {
      return {
        upstreamPath: `/policy/rules/${encodeURIComponent(segments[2]!)}`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 15_000,
      };
    }
    return null;
  }

  if (
    segments.length === 2 &&
    segments[0] === "admin" &&
    segments[1] === "users" &&
    (m === "GET" || m === "POST")
  ) {
    return {
      upstreamPath: "/admin/users",
      requiresAuth: true,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 25_000,
    };
  }

  if (
    segments.length === 4 &&
    segments[0] === "admin" &&
    segments[1] === "users" &&
    /^[A-Za-z0-9_-]{2,64}$/.test(segments[2]!)
  ) {
    const uid = encodeURIComponent(segments[2]!);
    const action = segments[3]!;
    if (
      m === "POST" &&
      (action === "resend-invite" || action === "deactivate" || action === "reactivate")
    ) {
      return {
        upstreamPath: `/admin/users/${uid}/${action}`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
    if (m === "PATCH" && action === "role") {
      return {
        upstreamPath: `/admin/users/${uid}/role`,
        requiresAuth: true,
        isMultipartUpload: false,
        allowedQueryKeys: [],
        timeoutMs: 25_000,
      };
    }
  }

  if (
    m === "GET" &&
    segments.length === 3 &&
    segments[0] === "admin" &&
    segments[1] === "audit" &&
    segments[2] === "verify"
  ) {
    return {
      upstreamPath: "/admin/audit/verify",
      requiresAuth: true,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 25_000,
    };
  }

  if (
    m === "GET" &&
    segments.length === 2 &&
    segments[0] === "admin" &&
    (segments[1] === "metrics" || segments[1] === "drift")
  ) {
    return {
      upstreamPath: `/admin/${segments[1]}`,
      requiresAuth: true,
      isMultipartUpload: false,
      allowedQueryKeys: [],
      timeoutMs: 25_000,
    };
  }

  return null;
}

export function filterQueryString(
  searchParams: URLSearchParams,
  allowedKeys: readonly string[]
): string {
  if (allowedKeys.length === 0) {
    return "";
  }
  const out = new URLSearchParams();
  for (const key of allowedKeys) {
    const val = searchParams.get(key);
    if (val !== null && val !== "") {
      out.set(key, val);
    }
  }
  const qs = out.toString();
  return qs ? `?${qs}` : "";
}

export function stripHopByHopHeaders(source: Headers): Headers {
  const cleaned = new Headers();
  source.forEach((value, key) => {
    if (!HOP_BY_HOP_HEADERS.has(key.toLowerCase())) {
      cleaned.set(key, value);
    }
  });
  return cleaned;
}

export function validateCsrfRequest(request: Request): { ok: true } | { ok: false; reason: string } {
  const customHeader = request.headers.get(CSRF_HEADER_NAME);
  if (customHeader !== CSRF_HEADER_VALUE) {
    return { ok: false, reason: "Missing or invalid X-Requested-With header." };
  }

  const secFetchSite = request.headers.get("sec-fetch-site");
  if (secFetchSite && secFetchSite !== "same-origin") {
    return { ok: false, reason: "Cross-site Sec-Fetch-Site rejected." };
  }

  const origin = request.headers.get("origin");
  if (!origin && secFetchSite !== "same-origin") {
    return { ok: false, reason: "Missing Origin or Sec-Fetch-Site header." };
  }

  if (origin) {
    const hostHeader =
      request.headers.get("x-forwarded-host") ??
      request.headers.get("host") ??
      new URL(request.url).host;
    const protoHeader =
      request.headers.get("x-forwarded-proto") ??
      new URL(request.url).protocol.replace(/:$/, "");
    const primaryHost = hostHeader.split(",")[0]?.trim() ?? "";
    const primaryProto = protoHeader.split(",")[0]?.trim() || "http";
    const expectedOrigin = `${primaryProto}://${primaryHost}`;
    const urlOrigin = new URL(request.url).origin;
    if (origin !== expectedOrigin && origin !== urlOrigin) {
      return { ok: false, reason: "Cross-origin Origin header rejected." };
    }
  }

  return { ok: true };
}

export function buildSessionCookieOptions(maxAgeSeconds: number, isProduction = process.env.NODE_ENV === "production") {
  const boundedMaxAge = Math.max(1, Math.floor(maxAgeSeconds));
  return {
    name: SESSION_COOKIE_NAME,
    httpOnly: true,
    secure: isProduction,
    sameSite: "strict" as const,
    path: "/",
    maxAge: boundedMaxAge,
  };
}

export function applySessionCookie(
  response: NextResponse,
  token: string,
  expiresInSeconds: number
): void {
  const opts = buildSessionCookieOptions(expiresInSeconds);
  response.cookies.set(opts.name, token, {
    httpOnly: opts.httpOnly,
    secure: opts.secure,
    sameSite: opts.sameSite,
    path: opts.path,
    maxAge: opts.maxAge,
  });
}

export function clearSessionCookie(response: NextResponse): void {
  const isProd = process.env.NODE_ENV === "production";
  response.cookies.set(SESSION_COOKIE_NAME, "", {
    httpOnly: true,
    secure: isProd,
    sameSite: "strict",
    path: "/",
    maxAge: 0,
  });
}

export function buildSafeErrorEnvelope(
  code: string,
  message: string,
  requestId: string,
  details?: unknown
): ErrorResponse {
  const safeCode = SAFE_ERROR_CODES.has(code) ? code : "internal_error";
  return {
    error: {
      code: safeCode,
      message,
      ...(details !== undefined ? { details } : {}),
      request_id: requestId,
    },
  };
}

export function mapUpstreamErrorPayload(
  status: number,
  rawBody: unknown,
  requestId: string
): ErrorResponse {
  const parsed = ErrorResponseSchema.safeParse(rawBody);
  if (parsed.success) {
    return {
      error: {
        code: SAFE_ERROR_CODES.has(parsed.data.error.code)
          ? parsed.data.error.code
          : "internal_error",
        message: parsed.data.error.message,
        ...(parsed.data.error.details !== undefined
          ? { details: parsed.data.error.details }
          : {}),
        request_id: parsed.data.error.request_id || requestId,
      },
    };
  }
  const fallbackMessage =
    status === 401
      ? "Authentication required."
      : status === 403
      ? "Operation not permitted for this role."
      : status === 404
      ? "Requested resource was not found."
      : status === 413
      ? "Uploaded payload exceeds the 2 MB limit."
      : status === 429
      ? "Rate limit exceeded. Try again later."
      : status >= 500
      ? "Upstream service is temporarily unavailable."
      : "Request could not be processed.";
  const fallbackCode =
    status === 401
      ? "unauthorized"
      : status === 403
      ? "forbidden"
      : status === 404
      ? "not_found"
      : status === 413
      ? "payload_too_large"
      : status === 429
      ? "rate_limited"
      : "service_unavailable";
  return buildSafeErrorEnvelope(fallbackCode, fallbackMessage, requestId);
}
