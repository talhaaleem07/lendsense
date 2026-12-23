// @vitest-environment node
import { describe, expect, it, vi } from "vitest";
import { http, HttpResponse } from "msw";
import { NextRequest } from "next/server";
import { server } from "@/test/setup";
import {
  buildSessionCookieOptions,
  matchBffRoute,
  validateCsrfRequest,
} from "@/lib/bff-security";
import { CSRF_HEADER_NAME, CSRF_HEADER_VALUE, MAX_BFF_UPLOAD_BYTES, SESSION_COOKIE_NAME } from "@/lib/constants";
import { POST as loginPost } from "@/app/api/auth/login/route";
import { POST as logoutPost } from "@/app/api/auth/logout/route";
import { GET as meGet } from "@/app/api/auth/me/route";
import { GET as bffGet, POST as bffPost, DELETE as bffDelete } from "@/app/api/bff/[...path]/route";
import { ApplicationDetailSchema, safeParseApiPayload } from "@/lib/schemas";

const TEST_ORIGIN = "http://localhost:3000";
const UPSTREAM_BASE = "http://127.0.0.1:8000";

function makeCsrfHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    origin: TEST_ORIGIN,
    "sec-fetch-site": "same-origin",
    [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
    ...extra,
  };
}

describe("BFF Allow-List, Session Cookies, CSRF, and Upstream Proxy Isolation", () => {
  it("enforces strict BFF method + path allow-list and rejects non-listed paths with 404", async () => {
    expect(matchBffRoute("GET", ["health"])?.upstreamPath).toBe("/health");
    expect(matchBffRoute("GET", ["applications"])?.upstreamPath).toBe("/applications");
    expect(matchBffRoute("POST", ["applications", "APP-123", "score"])?.upstreamPath).toBe(
      "/applications/APP-123/score"
    );
    expect(matchBffRoute("GET", ["policy", "rules"])?.upstreamPath).toBe("/policy/rules");
    expect(matchBffRoute("GET", ["policy", "rules", "R-4.8"])?.upstreamPath).toBe(
      "/policy/rules/R-4.8"
    );
    expect(matchBffRoute("GET", ["admin", "audit", "verify"])?.upstreamPath).toBe(
      "/admin/audit/verify"
    );

    // Non-listed paths & unsafe segments must be rejected
    expect(matchBffRoute("POST", ["auth", "login"])).toBeNull();
    expect(matchBffRoute("DELETE", ["applications", "APP-123"])).toBeNull();
    expect(matchBffRoute("GET", ["applications", "..", "secret"])).toBeNull();
    expect(matchBffRoute("GET", ["policy", "rules", "bad-id"])).toBeNull();

    const r1 = await bffGet(new NextRequest(`${TEST_ORIGIN}/api/bff/auth/login`), {
      params: Promise.resolve({ path: ["auth", "login"] }),
    });
    expect(r1.status).toBe(404);

    const r2 = await bffDelete(
      new NextRequest(`${TEST_ORIGIN}/api/bff/applications/APP-1`, {
        method: "DELETE",
        headers: makeCsrfHeaders(),
      }),
      { params: Promise.resolve({ path: ["applications", "APP-1"] }) }
    );
    expect(r2.status).toBe(404);
  });

  it("rejects missing CSRF custom header, cross-origin Origin, or cross-site Sec-Fetch-Site with 403", async () => {
    const missingCustom = validateCsrfRequest(
      new Request(`${TEST_ORIGIN}/api/auth/login`, {
        method: "POST",
        headers: { origin: TEST_ORIGIN, "sec-fetch-site": "same-origin" },
      })
    );
    expect(missingCustom.ok).toBe(false);

    const wrongOrigin = validateCsrfRequest(
      new Request(`${TEST_ORIGIN}/api/auth/login`, {
        method: "POST",
        headers: {
          origin: "https://attacker.example",
          [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
        },
      })
    );
    expect(wrongOrigin.ok).toBe(false);

    const crossSite = validateCsrfRequest(
      new Request(`${TEST_ORIGIN}/api/auth/login`, {
        method: "POST",
        headers: {
          origin: TEST_ORIGIN,
          "sec-fetch-site": "cross-site",
          [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
        },
      })
    );
    expect(crossSite.ok).toBe(false);

    const res403 = await bffPost(
      new NextRequest(`${TEST_ORIGIN}/api/bff/applications`, {
        method: "POST",
        headers: { origin: "https://evil.example", [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE },
        body: "{}",
      }),
      { params: Promise.resolve({ path: ["applications"] }) }
    );
    expect(res403.status).toBe(403);
    const body403 = await res403.json();
    expect(body403.error.code).toBe("csrf_rejected");
  });

  it("sets strict httpOnly cookie on login without exposing JWT to the browser response", async () => {
    const fakeUpstreamToken = "fake.jwt.payload.signature-only-for-test";
    server.use(
      http.post(`${UPSTREAM_BASE}/auth/login`, () =>
        HttpResponse.json({
          access_token: fakeUpstreamToken,
          token_type: "Bearer",
          expires_in: 1800,
          officer_id: "OFF-TEST-1",
          email: "officer1@example.test",
          full_name: "Officer One",
          role: "officer",
          must_change_password: false,
        })
      )
    );

    const req = new NextRequest(`${TEST_ORIGIN}/api/auth/login`, {
      method: "POST",
      headers: makeCsrfHeaders({ "content-type": "application/json" }),
      body: JSON.stringify({ email: "officer1@example.test", password: "test-only-password" }),
    });
    const res = await loginPost(req);
    expect(res.status).toBe(200);
    const json = await res.json();

    expect(Object.keys(json).sort()).toEqual(["email", "expiresAt", "fullName", "mustChangePassword", "officerId", "role"]);
    expect(json.officerId).toBe("OFF-TEST-1");
    expect(json.role).toBe("officer");
    expect(JSON.stringify(json)).not.toContain(fakeUpstreamToken);

    const setCookie = res.headers.get("set-cookie") ?? "";
    expect(setCookie).toContain(`${SESSION_COOKIE_NAME}=${fakeUpstreamToken}`);
    expect(setCookie.toLowerCase()).toContain("httponly");
    expect(setCookie.toLowerCase()).toContain("samesite=strict");
    expect(setCookie).toContain("Max-Age=1800");

    const prodOpts = buildSessionCookieOptions(1800, true);
    expect(prodOpts.secure).toBe(true);
    expect(prodOpts.httpOnly).toBe(true);
    expect(prodOpts.sameSite).toBe("strict");
  });

  it("forwards Bearer token without leaking browser cookies, handles 401 by clearing cookie, and propagates Retry-After", async () => {
    let seenCookie: string | null = "not-checked";
    let seenAuth: string | null = null;
    const fakeSession = "fake.jwt.token.abc";

    server.use(
      http.get(`${UPSTREAM_BASE}/applications`, ({ request }) => {
        seenCookie = request.headers.get("cookie");
        seenAuth = request.headers.get("authorization");
        return HttpResponse.json(
          { error: { code: "rate_limited", message: "Slow down", request_id: "req-up-1" } },
          { status: 429, headers: { "Retry-After": "17", "X-Request-ID": "req-up-1" } }
        );
      }),
      http.get(`${UPSTREAM_BASE}/auth/me`, () =>
        HttpResponse.json(
          { error: { code: "unauthorized", message: "Expired token", request_id: "req-up-2" } },
          { status: 401 }
        )
      ),
      http.post(`${UPSTREAM_BASE}/auth/logout`, () =>
        HttpResponse.json({ revoked: true, jti: "jti-test" })
      )
    );

    const req429 = new NextRequest(`${TEST_ORIGIN}/api/bff/applications?limit=10&evil=drop`, {
      method: "GET",
      headers: {
        cookie: `${SESSION_COOKIE_NAME}=${fakeSession}; other=secret_cookie`,
      },
    });
    const res429 = await bffGet(req429, {
      params: Promise.resolve({ path: ["applications"] }),
    });
    expect(res429.status).toBe(429);
    expect(res429.headers.get("retry-after")).toBe("17");
    expect(seenCookie).toBeNull();
    expect(seenAuth).toBe(`Bearer ${fakeSession}`);

    // Upstream 401 clears the cookie immediately
    const req401 = new NextRequest(`${TEST_ORIGIN}/api/auth/me`, {
      method: "GET",
      headers: { cookie: `${SESSION_COOKIE_NAME}=${fakeSession}` },
    });
    const res401 = await meGet(req401);
    expect(res401.status).toBe(401);
    expect(res401.headers.get("set-cookie")).toContain("Max-Age=0");

    // Logout revokes upstream & clears cookie
    const resLogout = await logoutPost(
      new NextRequest(`${TEST_ORIGIN}/api/auth/logout`, {
        method: "POST",
        headers: makeCsrfHeaders({ cookie: `${SESSION_COOKIE_NAME}=${fakeSession}` }),
      })
    );
    expect(resLogout.status).toBe(200);
    expect(resLogout.headers.get("set-cookie")).toContain("Max-Age=0");
  });

  it("rejects oversized multipart upload >10MB early with 413 without calling upstream", async () => {
    let upstreamCalled = false;
    server.use(
      http.post(`${UPSTREAM_BASE}/applications/APP-1/documents`, () => {
        upstreamCalled = true;
        return HttpResponse.json({});
      })
    );

    const oversized = new Uint8Array(MAX_BFF_UPLOAD_BYTES + 1024);
    const fd = new FormData();
    fd.append("file", new File([oversized], "big.pdf", { type: "application/pdf" }));

    const req = new NextRequest(`${TEST_ORIGIN}/api/bff/applications/APP-1/documents`, {
      method: "POST",
      headers: makeCsrfHeaders({ cookie: `${SESSION_COOKIE_NAME}=fake.jwt.123` }),
      body: fd,
    });

    const res = await bffPost(req, {
      params: Promise.resolve({ path: ["applications", "APP-1", "documents"] }),
    });
    expect(res.status).toBe(413);
    expect(upstreamCalled).toBe(false);
  });

  it("rejects malformed upstream JSON with Zod and logs only context code without raw payload", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    const res = safeParseApiPayload(
      ApplicationDetailSchema,
      { sensitive_secret_marker: "SHOULD_NOT_APPEAR_IN_LOGS", application_id: 123 },
      "application_detail"
    );
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.errorCode).toBe("invalid_response_application_detail");
    }
    const logged = spy.mock.calls.flat().join(" ");
    expect(logged).toContain("invalid_api_response:application_detail");
    expect(logged).not.toContain("SHOULD_NOT_APPEAR_IN_LOGS");
    spy.mockRestore();
  });

  it("attaches X-Gateway-Key and sanitized X-Client-IP while stripping spoofed browser headers", async () => {
    const prevGw = process.env.API_GATEWAY_KEY;
    process.env.API_GATEWAY_KEY = "test-gateway-key-at-least-32-chars-000";

    let seenGatewayKey: string | null = null;
    let seenClientIp: string | null = null;

    server.use(
      http.get(`${UPSTREAM_BASE}/admin/metrics`, ({ request }) => {
        seenGatewayKey = request.headers.get("x-gateway-key");
        seenClientIp = request.headers.get("x-client-ip");
        return HttpResponse.json({
          process_started_at: "2026-12-20T00:00:00Z",
          uptime_seconds: 10.5,
          buffer_capacity: 2000,
          buffer_size: 1,
          rate_limited_429_count: 0,
          resident_memory_mb: null,
          per_process_note: "Per-process",
          routes: [],
          scoring: null,
        });
      })
    );

    try {
      expect(matchBffRoute("GET", ["admin", "metrics"])).not.toBeNull();
      expect(matchBffRoute("GET", ["admin", "drift"])).not.toBeNull();

      const req = new NextRequest(`${TEST_ORIGIN}/api/bff/admin/metrics`, {
        method: "GET",
        headers: {
          cookie: `${SESSION_COOKIE_NAME}=fake.jwt.token`,
          "x-gateway-key": "spoofed-client-gateway-key",
          "x-client-ip": "1.1.1.1",
          "x-forwarded-for": "10.0.0.1, 203.0.113.45, 198.51.100.2",
        },
      });
      const res = await bffGet(req, {
        params: Promise.resolve({ path: ["admin", "metrics"] }),
      });
      expect(res.status).toBe(200);
      expect(seenGatewayKey).toBe("test-gateway-key-at-least-32-chars-000");
      expect(seenClientIp).toBe("203.0.113.45");
    } finally {
      if (prevGw === undefined) {
        delete process.env.API_GATEWAY_KEY;
      } else {
        process.env.API_GATEWAY_KEY = prevGw;
      }
    }
  });

  it("streams binary PDF from GET /api/bff/applications/{id}/documents/{version}/file without JSON buffering", async () => {
    const pdfBytes = new TextEncoder().encode("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF");
    server.use(
      http.get(`${UPSTREAM_BASE}/applications/APP-1/documents/2/file`, () => {
        return new HttpResponse(pdfBytes, {
          status: 200,
          headers: {
            "Content-Type": "application/pdf",
            "Content-Disposition": 'inline; filename="slip.pdf"',
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
            "Cache-Control": "no-store",
          },
        });
      })
    );

    const req = new NextRequest(`${TEST_ORIGIN}/api/bff/applications/APP-1/documents/2/file`, {
      method: "GET",
      headers: {
        cookie: `${SESSION_COOKIE_NAME}=fake.jwt.token`,
      },
    });
    const res = await bffGet(req, {
      params: Promise.resolve({ path: ["applications", "APP-1", "documents", "2", "file"] }),
    });
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("application/pdf");
    expect(res.headers.get("content-disposition")).toBe('inline; filename="slip.pdf"');
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("content-security-policy")).toBe("sandbox");
    expect(res.headers.get("cache-control")).toBe("no-store");
    const out = new Uint8Array(await res.arrayBuffer());
    expect(out).toEqual(pdfBytes);
  });
});
