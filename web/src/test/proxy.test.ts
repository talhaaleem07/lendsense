// @vitest-environment node
import { describe, expect, it } from "vitest";
import { NextRequest } from "next/server";
import { handleProxyRequest } from "@/proxy";
import { SESSION_COOKIE_NAME } from "@/lib/constants";
import { sanitizeNextPath } from "@/lib/bff-security";

const ORIGIN = "http://localhost:3000";

describe("Next.js Security Proxy / Middleware Guards", () => {
  it("redirects unauthenticated users to /login with sanitized next path", async () => {
    const req = new NextRequest(`${ORIGIN}/applications/APP-99?tab=document`);
    const res = await handleProxyRequest(req);
    expect(res.status).toBe(307);
    expect(res.headers.get("location")).toBe(
      `${ORIGIN}/login?next=%2Fapplications%2FAPP-99%3Ftab%3Ddocument`
    );

    // Rejects open redirect candidates cleanly
    expect(sanitizeNextPath("//evil.example/steal")).toBe("/applications");
    expect(sanitizeNextPath("https://evil.example")).toBe("/applications");
    expect(sanitizeNextPath("/applications\\evil")).toBe("/applications");
  });

  it("redirects authenticated users away from /login according to role", async () => {
    const reqOfficer = new NextRequest(`${ORIGIN}/login`, {
      headers: { cookie: `${SESSION_COOKIE_NAME}=fake.jwt.officer` },
    });
    const resOfficer = await handleProxyRequest(reqOfficer, async () => ({
      status: 200,
      role: "officer",
    }));
    expect(resOfficer.status).toBe(307);
    expect(resOfficer.headers.get("location")).toBe(`${ORIGIN}/applications`);

    const reqAdmin = new NextRequest(`${ORIGIN}/login`, {
      headers: { cookie: `${SESSION_COOKIE_NAME}=fake.jwt.admin` },
    });
    const resAdmin = await handleProxyRequest(reqAdmin, async () => ({
      status: 200,
      role: "admin",
    }));
    expect(resAdmin.status).toBe(307);
    expect(resAdmin.headers.get("location")).toBe(`${ORIGIN}/admin`);
  });

  it("enforces admin role guard on /admin and clears cookie on upstream 401", async () => {
    const reqNonAdmin = new NextRequest(`${ORIGIN}/admin`, {
      headers: { cookie: `${SESSION_COOKIE_NAME}=fake.jwt.officer` },
    });
    const resNonAdmin = await handleProxyRequest(reqNonAdmin, async () => ({
      status: 200,
      role: "officer",
    }));
    expect(resNonAdmin.status).toBe(307);
    expect(resNonAdmin.headers.get("location")).toBe(`${ORIGIN}/applications`);

    const reqExpired = new NextRequest(`${ORIGIN}/admin`, {
      headers: { cookie: `${SESSION_COOKIE_NAME}=fake.jwt.expired` },
    });
    const resExpired = await handleProxyRequest(reqExpired, async () => ({
      status: 401,
      role: null,
    }));
    expect(resExpired.status).toBe(307);
    expect(resExpired.headers.get("location")).toBe(`${ORIGIN}/login?reason=expired`);
    expect(resExpired.headers.get("set-cookie")).toContain("Max-Age=0");

    const reqAdminOk = new NextRequest(`${ORIGIN}/admin`, {
      headers: { cookie: `${SESSION_COOKIE_NAME}=fake.jwt.admin` },
    });
    const resAdminOk = await handleProxyRequest(reqAdminOk, async () => ({
      status: 200,
      role: "admin",
    }));
    expect(resAdminOk.status).toBe(200);
    const csp = resAdminOk.headers.get("content-security-policy") ?? "";
    expect(csp).toContain("default-src 'self'");
    expect(csp).toContain("'nonce-");
    expect(csp).toContain("frame-ancestors 'none'");
    expect(resAdminOk.headers.get("x-frame-options")).toBe("DENY");
    expect(resAdminOk.headers.get("x-content-type-options")).toBe("nosniff");
    expect(resAdminOk.headers.get("referrer-policy")).toBe("no-referrer");
    expect(resAdminOk.headers.get("cache-control")).toContain("no-store");
  });
});
