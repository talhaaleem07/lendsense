import { getApiBaseUrl, getApiGatewayKey } from "@/lib/env.server";
import {
  buildSafeErrorEnvelope,
  mapUpstreamErrorPayload,
  sanitizeRequestId,
} from "@/lib/bff-security";

export interface UpstreamCallOptions {
  method?: string;
  token?: string | null;
  headers?: Record<string, string>;
  body?: BodyInit | null;
  timeoutMs?: number;
  requestId?: string | null;
  clientIp?: string | null;
}

export interface UpstreamCallResult {
  ok: boolean;
  status: number;
  data: unknown;
  requestId: string;
  retryAfter: string | null;
  xCache: string | null;
}

export async function callUpstreamApi(
  upstreamPathWithQuery: string,
  options: UpstreamCallOptions = {}
): Promise<UpstreamCallResult> {
  if (typeof window !== "undefined") {
    throw new Error("callUpstreamApi is strictly server-side.");
  }
  const baseUrl = getApiBaseUrl();
  const reqId = sanitizeRequestId(options.requestId);
  const headers = new Headers(options.headers ?? {});
  headers.delete("cookie");
  headers.delete("Cookie");
  headers.delete("x-gateway-key");
  headers.delete("x-client-ip");
  headers.set("X-Request-ID", reqId);
  const gwKey = getApiGatewayKey();
  if (gwKey) {
    headers.set("X-Gateway-Key", gwKey);
  }
  if (options.clientIp) {
    headers.set("X-Client-IP", options.clientIp);
  }
  if (options.token) {
    headers.set("Authorization", `Bearer ${options.token}`);
  }

  const timeoutMs = options.timeoutMs ?? 25_000;
  try {
    const res = await fetch(`${baseUrl}${upstreamPathWithQuery}`, {
      method: options.method ?? "GET",
      headers,
      body: options.body ?? undefined,
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
    });

    const respReqId = sanitizeRequestId(res.headers.get("x-request-id") ?? reqId);
    const retryAfter = res.headers.get("retry-after");
    const xCache = res.headers.get("x-cache");

    let parsedBody: unknown = null;
    const ct = res.headers.get("content-type") ?? "";
    if (ct.includes("application/json")) {
      try {
        parsedBody = await res.json();
      } catch {
        parsedBody = null;
      }
    }

    if (!res.ok) {
      return {
        ok: false,
        status: res.status,
        data: mapUpstreamErrorPayload(res.status, parsedBody, respReqId),
        requestId: respReqId,
        retryAfter,
        xCache,
      };
    }

    return {
      ok: true,
      status: res.status,
      data: parsedBody,
      requestId: respReqId,
      retryAfter,
      xCache,
    };
  } catch (err: unknown) {
    const isTimeout =
      err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
    const code = isTimeout ? "upstream_timeout" : "backend_unreachable";
    const message = isTimeout
      ? "The backend underwriting API timed out. If waking up, please retry shortly."
      : "The backend underwriting API is unreachable or still starting up.";
    return {
      ok: false,
      status: 503,
      data: buildSafeErrorEnvelope(code, message, reqId),
      requestId: reqId,
      retryAfter: null,
      xCache: null,
    };
  }
}

export async function fetchUpstreamStream(
  upstreamPathWithQuery: string,
  options: UpstreamCallOptions = {}
): Promise<Response> {
  if (typeof window !== "undefined") {
    throw new Error("fetchUpstreamStream is strictly server-side.");
  }
  const baseUrl = getApiBaseUrl();
  const reqId = sanitizeRequestId(options.requestId);
  const headers = new Headers(options.headers ?? {});
  headers.delete("cookie");
  headers.delete("Cookie");
  headers.delete("x-gateway-key");
  headers.delete("x-client-ip");
  headers.set("X-Request-ID", reqId);
  const gwKey = getApiGatewayKey();
  if (gwKey) {
    headers.set("X-Gateway-Key", gwKey);
  }
  if (options.clientIp) {
    headers.set("X-Client-IP", options.clientIp);
  }
  if (options.token) {
    headers.set("Authorization", `Bearer ${options.token}`);
  }
  return fetch(`${baseUrl}${upstreamPathWithQuery}`, {
    method: options.method ?? "GET",
    headers,
    cache: "no-store",
    signal: AbortSignal.timeout(options.timeoutMs ?? 30_000),
  });
}
