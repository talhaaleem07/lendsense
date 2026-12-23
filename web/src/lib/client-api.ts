import type { z } from "zod";
import { CSRF_HEADER_NAME, CSRF_HEADER_VALUE } from "@/lib/constants";
import { ErrorResponseSchema, safeParseApiPayload } from "@/lib/schemas";

export class BffClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string;
  readonly details: unknown;
  readonly retryAfterSeconds: number | null;

  constructor(params: {
    status: number;
    code: string;
    message: string;
    requestId?: string;
    details?: unknown;
    retryAfterSeconds?: number | null;
  }) {
    super(params.message);
    this.name = "BffClientError";
    this.status = params.status;
    this.code = params.code;
    this.requestId = params.requestId ?? "-";
    this.details = params.details;
    this.retryAfterSeconds = params.retryAfterSeconds ?? null;
  }
}

export function isServerUnavailableError(err: unknown): boolean {
  return (
    err instanceof BffClientError &&
    (err.status === 503 ||
      err.status === 502 ||
      err.status === 504 ||
      err.code === "backend_unreachable" ||
      err.code === "upstream_timeout" ||
      err.code === "service_unavailable")
  );
}

export interface BffRequestOptions<T> {
  method?: "GET" | "POST" | "PATCH";
  body?: unknown;
  formData?: FormData;
  schema: z.ZodType<T>;
  contextCode: string;
  onUnauthorized?: () => void;
  onServerWaking?: () => void;
}

export function parseRetryAfterHeader(raw: string | null): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (/^\d+$/.test(trimmed)) {
    const secs = Number.parseInt(trimmed, 10);
    return secs > 0 ? secs : 1;
  }
  return null;
}

export async function bffRequest<T>(
  path: string,
  options: BffRequestOptions<T>
): Promise<{ status: number; data: T; xCache: string | null }> {
  const method = options.method ?? "GET";
  const headers: Record<string, string> = {};
  let body: BodyInit | undefined;

  if (method !== "GET") {
    headers[CSRF_HEADER_NAME] = CSRF_HEADER_VALUE;
  }

  if (options.formData !== undefined) {
    body = options.formData;
  } else if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.body);
  }

  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers,
      body,
      credentials: "same-origin",
      cache: "no-store",
    });
  } catch {
    options.onServerWaking?.();
    throw new BffClientError({
      status: 503,
      code: "backend_unreachable",
      message: "Unable to reach the server. It may still be starting up.",
    });
  }

  const reqId = res.headers.get("x-request-id") ?? "-";
  const retryAfter = parseRetryAfterHeader(res.headers.get("retry-after"));
  const xCache = res.headers.get("x-cache");

  let jsonPayload: unknown = null;
  try {
    jsonPayload = await res.json();
  } catch {
    jsonPayload = null;
  }

  if (!res.ok) {
    if (res.status === 401) {
      if (options.onUnauthorized) {
        options.onUnauthorized();
      } else if (typeof window !== "undefined" && !path.startsWith("/api/auth/login")) {
        window.dispatchEvent(new CustomEvent("lendsense:unauthorized"));
      }
    }
    const errParsed = ErrorResponseSchema.safeParse(jsonPayload);
    if (errParsed.success) {
      const apiErr = errParsed.data.error;
      const clientErr = new BffClientError({
        status: res.status,
        code: apiErr.code,
        message: apiErr.message,
        requestId: apiErr.request_id || reqId,
        details: apiErr.details,
        retryAfterSeconds: retryAfter,
      });
      if (isServerUnavailableError(clientErr)) {
        options.onServerWaking?.();
      }
      throw clientErr;
    }
    const fallbackErr = new BffClientError({
      status: res.status,
      code: res.status === 503 ? "service_unavailable" : "request_failed",
      message:
        res.status === 429
          ? "Too many requests. Please wait before trying again."
          : res.status === 503
          ? "Service unavailable."
          : "Request failed. Please try again.",
      requestId: reqId,
      retryAfterSeconds: retryAfter,
    });
    if (isServerUnavailableError(fallbackErr)) {
      options.onServerWaking?.();
    }
    throw fallbackErr;
  }

  const checked = safeParseApiPayload(options.schema, jsonPayload, options.contextCode);
  if (!checked.ok) {
    throw new BffClientError({
      status: 502,
      code: checked.errorCode,
      message: "Received an unexpected response format from the server.",
      requestId: reqId,
    });
  }

  return {
    status: res.status,
    data: checked.data,
    xCache,
  };
}
