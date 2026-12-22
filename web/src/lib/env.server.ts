const DEFAULT_DEV_API_URL = "http://127.0.0.1:8000";

/**
 * Server-only helper returning the FastAPI backend base URL.
 * Throws if executed inside browser bundles and reads only API_BASE_URL from the server environment.
 */
export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    throw new Error("getApiBaseUrl() is server-only and must never run in the browser.");
  }
  const raw = (process.env.API_BASE_URL ?? DEFAULT_DEV_API_URL).trim().replace(/\/+$/, "");
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    throw new Error("Invalid API_BASE_URL server configuration.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("API_BASE_URL must use http:// or https://.");
  }
  return parsed.toString().replace(/\/+$/, "");
}

/**
 * Server-only helper returning the shared API gateway key (optional in local dev).
 * Never exposed to browser bundles or client responses.
 */
export function getApiGatewayKey(): string | null {
  if (typeof window !== "undefined") {
    throw new Error("getApiGatewayKey() is server-only and must never run in the browser.");
  }
  const raw = (process.env.API_GATEWAY_KEY ?? "").trim();
  return raw ? raw : null;
}
