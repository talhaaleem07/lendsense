export const SESSION_COOKIE_NAME = "lendsense_session";
export const CSRF_HEADER_NAME = "x-requested-with";
export const CSRF_HEADER_VALUE = "lendsense-web";
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024; // 2 MB demo default
export const MAX_BFF_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB BFF ceiling; FastAPI /config enforces mode limit

export const DEMO_BANNER_TEXT =
  "Portfolio demo. Fictional applicants and documents only. The assistant's output is advisory; a human officer decides.";
export const PRODUCTION_BANNER_TEXT =
  "Advisory only. A human loan officer makes every final lending decision.";

export const ALLOWED_APPLICATION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
export const ALLOWED_RULE_ID_RE = /^R-\d{1,2}\.\d{1,2}$/;

export type OfficerRole = "officer" | "senior_officer" | "admin";

export function isUnderwriterRole(role: OfficerRole | string | undefined): boolean {
  return role === "officer" || role === "senior_officer";
}

export function isAdminRole(role: OfficerRole | string | undefined): boolean {
  return role === "admin";
}
