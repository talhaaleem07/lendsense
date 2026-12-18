export const SESSION_COOKIE_NAME = "lendsense_session";
export const CSRF_HEADER_NAME = "x-requested-with";
export const CSRF_HEADER_VALUE = "lendsense-web";
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024; // 2 MB strict parity with FastAPI MAX_UPLOAD_BYTES

export const DEMO_BANNER_TEXT =
  "Portfolio demo. Fictional applicants and documents only. The assistant's output is advisory; a human officer decides.";

export const ALLOWED_APPLICATION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
export const ALLOWED_RULE_ID_RE = /^R-\d{1,2}\.\d{1,2}$/;

export type OfficerRole = "officer" | "senior_officer" | "admin";

export function isUnderwriterRole(role: OfficerRole | string | undefined): boolean {
  return role === "officer" || role === "senior_officer";
}

export function isAdminRole(role: OfficerRole | string | undefined): boolean {
  return role === "admin";
}
