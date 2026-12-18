import { cache } from "react";
import { cookies } from "next/headers";
import { callUpstreamApi } from "@/lib/api-server";
import { SESSION_COOKIE_NAME } from "@/lib/constants";
import {
  HealthResponseSchema,
  OfficerProfileSchema,
  type HealthResponse,
  type OfficerProfile,
} from "@/lib/schemas";

export type ServerSessionResult =
  | { state: "unauthenticated" }
  | { state: "waking" }
  | { state: "authenticated"; officer: OfficerProfile; health: HealthResponse | null };

export const getServerSessionContext = cache(async (): Promise<ServerSessionResult> => {
  const cookieStore = await cookies();
  const token = cookieStore.get(SESSION_COOKIE_NAME)?.value;
  if (!token) {
    return { state: "unauthenticated" };
  }

  const [meRes, healthRes] = await Promise.all([
    callUpstreamApi("/auth/me", { method: "GET", token, timeoutMs: 12_000 }),
    callUpstreamApi("/health", { method: "GET", timeoutMs: 8_000 }),
  ]);

  if (meRes.status === 401) {
    return { state: "unauthenticated" };
  }
  if (!meRes.ok) {
    return { state: "waking" };
  }

  const parsedOfficer = OfficerProfileSchema.safeParse(meRes.data);
  if (!parsedOfficer.success) {
    return { state: "unauthenticated" };
  }

  const parsedHealth = healthRes.ok ? HealthResponseSchema.safeParse(healthRes.data) : null;
  const health = parsedHealth?.success ? parsedHealth.data : null;

  return {
    state: "authenticated",
    officer: parsedOfficer.data,
    health,
  };
});
