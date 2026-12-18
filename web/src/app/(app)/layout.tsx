import type { ReactNode } from "react";
import { redirect } from "next/navigation";
import { getServerSessionContext } from "@/lib/server-session";
import { AppShell } from "@/components/AppShell";
import { SsrWakingRecovery } from "@/components/SsrWakingRecovery";

export const dynamic = "force-dynamic";

export default async function AuthenticatedAppLayout({ children }: { children: ReactNode }) {
  const session = await getServerSessionContext();

  if (session.state === "unauthenticated") {
    redirect("/login?reason=expired");
  }
  if (session.state === "waking") {
    return <SsrWakingRecovery />;
  }

  return (
    <AppShell officer={session.officer} initialHealth={session.health}>
      {children}
    </AppShell>
  );
}
