"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { clsx } from "clsx";
import { FilePlus2, FolderKanban, LogOut, ShieldCheck, Users } from "lucide-react";
import { z } from "zod";
import { bffRequest } from "@/lib/client-api";
import { isAdminRole, isUnderwriterRole } from "@/lib/constants";
import type { HealthResponse, OfficerProfile } from "@/lib/schemas";
import { ServerWakingProvider, useServerStatus } from "@/components/ServerWaking";
import { Badge } from "@/components/ui/DataDisplay";
import { Button } from "@/components/ui/Button";

const LogoutAckSchema = z.object({ loggedOut: z.boolean() });

function AppFooter({ initialHealth }: { initialHealth: HealthResponse | null }) {
  const { health } = useServerStatus();
  const activeHealth = health ?? initialHealth;

  return (
    <footer className="border-t border-slate-200 bg-white py-4 text-xs text-slate-600 no-print">
      <div className="mx-auto flex max-w-7xl flex-col gap-1 px-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>LendSense Underwriting Console — Day 21 Officer Portal</p>
        <p className="tabular-nums">
          {activeHealth
            ? `Policy ${activeHealth.policy_version} • Model ${activeHealth.model_version} (${activeHealth.calibrator_version})`
            : "Environment metadata unavailable until backend responds"}
        </p>
      </div>
    </footer>
  );
}

export function AppShell({
  officer,
  initialHealth,
  children,
}: {
  officer: OfficerProfile;
  initialHealth: HealthResponse | null;
  children: ReactNode;
}) {
  const pathname = usePathname();
  const router = useRouter();
  const [loggingOut, setLoggingOut] = useState(false);

  useEffect(() => {
    const onUnauthorized = () => {
      router.replace("/login?reason=expired");
    };
    window.addEventListener("lendsense:unauthorized", onUnauthorized);
    return () => window.removeEventListener("lendsense:unauthorized", onUnauthorized);
  }, [router]);

  const navItems: Array<{ href: string; label: string; icon: ReactNode }> = [];
  if (isUnderwriterRole(officer.role)) {
    navItems.push(
      {
        href: "/applications",
        label: "Applications",
        icon: <FolderKanban className="h-4 w-4" aria-hidden="true" />,
      },
      {
        href: "/applications/new",
        label: "New application",
        icon: <FilePlus2 className="h-4 w-4" aria-hidden="true" />,
      }
    );
  }
  if (isAdminRole(officer.role)) {
    navItems.push(
      {
        href: "/admin",
        label: "Admin",
        icon: <ShieldCheck className="h-4 w-4" aria-hidden="true" />,
      },
      {
        href: "/admin/users",
        label: "Users",
        icon: <Users className="h-4 w-4" aria-hidden="true" />,
      },
    );
  }

  const handleLogout = async () => {
    setLoggingOut(true);
    try {
      await bffRequest("/api/auth/logout", {
        method: "POST",
        schema: LogoutAckSchema,
        contextCode: "auth_logout",
        onUnauthorized: () => {},
      });
    } catch {
      // Cookie is cleared on the server even if upstream logout failed
    } finally {
      setLoggingOut(false);
      router.replace("/login");
      router.refresh();
    }
  };

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-slate-200 bg-white no-print">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center gap-4">
            <Link
              href={isAdminRole(officer.role) ? "/admin" : "/applications"}
              className="text-base font-bold tracking-tight text-slate-900"
            >
              LendSense
            </Link>
            <nav aria-label="Primary navigation" className="flex flex-wrap items-center gap-1">
              {navItems.map((item) => {
                const active =
                  item.href === "/applications"
                    ? pathname === "/applications" ||
                      (pathname.startsWith("/applications/") &&
                        !pathname.startsWith("/applications/new"))
                    : pathname.startsWith(item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    aria-current={active ? "page" : undefined}
                    className={clsx(
                      "inline-flex min-h-9 items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                      active
                        ? "bg-blue-50 text-blue-800"
                        : "text-slate-700 hover:bg-slate-100 hover:text-slate-900"
                    )}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-2 text-xs text-slate-700">
              <span className="font-medium text-slate-900">
                {officer.full_name ? officer.full_name : officer.email}
              </span>
              <Badge tone="info">{officer.role.replace("_", " ")}</Badge>
              <Link
                href="/account/password"
                className="rounded px-2 py-1 text-slate-700 hover:bg-slate-100 hover:text-slate-900"
              >
                Password
              </Link>
            </div>
            <Button
              variant="secondary"
              loading={loggingOut}
              loadingLabel="Signing out"
              onClick={handleLogout}
              className="min-h-9 px-3 py-1 text-xs"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Log out</span>
            </Button>
          </div>
        </div>
      </header>

      <ServerWakingProvider checkOnMount={initialHealth === null}>
        <main id="main-content" className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {children}
        </main>
        <AppFooter initialHealth={initialHealth} />
      </ServerWakingProvider>
    </div>
  );
}
