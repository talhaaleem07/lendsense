"use client";

import * as RadixDialog from "@radix-ui/react-dialog";
import * as VisuallyHidden from "@radix-ui/react-visually-hidden";
import { useEffect, useId, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  ChevronDown,
  FilePlus2,
  FolderKanban,
  KeyRound,
  LogOut,
  Menu,
  ShieldCheck,
  Sparkles,
  Users,
  X,
} from "lucide-react";
import { z } from "zod";
import { cn } from "@/lib/cn";
import { bffRequest } from "@/lib/client-api";
import { isAdminRole, isUnderwriterRole } from "@/lib/constants";
import { usePublicConfig } from "@/lib/public-config";
import type { HealthResponse, OfficerProfile } from "@/lib/schemas";
import { ServerWakingProvider, useServerStatus } from "@/components/ServerWaking";
import { BrandWordmark } from "@/components/ui/BrandMark";
import { Badge, RoleBadge } from "@/components/ui/DataDisplay";
import { Button } from "@/components/ui/Button";
import { DropdownMenu } from "@/components/ui/Interactive";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

const LogoutAckSchema = z.object({ loggedOut: z.boolean() });

function AppFooter({
  initialHealth,
  productVersion,
}: {
  initialHealth: HealthResponse | null;
  productVersion: string;
}) {
  const { health } = useServerStatus();
  const activeHealth = health ?? initialHealth;

  return (
    <footer className="border-t border-border bg-surface py-4 text-xs text-muted no-print">
      <div className="mx-auto flex max-w-7xl flex-col gap-1.5 px-4 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
        <p>
          LendSense v{productVersion} — Advisory underwriting support only; human officers hold final
          lending decision authority.
        </p>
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
  const config = usePublicConfig();
  const drawerId = useId();

  const [loggingOut, setLoggingOut] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [trackedPath, setTrackedPath] = useState(pathname);

  // Close mobile drawer synchronously on route change without set-state-in-effect
  if (trackedPath !== pathname) {
    setTrackedPath(pathname);
    if (drawerOpen) setDrawerOpen(false);
  }

  useEffect(() => {
    const onUnauthorized = () => {
      router.replace("/login?reason=expired");
      router.refresh();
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
      }
    );
  }

  const handleLogout = async () => {
    setLoggingOut(true);
    setDrawerOpen(false);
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

  const displayName = officer.full_name || officer.email;
  const initials = displayName
    .split(/[\s@._-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("") || "LS";
  const isProdMode = config.deployment_mode === "production";

  return (
    <ServerWakingProvider checkOnMount={false}>
      <div className="flex min-h-screen flex-col overflow-x-hidden bg-canvas text-primary">
        <header className="sticky top-0 z-30 border-b border-border bg-surface/90 backdrop-blur-md no-print theme-surface">
          <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
            <div className="flex min-w-0 items-center gap-3 lg:gap-6">
              <button
                type="button"
                aria-label="Open navigation menu"
                aria-expanded={drawerOpen}
                aria-controls={drawerId}
                onClick={() => setDrawerOpen(true)}
                className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md border border-border text-secondary hover:bg-subtle hover:text-primary md:hidden cursor-pointer"
              >
                <Menu className="h-5 w-5" aria-hidden="true" />
              </button>

              <Link
                href={isAdminRole(officer.role) ? "/admin" : "/applications"}
                className="shrink-0 rounded-md focus-visible:outline-2 focus-visible:outline-offset-2"
              >
                <BrandWordmark subtitle="Officer Portal" />
              </Link>

              <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
                {navItems.map((item) => {
                  const active =
                    pathname === item.href ||
                    (item.href !== "/applications" &&
                      item.href !== "/admin" &&
                      pathname.startsWith(`${item.href}/`));
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "inline-flex min-h-9 shrink-0 items-center gap-2 whitespace-nowrap rounded-md px-3 py-1.5 text-sm font-medium transition-colors duration-150",
                        active
                          ? "bg-accent/10 text-accent"
                          : "text-secondary hover:bg-subtle hover:text-primary"
                      )}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </Link>
                  );
                })}
              </nav>
            </div>

            <div className="flex shrink-0 items-center gap-2 sm:gap-2.5">
              <Badge
                tone={isProdMode ? "info" : "warning"}
                icon={
                  isProdMode ? (
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                  )
                }
              >
                {isProdMode ? "Production" : "Demo"}
              </Badge>

              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    aria-label="Account menu"
                    className="inline-flex h-9 items-center gap-2 rounded-lg border border-border bg-surface px-2 py-1 text-sm text-primary hover:bg-subtle transition-colors cursor-pointer"
                  >
                    <span
                      aria-hidden="true"
                      className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-accent/15 text-[11px] font-semibold text-accent"
                    >
                      {initials}
                    </span>
                    <span className="hidden max-w-36 truncate text-xs font-medium sm:inline">
                      {displayName}
                    </span>
                    <ChevronDown className="h-3.5 w-3.5 shrink-0 text-muted" aria-hidden="true" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    align="end"
                    sideOffset={6}
                    className="z-50 w-64 rounded-xl border border-border bg-surface p-1.5 shadow-lg"
                  >
                    <div className="border-b border-border px-3 py-2">
                      <p className="truncate text-sm font-semibold text-primary">{displayName}</p>
                      <p className="truncate text-xs text-muted">{officer.email}</p>
                      <div className="mt-1.5">
                        <RoleBadge role={officer.role} />
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-2 px-3 py-2">
                      <span className="text-xs font-medium text-muted">Theme</span>
                      <ThemeToggle />
                    </div>
                    <DropdownMenu.Separator className="my-1 h-px bg-border" />
                    <DropdownMenu.Item asChild>
                      <Link
                        href="/account/password"
                        className="mt-1 flex min-h-10 items-center gap-2 rounded-md px-3 py-2 text-sm text-secondary outline-none hover:bg-subtle hover:text-primary focus:bg-subtle"
                      >
                        <KeyRound className="h-4 w-4" aria-hidden="true" />
                        <span>Account &amp; password</span>
                      </Link>
                    </DropdownMenu.Item>
                    <DropdownMenu.Separator className="my-1 h-px bg-border" />
                    <DropdownMenu.Item
                      disabled={loggingOut}
                      onSelect={() => void handleLogout()}
                      className="flex min-h-10 items-center gap-2 rounded-md px-3 py-2 text-sm text-[var(--danger-fg)] outline-none hover:bg-[var(--danger-bg)] focus:bg-[var(--danger-bg)] cursor-pointer"
                    >
                      <LogOut className="h-4 w-4" aria-hidden="true" />
                      <span>{loggingOut ? "Signing out..." : "Sign out"}</span>
                    </DropdownMenu.Item>
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>
            </div>
          </div>
        </header>

        {/* Mobile slide-in navigation drawer (<768px) */}
        <RadixDialog.Root open={drawerOpen} onOpenChange={setDrawerOpen}>
          <RadixDialog.Portal>
            <RadixDialog.Overlay className="fixed inset-0 z-50 bg-black/60 backdrop-blur-[1px] transition-opacity duration-200 md:hidden no-print" />
            <RadixDialog.Content
              id={drawerId}
              className="fixed inset-y-0 left-0 z-50 flex w-72 max-w-[85vw] flex-col border-r border-border bg-surface shadow-xl transition-transform duration-200 pb-[env(safe-area-inset-bottom)] md:hidden no-print focus:outline-none"
            >
              <div className="flex h-16 items-center justify-between border-b border-border px-4">
                <RadixDialog.Title className="sr-only">Navigation menu</RadixDialog.Title>
                <VisuallyHidden.Root>
                  <RadixDialog.Description>
                    Primary navigation and account controls
                  </RadixDialog.Description>
                </VisuallyHidden.Root>
                <BrandWordmark subtitle="Officer Portal" />
                <RadixDialog.Close asChild>
                  <button
                    type="button"
                    aria-label="Close navigation menu"
                    className="inline-flex h-11 w-11 items-center justify-center rounded-md text-muted hover:bg-subtle hover:text-primary cursor-pointer"
                  >
                    <X className="h-5 w-5" aria-hidden="true" />
                  </button>
                </RadixDialog.Close>
              </div>

              <div className="border-b border-border px-4 py-3">
                <p className="truncate text-sm font-semibold text-primary">{displayName}</p>
                <p className="truncate text-xs text-muted">{officer.email}</p>
                <div className="mt-1.5">
                  <RoleBadge role={officer.role} />
                </div>
              </div>

              <nav aria-label="Mobile navigation" className="flex-1 space-y-1 overflow-y-auto p-3">
                {navItems.map((item) => {
                  const active = pathname === item.href;
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      onClick={() => setDrawerOpen(false)}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "flex min-h-11 items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors duration-150",
                        active
                          ? "bg-[var(--info-bg)] text-[var(--info-fg)]"
                          : "text-secondary hover:bg-subtle hover:text-primary"
                      )}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </Link>
                  );
                })}
                <Link
                  href="/account/password"
                  onClick={() => setDrawerOpen(false)}
                  className="flex min-h-11 items-center gap-3 rounded-md px-3 py-2 text-sm font-medium text-secondary hover:bg-subtle hover:text-primary"
                >
                  <KeyRound className="h-4 w-4" aria-hidden="true" />
                  <span>Account &amp; password</span>
                </Link>
              </nav>

              <div className="space-y-3 border-t border-border p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-muted">Theme</span>
                  <ThemeToggle showLabels />
                </div>
                <Button
                  variant="secondary"
                  size="lg"
                  className="w-full min-h-11"
                  onClick={() => void handleLogout()}
                  loading={loggingOut}
                  loadingLabel="Signing out..."
                >
                  <LogOut className="h-4 w-4" aria-hidden="true" />
                  <span>Sign out</span>
                </Button>
              </div>
            </RadixDialog.Content>
          </RadixDialog.Portal>
        </RadixDialog.Root>

        <main id="main-content" className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
          {children}
        </main>

        <AppFooter initialHealth={initialHealth} productVersion={config.product_version} />
      </div>
    </ServerWakingProvider>
  );
}
