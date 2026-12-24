import Link from "next/link";
import type { ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Clock,
  FileText,
  Loader2,
  Shield,
  ShieldCheck,
  UserCheck,
  XCircle,
} from "lucide-react";
import { cn } from "@/lib/cn";
import { APPLICATION_STATUS_LABELS, ZONE_LABELS } from "@/lib/format";

export type BadgeTone = "neutral" | "info" | "success" | "warning" | "danger";

const TONE_STYLES: Record<BadgeTone, string> = {
  neutral: "bg-subtle text-secondary border-border-strong",
  info: "bg-[var(--info-bg)] text-[var(--info-fg)] border-[var(--info-border)]",
  success: "bg-[var(--success-bg)] text-[var(--success-fg)] border-[var(--success-border)]",
  warning: "bg-[var(--warning-bg)] text-[var(--warning-fg)] border-[var(--warning-border)]",
  danger: "bg-[var(--danger-bg)] text-[var(--danger-fg)] border-[var(--danger-border)]",
};

export function Badge({
  tone = "neutral",
  icon,
  children,
  className,
}: {
  tone?: BadgeTone;
  icon?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium whitespace-nowrap",
        TONE_STYLES[tone],
        className
      )}
    >
      {icon}
      <span>{children}</span>
    </span>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const label = APPLICATION_STATUS_LABELS[status] ?? status;
  let tone: BadgeTone = "neutral";
  let icon: ReactNode = <Clock className="h-3.5 w-3.5" aria-hidden="true" />;

  switch (status) {
    case "document_uploaded":
      tone = "info";
      icon = <FileText className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "scoring":
      tone = "info";
      icon = <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />;
      break;
    case "pending_review":
      tone = "warning";
      icon = <Clock className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "awaiting_second_review":
    case "escalated":
      tone = "warning";
      icon = <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "decided":
      tone = "success";
      icon = <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "documents_requested":
      tone = "danger";
      icon = <XCircle className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
  }

  return (
    <Badge tone={tone} icon={icon}>
      {label}
    </Badge>
  );
}

export function ZoneBadge({ zone: rawZone }: { zone: string | null | undefined }) {
  const zone = rawZone ?? "unavailable";
  const label = ZONE_LABELS[zone] ?? zone;
  const tone: BadgeTone =
    zone === "low" ? "success" : zone === "high" ? "danger" : zone === "medium" ? "warning" : "neutral";
  const icon =
    zone === "low" ? (
      <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
    ) : zone === "high" ? (
      <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
    ) : (
      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
    );
  return (
    <Badge tone={tone} icon={icon}>
      {label}
    </Badge>
  );
}

export function RoleBadge({ role }: { role: string }) {
  const tone: BadgeTone = role === "admin" ? "info" : role === "senior_officer" ? "success" : "neutral";
  const icon =
    role === "admin" ? (
      <Shield className="h-3.5 w-3.5" aria-hidden="true" />
    ) : (
      <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
    );
  return (
    <Badge tone={tone} icon={icon}>
      {role.replace("_", " ")}
    </Badge>
  );
}

export function Card({
  title,
  description,
  actions,
  children,
  className,
}: {
  title?: string;
  description?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={cn("rounded-xl border border-border bg-surface shadow-[var(--shadow-card)] theme-surface", className)}>
      {(title || description || actions) && (
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-4 py-3.5 sm:px-5">
          <div>
            {title && <h2 className="text-base font-semibold text-primary">{title}</h2>}
            {description && <p className="mt-0.5 text-sm text-muted">{description}</p>}
          </div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </div>
      )}
      <div className="p-4 sm:p-5">{children}</div>
    </section>
  );
}

export function Table({
  caption,
  children,
  className,
}: {
  caption?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className="overflow-x-auto rounded-xl border border-border bg-surface">
      <table className={cn("w-full border-collapse text-left text-sm", className)}>
        {caption && <caption className="sr-only">{caption}</caption>}
        {children}
      </table>
    </div>
  );
}

export function ResponsiveTable<T>({
  caption,
  rows,
  getKey,
  renderDesktopHeader,
  renderDesktopRow,
  renderMobileCard,
}: {
  caption: string;
  rows: readonly T[];
  getKey: (row: T) => string;
  renderDesktopHeader: () => ReactNode;
  renderDesktopRow: (row: T) => ReactNode;
  renderMobileCard: (row: T) => ReactNode;
}) {
  return (
    <div>
      <div className="hidden md:block">
        <Table caption={caption}>
          <thead className="bg-subtle text-xs font-semibold uppercase text-muted">
            {renderDesktopHeader()}
          </thead>
          <tbody className="divide-y divide-border">{rows.map((r) => renderDesktopRow(r))}</tbody>
        </Table>
      </div>
      <div className="space-y-3 md:hidden">
        {rows.map((r) => (
          <div key={getKey(r)} className="rounded-xl border border-border bg-surface p-4 shadow-[var(--shadow-card)] theme-surface">
            {renderMobileCard(r)}
          </div>
        ))}
      </div>
    </div>
  );
}

export function Spinner({ label = "Loading..." }: { label?: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-secondary">
      <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={cn("animate-pulse rounded bg-subtle", className ?? "h-4 w-full")}
    />
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border-strong bg-surface px-6 py-10 text-center">
      {icon && <div className="mb-3 text-muted">{icon}</div>}
      <h2 className="text-sm font-semibold text-primary">{title}</h2>
      {description && <p className="mt-1 max-w-md text-xs text-muted">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function Breadcrumbs({
  items,
}: {
  items: ReadonlyArray<{ label: string; href?: string }>;
}) {
  return (
    <nav aria-label="Breadcrumb" className="mb-3 flex flex-wrap items-center gap-1 text-xs text-muted no-print">
      {items.map((item, idx) => (
        <span key={`${item.label}-${idx}`} className="inline-flex items-center gap-1">
          {idx > 0 && <ChevronRight className="h-3.5 w-3.5 text-muted" aria-hidden="true" />}
          {item.href ? (
            <Link href={item.href} className="hover:text-primary hover:underline">
              {item.label}
            </Link>
          ) : (
            <span className="font-medium text-primary" aria-current="page">
              {item.label}
            </span>
          )}
        </span>
      ))}
    </nav>
  );
}

export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-primary">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-muted">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2 no-print">{actions}</div>}
    </div>
  );
}

export function KeyValue({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="space-y-0.5">
      <dt className="text-xs font-medium text-muted">{label}</dt>
      <dd className={cn("text-sm text-primary", mono && "font-mono tabular-nums")}>{value}</dd>
    </div>
  );
}

export function Stat({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
}) {
  return (
    <div className="rounded-xl border border-border bg-surface p-4 shadow-xs">
      <p className="text-xs font-medium text-muted">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-primary tabular-nums">{value}</p>
      {hint && <p className="mt-0.5 text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function Stepper({
  steps,
}: {
  steps: ReadonlyArray<{ id: string; label: string; status: "done" | "current" | "upcoming" }>;
}) {
  return (
    <ol className="flex w-full items-center gap-2 overflow-x-auto py-1 text-xs">
      {steps.map((s, idx) => (
        <li
          key={s.id}
          className={cn(
            "flex items-center gap-2",
            idx < steps.length - 1 ? "min-w-0 flex-1" : "shrink-0"
          )}
        >
          <span
            className={cn(
              "inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold transition-colors",
              s.status === "done"
                ? "border border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-fg)]"
                : s.status === "current"
                  ? "bg-accent text-accent-fg ring-4 ring-[var(--info-bg)]"
                  : "border border-border-strong bg-surface text-muted"
            )}
          >
            {s.status === "done" ? "✓" : idx + 1}
          </span>
          <span
            className={cn(
              "whitespace-nowrap",
              s.status === "current"
                ? "font-semibold text-primary"
                : s.status === "done"
                  ? "font-medium text-secondary"
                  : "text-muted"
            )}
          >
            {s.label}
          </span>
          {idx < steps.length - 1 && (
            <span
              aria-hidden="true"
              className={cn(
                "hidden h-px flex-1 sm:block",
                s.status === "done" ? "bg-[var(--success-border)]" : "bg-border"
              )}
            />
          )}
        </li>
      ))}
    </ol>
  );
}
