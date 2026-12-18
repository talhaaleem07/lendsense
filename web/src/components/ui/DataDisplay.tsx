import type { ReactNode } from "react";
import { clsx } from "clsx";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileText,
  Loader2,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { APPLICATION_STATUS_LABELS, ZONE_LABELS } from "@/lib/format";

export type BadgeTone = "neutral" | "info" | "success" | "warning" | "danger";

const TONE_STYLES: Record<BadgeTone, string> = {
  neutral: "bg-slate-100 text-slate-800 border-slate-300",
  info: "bg-blue-50 text-blue-900 border-blue-200",
  success: "bg-emerald-50 text-emerald-900 border-emerald-200",
  warning: "bg-amber-50 text-amber-900 border-amber-300",
  danger: "bg-rose-50 text-rose-900 border-rose-200",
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
      className={clsx(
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
    case "awaiting_second_review":
      tone = "warning";
      icon = <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "decided":
      tone = "success";
      icon = <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "documents_requested":
      tone = "warning";
      icon = <FileText className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    case "escalated":
      tone = "danger";
      icon = <XCircle className="h-3.5 w-3.5" aria-hidden="true" />;
      break;
    default:
      tone = "neutral";
      break;
  }

  return (
    <Badge tone={tone} icon={icon}>
      {label}
    </Badge>
  );
}

export function ZoneBadge({ zone }: { zone: string | null | undefined }) {
  if (!zone) {
    return <span className="text-xs text-slate-500">Not scored</span>;
  }
  const label = ZONE_LABELS[zone] ?? zone;
  const tone: BadgeTone =
    zone === "low"
      ? "success"
      : zone === "medium"
      ? "warning"
      : zone === "high"
      ? "danger"
      : "neutral";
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
    <section
      className={clsx(
        "rounded-lg border border-slate-200 bg-white shadow-xs",
        className
      )}
    >
      {(title || description || actions) && (
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 px-4 py-3 sm:px-5">
          <div>
            {title && <h2 className="text-base font-semibold text-slate-900">{title}</h2>}
            {description && <p className="mt-0.5 text-sm text-slate-600">{description}</p>}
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
    <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
      <table className={clsx("w-full border-collapse text-left text-sm", className)}>
        {caption && <caption className="sr-only">{caption}</caption>}
        {children}
      </table>
    </div>
  );
}

export function Spinner({ label = "Loading..." }: { label?: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-slate-700">
      <Loader2 className="h-4 w-4 animate-spin text-blue-700" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={clsx("animate-pulse rounded bg-slate-200", className ?? "h-4 w-full")}
    />
  );
}
