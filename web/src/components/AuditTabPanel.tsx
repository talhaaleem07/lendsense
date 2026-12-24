"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  FileText,
  Gavel,
  History,
  Lock,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { clsx } from "clsx";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatAuditEventSentence, formatKarachiDateTime } from "@/lib/format";
import { ApplicationAuditResponseSchema, type AuditEvent } from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Badge, Card, EmptyState, Skeleton } from "@/components/ui/DataDisplay";
import { Alert, Tooltip } from "@/components/ui/Interactive";

type AuditFilterKey = "all" | "documents" | "assistant" | "decisions" | "security";

const FILTER_TABS: ReadonlyArray<{ key: AuditFilterKey; label: string }> = [
  { key: "all", label: "All" },
  { key: "documents", label: "Documents" },
  { key: "assistant", label: "Assistant" },
  { key: "decisions", label: "Decisions" },
  { key: "security", label: "Security" },
];

const SAFE_PAYLOAD_KEYS = [
  "version",
  "size_bytes",
  "page_count",
  "sha256",
  "action",
  "status",
  "final_action",
  "requires_second_review",
  "zone",
  "recommendation",
  "score_status",
  "reason_code",
  "role",
  "assigned_to",
] as const;

function classifyAuditAction(action: string): Exclude<AuditFilterKey, "all"> {
  if (action.startsWith("document_")) return "documents";
  if (action.startsWith("score_") || action.includes("assistant")) return "assistant";
  if (
    action.includes("login") ||
    action.includes("password") ||
    action.includes("invite") ||
    action.includes("officer") ||
    action.includes("role") ||
    action.includes("auth")
  ) {
    return "security";
  }
  return "decisions";
}

function AuditEventIcon({ category }: { category: Exclude<AuditFilterKey, "all"> }) {
  if (category === "documents") return <FileText className="h-3 w-3 text-accent" aria-hidden="true" />;
  if (category === "assistant") return <Sparkles className="h-3 w-3 text-accent" aria-hidden="true" />;
  if (category === "security") return <ShieldAlert className="h-3 w-3 text-[var(--warning-fg)]" aria-hidden="true" />;
  if (category === "decisions") return <Gavel className="h-3 w-3 text-[var(--success-fg)]" aria-hidden="true" />;
  return <History className="h-3 w-3 text-accent" aria-hidden="true" />;
}

function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return formatKarachiDateTime(iso);
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.round(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return `${Math.round(diffHr / 24)}d ago`;
}

export function AuditTabPanel({
  applicationId,
  externalEvents,
  externalLoading,
  externalError,
  onReload,
  onRateLimit,
  onServerWaking,
}: {
  applicationId: string;
  externalEvents?: AuditEvent[] | null;
  externalLoading?: boolean;
  externalError?: string | null;
  onReload?: () => Promise<unknown> | void;
  onRateLimit?: (seconds: number) => void;
  onServerWaking?: () => void;
}) {
  const [localEvents, setLocalEvents] = useState<AuditEvent[]>([]);
  const [localLoading, setLocalLoading] = useState(externalEvents === undefined);
  const [localError, setLocalError] = useState<string | null>(null);
  const [filterKey, setFilterKey] = useState<AuditFilterKey>("all");

  const isManaged = externalEvents !== undefined;

  const fetchAudit = useCallback(async () => {
    if (isManaged) return;
    setLocalLoading(true);
    setLocalError(null);
    try {
      const res = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/audit`,
        {
          method: "GET",
          schema: ApplicationAuditResponseSchema,
          contextCode: "application_audit",
          onServerWaking,
        }
      );
      setLocalEvents(res.data.events);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          onRateLimit?.(err.retryAfterSeconds ?? 30);
          setLocalError("Rate limit exceeded while loading audit trail.");
        } else if (isServerUnavailableError(err)) {
          onServerWaking?.();
          setLocalError("Backend server is waking up. Please retry.");
        } else {
          setLocalError(err.message);
        }
      } else {
        setLocalError("Unable to load audit timeline.");
      }
    } finally {
      setLocalLoading(false);
    }
  }, [applicationId, isManaged, onRateLimit, onServerWaking]);

  useEffect(() => {
    if (isManaged) return;
    let active = true;
    void Promise.resolve().then(() => {
      if (active) void fetchAudit();
    });
    return () => {
      active = false;
    };
  }, [fetchAudit, isManaged]);

  const events = useMemo(
    () => (isManaged ? externalEvents ?? [] : localEvents),
    [isManaged, externalEvents, localEvents]
  );
  const loading = isManaged ? Boolean(externalLoading) : localLoading;
  const errorMsg = isManaged ? externalError ?? null : localError;

  const filteredEvents = useMemo(() => {
    if (filterKey === "all") return events;
    return events.filter((ev) => classifyAuditAction(ev.action) === filterKey);
  }, [events, filterKey]);

  const handleRetry = () => {
    if (isManaged) {
      void onReload?.();
    } else {
      void fetchAudit();
    }
  };

  return (
    <Card
      title="Audit Timeline"
      description="Chronological operational events recorded for this application."
      actions={
        <Button variant="secondary" size="sm" onClick={handleRetry} className="no-print">
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Refresh audit</span>
        </Button>
      }
    >
      <div className="space-y-4">
        <div className="flex items-start gap-2.5 rounded-lg border border-border bg-subtle px-3.5 py-2.5 text-xs text-muted">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
          <p>
            The audit log is <strong className="text-primary">append-only and SHA-256 hash-chained</strong>; updates and
            deletes are blocked in Postgres, and fields shown here come strictly from safe event
            whitelists.
          </p>
        </div>

        {/* Category Filter Pills */}
        {!loading && !errorMsg && events.length > 0 && (
          <div
            role="group"
            aria-label="Filter audit events"
            className="flex flex-wrap items-center gap-1.5 no-print"
          >
            {FILTER_TABS.map((tab) => {
              const active = filterKey === tab.key;
              return (
                <button
                  key={tab.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFilterKey(tab.key)}
                  className={clsx(
                    "cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors",
                    active
                      ? "border-accent bg-accent text-accent-fg"
                      : "border-border bg-surface text-muted hover:bg-subtle hover:text-primary"
                  )}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        )}

        {loading && (
          <div className="space-y-3" aria-label="Loading audit timeline">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
        )}

        {!loading && errorMsg && (
          <Alert tone="danger" title="Could not load audit trail">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span>{errorMsg}</span>
              <Button variant="secondary" size="sm" onClick={handleRetry}>
                Retry
              </Button>
            </div>
          </Alert>
        )}

        {!loading && !errorMsg && events.length === 0 && (
          <EmptyState
            icon={<History className="h-8 w-8" aria-hidden="true" />}
            title="No audit events yet"
            description="Operational events will appear here as documents, scoring, and decisions occur."
          />
        )}

        {!loading && !errorMsg && events.length > 0 && filteredEvents.length === 0 && (
          <EmptyState
            icon={<History className="h-8 w-8" aria-hidden="true" />}
            title="No matching audit events"
            description="Switch category filter to inspect other recorded events."
            action={
              <Button variant="secondary" size="sm" onClick={() => setFilterKey("all")}>
                Show all events
              </Button>
            }
          />
        )}

        {!loading && !errorMsg && filteredEvents.length > 0 && (
          <ol
            aria-label="Application audit events"
            className="relative space-y-4 border-l-2 border-border pl-5"
          >
            {filteredEvents.map((ev) => {
              const category = classifyAuditAction(ev.action);
              const safeEntries = SAFE_PAYLOAD_KEYS.filter(
                (k) => ev.payload && ev.payload[k] !== undefined && ev.payload[k] !== null
              ).map((k) => [k, ev.payload[k]] as const);

              return (
                <li key={ev.seq} className="relative">
                  <span
                    aria-hidden="true"
                    className="absolute -left-[29px] top-1.5 flex h-5 w-5 items-center justify-center rounded-full border border-border-strong bg-surface"
                  >
                    <AuditEventIcon category={category} />
                  </span>
                  <div className="rounded-lg border border-border bg-surface p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge tone="neutral">#{ev.seq}</Badge>
                        <span className="font-mono font-medium text-primary">{ev.actor}</span>
                        <span className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px] text-primary">
                          {ev.action}
                        </span>
                      </div>
                      <Tooltip content={formatKarachiDateTime(ev.ts)}>
                        <time
                          dateTime={ev.ts}
                          className="cursor-help tabular-nums text-muted underline decoration-dotted underline-offset-2"
                        >
                          {formatKarachiDateTime(ev.ts)} ({formatRelativeTime(ev.ts)})
                        </time>
                      </Tooltip>
                    </div>
                    <p className="mt-2 text-sm text-primary">{formatAuditEventSentence(ev)}</p>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                      {ev.hash ? (
                        <p className="font-mono text-[11px] text-muted">
                          Hash: {ev.hash.slice(0, 12)}...
                        </p>
                      ) : (
                        <span />
                      )}
                      {safeEntries.length > 0 && (
                        <details className="w-full rounded-md border border-border bg-subtle px-3 py-1.5 text-xs">
                          <summary className="flex cursor-pointer items-center justify-between font-medium text-primary">
                            <span>Whitelisted details ({safeEntries.length})</span>
                            <ChevronDown className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
                          </summary>
                          <dl className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                            {safeEntries.map(([k, v]) => (
                              <div key={k} className="flex items-center justify-between gap-2">
                                <dt className="font-mono text-muted">{k}</dt>
                                <dd className="truncate font-mono text-primary">{String(v)}</dd>
                              </div>
                            ))}
                          </dl>
                        </details>
                      )}
                    </div>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </Card>
  );
}

export default AuditTabPanel;
