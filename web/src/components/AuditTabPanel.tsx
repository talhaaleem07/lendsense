"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle, History, Lock, RefreshCw } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatAuditEventSentence, formatKarachiDateTime } from "@/lib/format";
import {
  ApplicationAuditResponseSchema,
  type AuditEvent,
} from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Badge, Card, Skeleton } from "@/components/ui/DataDisplay";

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

  const events = isManaged ? externalEvents ?? [] : localEvents;
  const loading = isManaged ? Boolean(externalLoading) : localLoading;
  const errorMsg = isManaged ? externalError ?? null : localError;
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
        <Button variant="secondary" onClick={handleRetry} className="no-print">
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Refresh audit</span>
        </Button>
      }
    >
      <div className="space-y-4">
        <div className="flex items-start gap-2.5 rounded-md border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-slate-600" aria-hidden="true" />
          <p>
            The audit log is <strong>append-only and SHA-256 hash-chained</strong>; updates and
            deletes are blocked in Postgres, and fields shown here come strictly from safe event
            whitelists.
          </p>
        </div>

        {loading && (
          <div className="space-y-3" aria-label="Loading audit timeline">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
        )}

        {!loading && errorMsg && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-900"
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{errorMsg}</span>
            </div>
            <Button variant="secondary" onClick={handleRetry}>
              Retry
            </Button>
          </div>
        )}

        {!loading && !errorMsg && events.length === 0 && (
          <p className="py-4 text-sm text-slate-600">
            No audit events recorded for this application yet.
          </p>
        )}

        {!loading && !errorMsg && events.length > 0 && (
          <ol aria-label="Application audit events" className="relative space-y-4 border-l-2 border-slate-200 pl-5">
            {events.map((ev) => (
              <li key={ev.seq} className="relative">
                <span
                  aria-hidden="true"
                  className="absolute -left-[27px] top-1 flex h-4 w-4 items-center justify-center rounded-full border border-blue-700 bg-white"
                >
                  <History className="h-2.5 w-2.5 text-blue-700" />
                </span>
                <div className="rounded-md border border-slate-200 bg-white p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone="neutral">#{ev.seq}</Badge>
                      <span className="font-mono font-medium text-slate-900">{ev.actor}</span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
                        {ev.action}
                      </span>
                    </div>
                    <time dateTime={ev.ts} className="tabular-nums text-slate-600">
                      {formatKarachiDateTime(ev.ts)}
                    </time>
                  </div>
                  <p className="mt-2 text-sm text-slate-900">{formatAuditEventSentence(ev)}</p>
                  {ev.hash && (
                    <p className="mt-1.5 font-mono text-[11px] text-slate-500">
                      Hash: {ev.hash.slice(0, 12)}...
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
      </div>
    </Card>
  );
}

export default AuditTabPanel;
