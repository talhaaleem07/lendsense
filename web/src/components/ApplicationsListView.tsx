"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { AlertCircle, ChevronLeft, ChevronRight, FilePlus2, RefreshCw } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import {
  formatKarachiDateTime,
  formatPkr,
  formatRecommendation,
  APPLICATION_STATUS_LABELS,
} from "@/lib/format";
import {
  APPLICATION_STATUS_VALUES,
  ApplicationListResponseSchema,
  type ApplicationSummary,
} from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import {
  Badge,
  Card,
  Skeleton,
  StatusBadge,
  Table,
  ZoneBadge,
} from "@/components/ui/DataDisplay";
import { Select } from "@/components/ui/FormControls";

const STATUS_OPTIONS = [
  { value: "", label: "All statuses" },
  ...APPLICATION_STATUS_VALUES.map((st) => ({
    value: st,
    label: APPLICATION_STATUS_LABELS[st] ?? st,
  })),
];

export function ApplicationsListView({
  pollIntervalMs = 2500,
}: {
  pollIntervalMs?: number;
} = {}) {
  const { triggerWaking, markReady } = useServerStatus();

  const [items, setItems] = useState<ApplicationSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [limit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [rateLimitSeconds, setRateLimitSeconds] = useState(0);

  useRateLimitCountdown(rateLimitSeconds, setRateLimitSeconds);
  const mountedRef = useRef(true);

  const loadList = useCallback(
    async (opts: { background?: boolean } = {}) => {
      if (opts.background) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }
      setErrorMsg(null);

      const params = new URLSearchParams();
      params.set("limit", String(limit));
      params.set("offset", String(offset));
      if (statusFilter) params.set("status", statusFilter);

      try {
        const res = await bffRequest(`/api/bff/applications?${params.toString()}`, {
          method: "GET",
          schema: ApplicationListResponseSchema,
          contextCode: "applications_list",
          onServerWaking: triggerWaking,
        });
        if (!mountedRef.current) return;
        markReady();
        setItems(res.data.items);
        setTotal(res.data.total);
      } catch (err: unknown) {
        if (!mountedRef.current) return;
        if (err instanceof BffClientError) {
          if (err.status === 429) {
            setRateLimitSeconds(err.retryAfterSeconds ?? 30);
          } else if (isServerUnavailableError(err)) {
            triggerWaking();
            setErrorMsg("Waiting for the demo server to wake up before loading applications.");
          } else {
            setErrorMsg(err.message);
          }
        } else {
          setErrorMsg("Unable to load applications right now.");
        }
      } finally {
        if (mountedRef.current) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    },
    [limit, markReady, offset, statusFilter, triggerWaking]
  );

  useEffect(() => {
    mountedRef.current = true;
    let active = true;
    void Promise.resolve().then(() => {
      if (active && mountedRef.current) {
        void loadList();
      }
    });
    return () => {
      active = false;
      mountedRef.current = false;
    };
  }, [loadList]);

  // Auto-refresh while any visible row is actively scoring
  const hasActiveScoring = items.some((row) => row.status === "scoring");
  useEffect(() => {
    if (!hasActiveScoring) return;
    const timer = window.setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") {
        return;
      }
      void loadList({ background: true });
    }, pollIntervalMs);
    return () => window.clearInterval(timer);
  }, [hasActiveScoring, loadList, pollIntervalMs]);

  const startRow = total === 0 ? 0 : offset + 1;
  const endRow = Math.min(total, offset + items.length);
  const canPrev = offset > 0;
  const canNext = offset + limit < total;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Applications</h1>
          <p className="mt-1 text-sm text-slate-600">
            Track uploaded salary slips, asynchronous scoring status, and review readiness.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            onClick={() => void loadList({ background: true })}
            loading={refreshing}
            loadingLabel="Refreshing"
            disabled={rateLimitSeconds > 0}
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            <span>Refresh</span>
          </Button>
          <Link
            href="/applications/new"
            className="inline-flex min-h-10 items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
          >
            <FilePlus2 className="h-4 w-4" aria-hidden="true" />
            <span>New application</span>
          </Link>
        </div>
      </div>

      <Card>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="w-full sm:w-64">
            <Select
              label="Filter by status"
              options={STATUS_OPTIONS}
              value={statusFilter}
              onChange={(e) => {
                setOffset(0);
                setStatusFilter(e.target.value);
              }}
            />
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-600 tabular-nums">
            {hasActiveScoring && (
              <Badge tone="info">Auto-refreshing while scoring completes</Badge>
            )}
            <span>
              Showing {startRow}–{endRow} of {total}
            </span>
          </div>
        </div>
      </Card>

      {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

      {loading ? (
        <Card>
          <div className="space-y-3" aria-label="Loading applications">
            <Skeleton className="h-8 w-full" />
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
          </div>
        </Card>
      ) : errorMsg ? (
        <Card>
          <div role="alert" className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-2.5 text-sm text-rose-900">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
              <div>
                <p className="font-semibold">Could not load applications</p>
                <p className="text-slate-700">{errorMsg}</p>
              </div>
            </div>
            <Button variant="primary" onClick={() => void loadList()}>
              Retry
            </Button>
          </div>
        </Card>
      ) : items.length === 0 ? (
        <Card>
          <div className="py-8 text-center">
            <h2 className="text-base font-semibold text-slate-900">
              {statusFilter ? "No matching applications" : "No applications yet"}
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              {statusFilter
                ? "Try clearing the status filter or creating a new demo application."
                : "Create an underwriting case or load one of the 6 fictional demo samples."}
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-3">
              {statusFilter && (
                <Button
                  variant="secondary"
                  onClick={() => {
                    setStatusFilter("");
                    setOffset(0);
                  }}
                >
                  Clear filter
                </Button>
              )}
              <Link
                href="/applications/new"
                className="inline-flex min-h-10 items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
              >
                <FilePlus2 className="h-4 w-4" aria-hidden="true" />
                <span>Create application</span>
              </Link>
            </div>
          </div>
        </Card>
      ) : (
        <>
          {/* Desktop table */}
          <div className="hidden md:block">
            <Table caption="Loan applications queue">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase tracking-wide text-slate-600">
                <tr>
                  <th scope="col" className="px-4 py-3 font-semibold">Application</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Applicant</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Employer</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Requested / Term</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Status</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Risk Zone</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Recommendation</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Review Tier</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Updated</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 bg-white">
                {items.map((item) => (
                  <tr key={item.application_id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 font-mono text-xs font-semibold">
                      <Link
                        href={`/applications/${encodeURIComponent(item.application_id)}`}
                        className="text-blue-700 underline-offset-2 hover:underline"
                      >
                        {item.application_id}
                      </Link>
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900">{item.full_name}</td>
                    <td className="px-4 py-3 text-slate-700">{item.employer_name}</td>
                    <td className="px-4 py-3 tabular-nums text-slate-900">
                      <div>{formatPkr(item.requested_loan_amount)}</div>
                      <div className="text-xs text-slate-600">{item.loan_term_months} months</div>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={item.status} />
                    </td>
                    <td className="px-4 py-3">
                      <ZoneBadge zone={item.latest_zone} />
                    </td>
                    <td className="px-4 py-3 text-slate-800">
                      {formatRecommendation(item.latest_recommendation)}
                    </td>
                    <td className="px-4 py-3">
                      {item.requires_second_review === true ? (
                        <Badge tone="warning">2nd review req.</Badge>
                      ) : item.requires_second_review === false ? (
                        <span className="text-xs text-slate-600">Standard</span>
                      ) : (
                        <span className="text-xs text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-xs tabular-nums text-slate-600">
                      {formatKarachiDateTime(item.updated_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>

          {/* Mobile card layout (>= 360px screens) */}
          <ul className="space-y-3 md:hidden" aria-label="Applications list">
            {items.map((item) => (
              <li
                key={item.application_id}
                className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <Link
                      href={`/applications/${encodeURIComponent(item.application_id)}`}
                      className="font-mono text-sm font-semibold text-blue-700 hover:underline"
                    >
                      {item.application_id}
                    </Link>
                    <p className="font-semibold text-slate-900">{item.full_name}</p>
                    <p className="text-xs text-slate-600">{item.employer_name}</p>
                  </div>
                  <StatusBadge status={item.status} />
                </div>

                <dl className="mt-3 grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <dt className="text-slate-500">Requested / Term</dt>
                    <dd className="font-medium tabular-nums text-slate-900">
                      {formatPkr(item.requested_loan_amount)} ({item.loan_term_months} mo)
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Zone & Rec.</dt>
                    <dd className="mt-0.5 flex flex-wrap items-center gap-1">
                      <ZoneBadge zone={item.latest_zone} />
                      {item.latest_recommendation && (
                        <span className="text-slate-700">
                          {formatRecommendation(item.latest_recommendation)}
                        </span>
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Review Tier</dt>
                    <dd className="mt-0.5">
                      {item.requires_second_review ? "2nd review required" : "Standard"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Updated</dt>
                    <dd className="tabular-nums text-slate-700">
                      {formatKarachiDateTime(item.updated_at)}
                    </dd>
                  </div>
                </dl>
              </li>
            ))}
          </ul>

          <div className="flex items-center justify-between pt-2">
            <Button
              variant="secondary"
              disabled={!canPrev || refreshing}
              onClick={() => setOffset((prev) => Math.max(0, prev - limit))}
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
              <span>Previous</span>
            </Button>
            <Button
              variant="secondary"
              disabled={!canNext || refreshing}
              onClick={() => setOffset((prev) => prev + limit)}
            >
              <span>Next</span>
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </Button>
          </div>
        </>
      )}
    </div>
  );
}
