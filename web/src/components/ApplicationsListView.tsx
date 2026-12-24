"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ChevronLeft,
  ChevronRight,
  FilePlus2,
  Filter,
  FolderOpen,
  Inbox,
  RefreshCw,
  Search,
  ShieldAlert,
  X,
} from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import {
  APPLICATION_STATUS_LABELS,
  formatKarachiDateTime,
  formatPkr,
  formatRecommendation,
} from "@/lib/format";
import {
  APPLICATION_STATUS_VALUES,
  ApplicationListResponseSchema,
  type ApplicationSummary,
  type OfficerRole,
} from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import {
  Badge,
  Card,
  EmptyState,
  PageHeader,
  ResponsiveTable,
  Skeleton,
  StatusBadge,
  ZoneBadge,
} from "@/components/ui/DataDisplay";
import { Input, Select } from "@/components/ui/FormControls";
import { Alert, Tooltip } from "@/components/ui/Interactive";

const STATUS_OPTIONS = [
  { value: "", label: "All statuses" },
  ...APPLICATION_STATUS_VALUES.map((st) => ({
    value: st,
    label: APPLICATION_STATUS_LABELS[st] ?? st,
  })),
];

const ZONE_OPTIONS = [
  { value: "", label: "All risk zones" },
  { value: "low", label: "Low risk" },
  { value: "medium", label: "Medium risk" },
  { value: "high", label: "High risk" },
  { value: "unavailable", label: "Unavailable" },
];

const SORT_OPTIONS = [
  { value: "updated", label: "Recently updated" },
  { value: "amount", label: "Highest loan amount" },
];

function formatRelativeTime(iso: string): string {
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return iso;
  const diffSec = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.round(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.round(diffHr / 24);
  return `${diffDay}d ago`;
}

export function ApplicationsListView({
  pollIntervalMs = 2500,
  officerRole = "officer",
}: {
  pollIntervalMs?: number;
  officerRole?: OfficerRole;
} = {}) {
  const { triggerWaking, markReady } = useServerStatus();

  const [items, setItems] = useState<ApplicationSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [limit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState("");
  const [zoneFilter, setZoneFilter] = useState("");
  const [sortBy, setSortBy] = useState<"updated" | "amount">("updated");
  const [searchInput, setSearchInput] = useState("");
  const [appliedQuery, setAppliedQuery] = useState("");
  const [myQueueOnly, setMyQueueOnly] = useState(false);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [rateLimitSeconds, setRateLimitSeconds] = useState(0);

  useRateLimitCountdown(rateLimitSeconds, setRateLimitSeconds);
  const mountedRef = useRef(true);

  const effectiveStatus = myQueueOnly ? "" : statusFilter;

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
      if (myQueueOnly) params.set("my_queue", "true");
      else if (effectiveStatus) params.set("status", effectiveStatus);
      if (zoneFilter) params.set("zone", zoneFilter);
      if (appliedQuery) params.set("q", appliedQuery);
      if (sortBy !== "updated") params.set("sort", sortBy);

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
            setErrorMsg("The backend server is waking up. Please retry in a moment.");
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
    [limit, offset, myQueueOnly, effectiveStatus, zoneFilter, appliedQuery, sortBy, triggerWaking, markReady]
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

  const hasScoringRow = items.some((item) => item.status === "scoring");
  useEffect(() => {
    if (!hasScoringRow || rateLimitSeconds > 0) return;
    const id = window.setInterval(() => {
      void loadList({ background: true });
    }, pollIntervalMs);
    return () => window.clearInterval(id);
  }, [hasScoringRow, rateLimitSeconds, pollIntervalMs, loadList]);

  const hasFilters = Boolean(effectiveStatus || zoneFilter || appliedQuery || myQueueOnly);

  const clearFilters = () => {
    setMyQueueOnly(false);
    setStatusFilter("");
    setZoneFilter("");
    setSearchInput("");
    setAppliedQuery("");
    setSortBy("updated");
    setOffset(0);
  };

  const fromIdx = total === 0 ? 0 : offset + 1;
  const toIdx = Math.min(total, offset + items.length);

  return (
    <div className="space-y-6">
      <PageHeader
        title={`Loan Applications (${total})`}
        subtitle="Track applicant intake, salary-slip verification, calibrated risk, and officer decisions."
        actions={
          <>
            <Button
              variant="secondary"
              onClick={() => void loadList({ background: true })}
              loading={refreshing}
              loadingLabel="Refreshing..."
              disabled={rateLimitSeconds > 0}
            >
              <RefreshCw className="h-4 w-4" aria-hidden="true" />
              <span>Refresh</span>
            </Button>
            <Link
              href="/applications/new"
              className="inline-flex min-h-10 items-center justify-center gap-2 rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover transition-colors duration-150"
            >
              <FilePlus2 className="h-4 w-4" aria-hidden="true" />
              <span>New application</span>
            </Link>
          </>
        }
      />

      {rateLimitSeconds > 0 && (
        <RateLimitCountdown
          secondsRemaining={rateLimitSeconds}
          message="Request rate limit reached. Automatic refresh paused."
        />
      )}

      {hasScoringRow && (
        <p className="text-xs font-medium text-muted" role="status" aria-live="polite">
          Auto-refreshing while scoring completes…
        </p>
      )}

      {/* Search, Quick Filter, Status/Zone/Sort Controls */}
      <Card>
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant={myQueueOnly ? "primary" : "secondary"}
                size="sm"
                aria-pressed={myQueueOnly}
                onClick={() => {
                  setMyQueueOnly((v) => !v);
                  setStatusFilter("");
                  setOffset(0);
                }}
              >
                <Inbox className="h-3.5 w-3.5" aria-hidden="true" />
                <span>
                  My queue (
                  {officerRole === "senior_officer" ? "2nd review & escalations" : "Pending review"}
                  )
                </span>
              </Button>
              {hasFilters && (
                <Button variant="ghost" size="sm" onClick={clearFilters}>
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Clear filters</span>
                </Button>
              )}
            </div>
            {hasScoringRow && (
              <Badge tone="info" icon={<RefreshCw className="h-3 w-3 animate-spin" aria-hidden="true" />}>
                Auto-refreshing scoring runs
              </Badge>
            )}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              setAppliedQuery(searchInput.trim());
              setOffset(0);
            }}
            className="grid grid-cols-1 items-end gap-3 sm:grid-cols-2 lg:grid-cols-12"
          >
            <div className="sm:col-span-2 lg:col-span-5">
              <Input
                label="Search applicant or reference"
                name="q"
                type="search"
                placeholder="Name, client ref, or APP-..."
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
              />
            </div>
            <div className="lg:col-span-2">
              <Select
                label="Filter by status"
                options={STATUS_OPTIONS}
                value={effectiveStatus}
                disabled={myQueueOnly}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setOffset(0);
                }}
              />
            </div>
            <div className="lg:col-span-2">
              <Select
                label="Risk zone"
                options={ZONE_OPTIONS}
                value={zoneFilter}
                onChange={(e) => {
                  setZoneFilter(e.target.value);
                  setOffset(0);
                }}
              />
            </div>
            <div className="lg:col-span-2">
              <Select
                label="Sort by"
                options={SORT_OPTIONS}
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value === "amount" ? "amount" : "updated");
                  setOffset(0);
                }}
              />
            </div>
            <div className="flex items-end sm:col-span-2 lg:col-span-1">
              <Button type="submit" variant="secondary" className="min-h-10 w-full" aria-label="Apply search">
                <Search className="h-4 w-4" aria-hidden="true" />
              </Button>
            </div>
          </form>
        </div>
      </Card>

      {errorMsg && (
        <Alert tone="danger" title="Could not load applications">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span>{errorMsg}</span>
            <Button variant="secondary" size="sm" onClick={() => void loadList()}>
              Retry
            </Button>
          </div>
        </Alert>
      )}

      {loading ? (
        <Card>
          <div className="space-y-3" aria-label="Loading applications">
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
          </div>
        </Card>
      ) : items.length === 0 ? (
        hasFilters ? (
          <EmptyState
            icon={<Filter className="h-8 w-8" aria-hidden="true" />}
            title="No matching applications"
            description="Adjust or clear your search query, status, or risk zone filters."
            action={
              <Button variant="secondary" onClick={clearFilters}>
                Clear filters
              </Button>
            }
          />
        ) : (
          <EmptyState
            icon={<FolderOpen className="h-8 w-8" aria-hidden="true" />}
            title="No applications yet"
            description="Create a new loan application to upload a salary slip and run underwriting checks."
            action={
              <Link
                href="/applications/new"
                className="inline-flex min-h-10 items-center justify-center gap-2 rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover"
              >
                <FilePlus2 className="h-4 w-4" aria-hidden="true" />
                <span>Create first application</span>
              </Link>
            }
          />
        )
      ) : (
        <ResponsiveTable
          caption="Loan applications"
          rows={items}
          getKey={(r) => r.application_id}
          renderDesktopHeader={() => (
            <tr>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3">
                Applicant
              </th>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3">
                Status
              </th>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3 text-right">
                Loan Amount
              </th>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3">
                Zone / Recommendation
              </th>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3">
                Updated
              </th>
              <th scope="col" className="sticky top-0 bg-subtle px-4 py-3 text-right">
                Action
              </th>
            </tr>
          )}
          renderDesktopRow={(item) => (
            <tr key={item.application_id} className="hover:bg-subtle/60 transition-colors duration-150">
              <td className="px-4 py-3">
                <Link
                  href={`/applications/${item.application_id}`}
                  className="font-semibold text-accent hover:underline"
                >
                  {item.full_name}
                </Link>
                <p className="text-xs text-muted tabular-nums">
                  <span className="font-mono">{item.application_id}</span> • {item.employer_name}
                  {item.client_reference ? ` • Ref ${item.client_reference}` : ""}
                </p>
              </td>
              <td className="px-4 py-3">
                <StatusBadge status={item.status} />
              </td>
              <td className="px-4 py-3 text-right tabular-nums">
                <p className="font-medium text-primary">{formatPkr(item.requested_loan_amount)}</p>
                <p className="text-xs text-muted">{item.loan_term_months} months</p>
              </td>
              <td className="px-4 py-3">
                {item.latest_zone ? (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <ZoneBadge zone={item.latest_zone} />
                    {item.latest_recommendation && (
                      <span className="text-xs text-secondary">
                        {formatRecommendation(item.latest_recommendation)}
                      </span>
                    )}
                    {item.requires_second_review && (
                      <Badge
                        tone="warning"
                        icon={<ShieldAlert className="h-3 w-3" aria-hidden="true" />}
                      >
                        4-eyes
                      </Badge>
                    )}
                  </div>
                ) : (
                  <span className="text-xs text-muted">Not scored yet</span>
                )}
              </td>
              <td className="px-4 py-3 text-xs text-muted tabular-nums">
                <Tooltip content={formatKarachiDateTime(item.updated_at)}>
                  <span className="underline decoration-dotted cursor-help">
                    {formatRelativeTime(item.updated_at)}
                  </span>
                </Tooltip>
              </td>
              <td className="px-4 py-3 text-right">
                <Link
                  href={`/applications/${item.application_id}`}
                  className="inline-flex min-h-8 items-center rounded-md border border-border-strong bg-surface px-3 py-1 text-xs font-medium text-primary hover:bg-subtle"
                >
                  Open
                </Link>
              </td>
            </tr>
          )}
          renderMobileCard={(item) => (
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <Link
                    href={`/applications/${item.application_id}`}
                    className="font-semibold text-accent hover:underline"
                  >
                    {item.full_name}
                  </Link>
                  <p className="text-xs text-muted tabular-nums">
                    {item.application_id} • {item.employer_name}
                  </p>
                </div>
                <StatusBadge status={item.status} />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-secondary tabular-nums">
                <span className="font-medium text-primary">
                  {formatPkr(item.requested_loan_amount)} • {item.loan_term_months} mo
                </span>
                <span>{formatRelativeTime(item.updated_at)}</span>
              </div>
              {item.latest_zone && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <ZoneBadge zone={item.latest_zone} />
                  {item.latest_recommendation && (
                    <span className="text-xs text-secondary">
                      {formatRecommendation(item.latest_recommendation)}
                    </span>
                  )}
                </div>
              )}
              <div className="pt-1">
                <Link
                  href={`/applications/${item.application_id}`}
                  className="inline-flex min-h-10 w-full items-center justify-center rounded-md border border-border-strong bg-surface px-3 py-2 text-sm font-medium text-primary hover:bg-subtle"
                >
                  Open application
                </Link>
              </div>
            </div>
          )}
        />
      )}

      {total > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted tabular-nums">
          <p>
            Showing {fromIdx}–{toIdx} of {total} applications
          </p>
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={offset === 0 || loading}
              onClick={() => setOffset((prev) => Math.max(0, prev - limit))}
            >
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Previous</span>
            </Button>
            <Button
              variant="secondary"
              size="sm"
              disabled={offset + limit >= total || loading}
              onClick={() => setOffset((prev) => prev + limit)}
            >
              <span>Next</span>
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
