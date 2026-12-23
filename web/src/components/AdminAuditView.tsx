"use client";

import { useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
  ShieldCheck,
  Terminal,
  XCircle,
} from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatKarachiDateTime } from "@/lib/format";
import {
  AdminDriftResponseSchema,
  AdminMetricsResponseSchema,
  AuditVerifyResponseSchema,
  type AdminDriftResponse,
  type AdminMetricsResponse,
  type AuditVerifyResponse,
} from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import { Badge, Card } from "@/components/ui/DataDisplay";

function PsiStatusBadge({ status }: { status: "ok" | "warn" | "alert" }) {
  if (status === "ok") {
    return (
      <Badge tone="success">
        <CheckCircle2 className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
        <span>OK</span>
      </Badge>
    );
  }
  if (status === "warn") {
    return (
      <Badge tone="warning">
        <AlertTriangle className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
        <span>Watch</span>
      </Badge>
    );
  }
  return (
    <Badge tone="danger">
      <XCircle className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
      <span>Alert</span>
    </Badge>
  );
}

export function AdminAuditView() {
  const { triggerWaking, markReady } = useServerStatus();
  const [verifying, setVerifying] = useState(false);
  const [result, setResult] = useState<AuditVerifyResponse | null>(null);
  const [checkedAt, setCheckedAt] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [metricsLoading, setMetricsLoading] = useState(false);
  const [metrics, setMetrics] = useState<AdminMetricsResponse | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  const [driftLoading, setDriftLoading] = useState(false);
  const [drift, setDrift] = useState<AdminDriftResponse | null>(null);
  const [driftError, setDriftError] = useState<string | null>(null);

  const [rateLimitSeconds, setRateLimitSeconds] = useState(0);

  useRateLimitCountdown(rateLimitSeconds, setRateLimitSeconds);

  const handleVerify = async () => {
    if (verifying || rateLimitSeconds > 0) return;
    setVerifying(true);
    setErrorMsg(null);
    try {
      const res = await bffRequest("/api/bff/admin/audit/verify", {
        method: "GET",
        schema: AuditVerifyResponseSchema,
        contextCode: "admin_audit_verify",
        onServerWaking: triggerWaking,
      });
      markReady();
      setResult(res.data);
      setCheckedAt(new Date().toISOString());
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (err.status === 403) {
          setErrorMsg("Access denied (403): Audit verification is restricted to administrators.");
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setErrorMsg("Backend server is waking up. Please retry verification shortly.");
        } else {
          setErrorMsg(err.message);
        }
      } else {
        setErrorMsg("Failed to run audit chain verification.");
      }
    } finally {
      setVerifying(false);
    }
  };

  const handleRefreshMetrics = async () => {
    if (metricsLoading || rateLimitSeconds > 0) return;
    setMetricsLoading(true);
    setMetricsError(null);
    try {
      const res = await bffRequest("/api/bff/admin/metrics", {
        method: "GET",
        schema: AdminMetricsResponseSchema,
        contextCode: "admin_metrics",
        onServerWaking: triggerWaking,
      });
      markReady();
      setMetrics(res.data);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (err.status === 403) {
          setMetricsError("Access denied (403): Metrics are restricted to administrators.");
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setMetricsError("Backend server is waking up. Retry metrics refresh shortly.");
        } else {
          setMetricsError(err.message);
        }
      } else {
        setMetricsError("Failed to load latency metrics.");
      }
    } finally {
      setMetricsLoading(false);
    }
  };

  const handleRefreshDrift = async () => {
    if (driftLoading || rateLimitSeconds > 0) return;
    setDriftLoading(true);
    setDriftError(null);
    try {
      const res = await bffRequest("/api/bff/admin/drift", {
        method: "GET",
        schema: AdminDriftResponseSchema,
        contextCode: "admin_drift",
        onServerWaking: triggerWaking,
      });
      markReady();
      setDrift(res.data);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (err.status === 403) {
          setDriftError("Access denied (403): Drift monitoring is restricted to administrators.");
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setDriftError("Backend server is waking up. Retry drift check shortly.");
        } else {
          setDriftError(err.message);
        }
      } else {
        setDriftError("Failed to load PSI drift report.");
      }
    } finally {
      setDriftLoading(false);
    }
  };

  const driftRows = drift
    ? [...(drift.score_drift ? [drift.score_drift] : []), ...drift.features]
    : [];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Administration</h1>
        <p className="mt-1 text-sm text-slate-600">
          Cryptographic audit-log chain verification, operational monitoring, &amp; governance boundaries.
        </p>
      </div>

      {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

      <Card
        title="Administrator Role Boundaries (R-1.4)"
        description="Separation of duties isolates user/audit governance from underwriting decisions."
      >
        <div className="grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
          <div className="rounded-md border border-emerald-200 bg-emerald-50 p-3.5 text-emerald-950">
            <div className="flex items-center gap-2 font-semibold">
              <ShieldCheck className="h-4 w-4 text-emerald-700" aria-hidden="true" />
              <span>Permitted Actions</span>
            </div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-emerald-900">
              <li>Verify full SHA-256 hash-chain linkage across the append-only audit log.</li>
              <li>Inspect per-process request latency and aggregate PSI drift metrics.</li>
              <li>
                Manage officer credentials, deactivation, and password resets via the server CLI (
                <code className="font-mono">python -m api.manage</code>).
              </li>
            </ul>
          </div>
          <div className="rounded-md border border-amber-200 bg-amber-50 p-3.5 text-amber-950">
            <div className="flex items-center gap-2 font-semibold">
              <Terminal className="h-4 w-4 text-amber-800" aria-hidden="true" />
              <span>Prohibited Actions</span>
            </div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-amber-900">
              <li>Never create applications, upload salary slips, run scoring, or submit decisions.</li>
              <li>Never view raw audit-log payloads or officer password hashes on this page.</li>
            </ul>
          </div>
        </div>
      </Card>

      <Card
        title="Tamper-Evident Audit Chain Verification"
        description="Recomputes canonical SHA-256 hashes sequentially across all audit rows without exposing log contents."
        actions={
          <Button
            onClick={() => void handleVerify()}
            loading={verifying}
            loadingLabel="Verifying..."
            disabled={rateLimitSeconds > 0}
          >
            <ShieldCheck className="h-4 w-4" aria-hidden="true" />
            <span>Verify audit chain</span>
          </Button>
        }
      >
        <div className="space-y-4">
          {errorMsg && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{errorMsg}</span>
            </div>
          )}

          {!result && !errorMsg && (
            <p className="text-sm text-slate-600">
              Run &ldquo;Verify audit chain&rdquo; to verify sequence continuity and cryptographic
              integrity across the append-only database audit trail.
            </p>
          )}

          {result && (
            <div
              role="status"
              aria-live="polite"
              className={
                result.valid
                  ? "rounded-md border border-emerald-300 bg-emerald-50 p-4 text-sm text-emerald-950"
                  : "rounded-md border border-rose-300 bg-rose-50 p-4 text-sm text-rose-950"
              }
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {result.valid ? (
                    <CheckCircle2 className="h-5 w-5 text-emerald-700" aria-hidden="true" />
                  ) : (
                    <XCircle className="h-5 w-5 text-rose-700" aria-hidden="true" />
                  )}
                  <span className="font-semibold">
                    {result.valid
                      ? "Audit chain verified — OK"
                      : "Audit chain mismatch detected"}
                  </span>
                </div>
                <Badge tone={result.valid ? "success" : "danger"}>
                  {result.valid ? "OK" : `Broken at seq #${result.broken_seq ?? "?"}`}
                </Badge>
              </div>
              <dl className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
                <div>
                  <dt className="opacity-75">Total Entries Checked</dt>
                  <dd className="font-semibold tabular-nums">{result.total_entries}</dd>
                </div>
                <div>
                  <dt className="opacity-75">Checked At</dt>
                  <dd className="font-medium tabular-nums">{formatKarachiDateTime(checkedAt)}</dd>
                </div>
                <div>
                  <dt className="opacity-75">Broken Sequence #</dt>
                  <dd className="font-mono font-semibold">
                    {result.broken_seq !== null && result.broken_seq !== undefined
                      ? result.broken_seq
                      : "None"}
                  </dd>
                </div>
              </dl>
              <p className="mt-2.5 text-xs">{result.message}</p>
              {!result.valid && (
                <p className="mt-1.5 text-xs">
                  What this means: entry #{result.broken_seq ?? "unknown"} does not match its
                  expected SHA-256 digest or predecessor hash, indicating out-of-band tampering
                  after disabling database protections.
                </p>
              )}
            </div>
          )}
        </div>
      </Card>

      <section aria-labelledby="monitoring-heading" className="space-y-4">
        <h2 id="monitoring-heading" className="text-lg font-semibold text-slate-900">
          Monitoring
        </h2>

        <Card
          title="Request & Scoring Latency"
          description="Per-process in-memory ring buffer (last 2,000 requests, excluding /health). Resets on container restart."
          actions={
            <Button
              variant="secondary"
              onClick={() => void handleRefreshMetrics()}
              loading={metricsLoading}
              loadingLabel="Loading..."
              disabled={rateLimitSeconds > 0}
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh metrics</span>
            </Button>
          }
        >
          <div className="space-y-3">
            {metricsError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-900"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                <span>{metricsError}</span>
              </div>
            )}

            {!metrics && !metricsError && (
              <p className="text-sm text-slate-600">
                Click &ldquo;Refresh metrics&rdquo; to inspect route latency percentiles and 429 counts.
              </p>
            )}

            {metrics && (
              <div className="space-y-3">
                <dl className="grid grid-cols-2 gap-3 rounded-md border border-slate-200 bg-slate-50 p-3 text-xs sm:grid-cols-4">
                  <div>
                    <dt className="text-slate-500">Uptime</dt>
                    <dd className="font-semibold tabular-nums">{metrics.uptime_seconds.toFixed(1)} s</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Buffered Requests</dt>
                    <dd className="font-semibold tabular-nums">{metrics.buffer_size}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">HTTP 429 Count</dt>
                    <dd className="font-semibold tabular-nums">{metrics.rate_limited_429_count}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Resident Memory</dt>
                    <dd className="font-semibold tabular-nums">
                      {metrics.resident_memory_mb !== null ? `${metrics.resident_memory_mb} MB` : "N/A"}
                    </dd>
                  </div>
                </dl>

                {metrics.routes.length === 0 ? (
                  <p className="text-xs text-slate-600">No non-health requests recorded yet in this process.</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="min-w-full divide-y divide-slate-200 text-xs">
                      <caption className="sr-only">Per-route API latency percentiles</caption>
                      <thead className="bg-slate-50 text-left text-slate-700">
                        <tr>
                          <th scope="col" className="px-3 py-2 font-semibold">Route</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">Count</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">Error rate</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">p50 (ms)</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">p95 (ms)</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">p99 (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 bg-white">
                        {metrics.routes.map((r) => (
                          <tr key={r.route}>
                            <td className="px-3 py-2 font-mono text-slate-900">{r.route}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.count}</td>
                            <td className="px-3 py-2 text-right tabular-nums">
                              {(r.error_rate * 100).toFixed(1)}%
                            </td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.p50_ms.toFixed(1)}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.p95_ms.toFixed(1)}</td>
                            <td className="px-3 py-2 text-right tabular-nums">{r.p99_ms.toFixed(1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </Card>

        <Card
          title="Input & Score Drift (PSI)"
          description="Population Stability Index against frozen training distribution (Policy R-11.1: watch >= 0.10, alert >= 0.25)."
          actions={
            <Button
              variant="secondary"
              onClick={() => void handleRefreshDrift()}
              loading={driftLoading}
              loadingLabel="Checking..."
              disabled={rateLimitSeconds > 0}
            >
              <Activity className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh drift</span>
            </Button>
          }
        >
          <div className="space-y-3">
            {driftError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-900"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                <span>{driftError}</span>
              </div>
            )}

            {!drift && !driftError && (
              <p className="text-sm text-slate-600">
                Click &ldquo;Refresh drift&rdquo; to evaluate PSI across scored observations.
                Scores gated by the input coverage threshold (MIN_INPUT_COVERAGE) are marked{" "}
                <code>insufficient_inputs</code> and excluded from drift observations.
              </p>
            )}

            {drift && (
              <div className="space-y-3">
                <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-950">
                  {drift.demo_caveat}
                </p>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-700">
                  <span>{drift.message}</span>
                  <span className="tabular-nums">
                    Samples: <strong>{drift.sample_size}</strong> (min {drift.min_samples})
                  </span>
                </div>

                {driftRows.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="min-w-full divide-y divide-slate-200 text-xs">
                      <caption className="sr-only">Feature and score PSI drift report</caption>
                      <thead className="bg-slate-50 text-left text-slate-700">
                        <tr>
                          <th scope="col" className="px-3 py-2 font-semibold">Feature</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">PSI</th>
                          <th scope="col" className="px-3 py-2 font-semibold">Status</th>
                          <th scope="col" className="px-3 py-2 font-semibold text-right">Samples</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 bg-white">
                        {driftRows.map((row) => (
                          <tr key={row.name}>
                            <td className="px-3 py-2 font-mono text-slate-900">{row.name}</td>
                            <td className="px-3 py-2 text-right font-semibold tabular-nums">
                              {row.psi.toFixed(4)}
                            </td>
                            <td className="px-3 py-2">
                              <PsiStatusBadge status={row.status} />
                            </td>
                            <td className="px-3 py-2 text-right tabular-nums">{row.sample_size}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </Card>
      </section>
    </div>
  );
}
