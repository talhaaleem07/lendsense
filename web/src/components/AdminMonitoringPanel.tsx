"use client";

import { useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, RefreshCw, XCircle } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatKarachiDateTime } from "@/lib/format";
import {
  AdminDriftResponseSchema,
  AdminMetricsResponseSchema,
  type AdminDriftResponse,
  type AdminMetricsResponse,
} from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Badge, Card, Stat, Table } from "@/components/ui/DataDisplay";
import { Alert } from "@/components/ui/Interactive";

function PsiStatusBadge({ status }: { status: "ok" | "warn" | "alert" }) {
  if (status === "ok") {
    return (
      <Badge tone="success" icon={<CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />}>
        OK
      </Badge>
    );
  }
  if (status === "warn") {
    return (
      <Badge tone="warning" icon={<AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />}>
        Watch
      </Badge>
    );
  }
  return (
    <Badge tone="danger" icon={<XCircle className="h-3.5 w-3.5" aria-hidden="true" />}>
      Alert
    </Badge>
  );
}

function InlineSvgBar({
  value,
  maxValue,
  tone = "accent",
  label,
}: {
  value: number;
  maxValue: number;
  tone?: "accent" | "success" | "warning" | "danger";
  label: string;
}) {
  const ratio = maxValue > 0 ? Math.min(1, Math.max(0.04, value / maxValue)) : 0;
  const fillColor =
    tone === "danger"
      ? "var(--danger-fg)"
      : tone === "warning"
        ? "var(--warning-fg)"
        : tone === "success"
          ? "var(--success-fg)"
          : "var(--accent)";

  return (
    <svg role="img" aria-label={label} viewBox="0 0 100 10" className="h-2.5 w-24 shrink-0">
      <rect x={0} y={1} width={100} height={8} rx={4} fill="var(--bg-subtle)" />
      <rect x={0} y={1} width={Math.round(ratio * 100)} height={8} rx={4} fill={fillColor} />
    </svg>
  );
}

export function AdminMonitoringPanel({
  rateLimitSeconds,
  onRateLimit,
  onServerWaking,
  onReady,
}: {
  rateLimitSeconds: number;
  onRateLimit: (seconds: number) => void;
  onServerWaking: () => void;
  onReady: () => void;
}) {
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [metrics, setMetrics] = useState<AdminMetricsResponse | null>(null);
  const [metricsUpdatedAt, setMetricsUpdatedAt] = useState<string | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  const [driftLoading, setDriftLoading] = useState(false);
  const [drift, setDrift] = useState<AdminDriftResponse | null>(null);
  const [driftUpdatedAt, setDriftUpdatedAt] = useState<string | null>(null);
  const [driftError, setDriftError] = useState<string | null>(null);

  const handleRefreshMetrics = async () => {
    if (metricsLoading || rateLimitSeconds > 0) return;
    setMetricsLoading(true);
    setMetricsError(null);
    try {
      const res = await bffRequest("/api/bff/admin/metrics", {
        method: "GET",
        schema: AdminMetricsResponseSchema,
        contextCode: "admin_metrics",
        onServerWaking,
      });
      onReady();
      setMetrics(res.data);
      setMetricsUpdatedAt(new Date().toISOString());
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          onRateLimit(err.retryAfterSeconds ?? 30);
        } else if (err.status === 403) {
          setMetricsError("Access denied (403): Metrics are restricted to administrators.");
        } else if (isServerUnavailableError(err)) {
          onServerWaking();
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
        onServerWaking,
      });
      onReady();
      setDrift(res.data);
      setDriftUpdatedAt(new Date().toISOString());
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          onRateLimit(err.retryAfterSeconds ?? 30);
        } else if (err.status === 403) {
          setDriftError("Access denied (403): Drift monitoring is restricted to administrators.");
        } else if (isServerUnavailableError(err)) {
          onServerWaking();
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
  const maxRouteP95 = Math.max(100, ...(metrics?.routes.map((r) => r.p95_ms) ?? [100]));

  return (
    <div className="space-y-5">
      <Card
        title="Request & Scoring Latency"
        description="Per-process in-memory ring buffer (last 2,000 requests, excluding /health). Resets on container restart."
        actions={
          <Button
            variant="secondary"
            size="sm"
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
        <div className="space-y-4">
          {metricsError && (
            <Alert tone="danger" title="Metrics unavailable">
              {metricsError}
            </Alert>
          )}

          {!metrics && !metricsError && (
            <p className="text-sm text-muted">
              Click &ldquo;Refresh metrics&rdquo; to inspect route latency percentiles and 429 counts.
            </p>
          )}

          {metrics && (
            <div className="space-y-4">
              {metricsUpdatedAt && (
                <p className="text-xs tabular-nums text-muted">
                  Last updated: {formatKarachiDateTime(metricsUpdatedAt)}
                </p>
              )}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Stat label="Uptime" value={`${metrics.uptime_seconds.toFixed(1)} s`} />
                <Stat label="Buffered Requests" value={metrics.buffer_size} />
                <Stat label="HTTP 429 Count" value={metrics.rate_limited_429_count} />
                <Stat
                  label="Resident Memory"
                  value={metrics.resident_memory_mb !== null ? `${metrics.resident_memory_mb} MB` : "N/A"}
                />
              </div>

              {metrics.routes.length === 0 ? (
                <p className="text-xs text-muted">No non-health requests recorded yet in this process.</p>
              ) : (
                <Table caption="Per-route API latency percentiles">
                  <thead className="border-b border-border bg-subtle text-xs font-semibold text-muted">
                    <tr>
                      <th scope="col" className="px-3.5 py-2">Route</th>
                      <th scope="col" className="px-3.5 py-2">Count</th>
                      <th scope="col" className="px-3.5 py-2">Error rate</th>
                      <th scope="col" className="px-3.5 py-2">p50 (ms)</th>
                      <th scope="col" className="px-3.5 py-2">p95 (ms)</th>
                      <th scope="col" className="px-3.5 py-2">p99 (ms)</th>
                      <th scope="col" className="px-3.5 py-2">p95 visual</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {metrics.routes.map((r) => (
                      <tr key={r.route}>
                        <td className="px-3.5 py-2 font-mono text-xs text-primary">{r.route}</td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">{r.count}</td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">
                          {(r.error_rate * 100).toFixed(1)}%
                        </td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">{r.p50_ms.toFixed(1)}</td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">{r.p95_ms.toFixed(1)}</td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">{r.p99_ms.toFixed(1)}</td>
                        <td className="px-3.5 py-2">
                          <InlineSvgBar
                            value={r.p95_ms}
                            maxValue={maxRouteP95}
                            tone={r.p95_ms > 2000 ? "warning" : "accent"}
                            label={`${r.route} p95 latency ${r.p95_ms.toFixed(1)} ms`}
                          />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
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
            size="sm"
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
        <div className="space-y-4">
          {driftError && (
            <Alert tone="danger" title="Drift report unavailable">
              {driftError}
            </Alert>
          )}

          {!drift && !driftError && (
            <p className="text-sm text-muted">
              Click &ldquo;Refresh drift&rdquo; to evaluate PSI across scored observations. Scores
              gated by the input coverage threshold (MIN_INPUT_COVERAGE) are marked{" "}
              <code>insufficient_inputs</code> and excluded from drift observations.
            </p>
          )}

          {drift && (
            <div className="space-y-4">
              {driftUpdatedAt && (
                <p className="text-xs tabular-nums text-muted">
                  Last updated: {formatKarachiDateTime(driftUpdatedAt)}
                </p>
              )}
              <Alert tone="warning" title="Traffic & evaluation note">
                {drift.demo_caveat}
              </Alert>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                <span>{drift.message}</span>
                <span className="tabular-nums">
                  Samples: <strong className="text-primary">{drift.sample_size}</strong> (min {drift.min_samples})
                </span>
              </div>

              {driftRows.length > 0 && (
                <Table caption="Feature and score PSI drift report">
                  <thead className="border-b border-border bg-subtle text-xs font-semibold text-muted">
                    <tr>
                      <th scope="col" className="px-3.5 py-2">Feature</th>
                      <th scope="col" className="px-3.5 py-2">PSI</th>
                      <th scope="col" className="px-3.5 py-2">Visual (0.25 scale)</th>
                      <th scope="col" className="px-3.5 py-2">Status</th>
                      <th scope="col" className="px-3.5 py-2">Samples</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {driftRows.map((row) => (
                      <tr key={row.name}>
                        <td className="px-3.5 py-2 font-mono text-xs text-primary">{row.name}</td>
                        <td className="px-3.5 py-2 text-xs font-semibold tabular-nums text-primary">
                          {row.psi.toFixed(4)}
                        </td>
                        <td className="px-3.5 py-2">
                          <InlineSvgBar
                            value={row.psi}
                            maxValue={0.35}
                            tone={
                              row.status === "alert"
                                ? "danger"
                                : row.status === "warn"
                                  ? "warning"
                                  : "success"
                            }
                            label={`${row.name} PSI ${row.psi.toFixed(4)}`}
                          />
                        </td>
                        <td className="px-3.5 py-2">
                          <PsiStatusBadge status={row.status} />
                        </td>
                        <td className="px-3.5 py-2 text-xs tabular-nums text-primary">{row.sample_size}</td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              )}
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}

export default AdminMonitoringPanel;
