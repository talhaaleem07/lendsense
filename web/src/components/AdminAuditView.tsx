"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import { ShieldCheck, Terminal, XCircle } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatBytes, formatKarachiDateTime } from "@/lib/format";
import { usePublicConfig } from "@/lib/public-config";
import { AuditVerifyResponseSchema, type AuditVerifyResponse } from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import { Card, KeyValue, PageHeader, Skeleton } from "@/components/ui/DataDisplay";
import { Alert, Tabs, type TabDefinition } from "@/components/ui/Interactive";

const LazyAdminMonitoringPanel = dynamic(() => import("@/components/AdminMonitoringPanel"), {
  loading: () => (
    <div className="space-y-4">
      <Skeleton className="h-32 w-full" />
      <Skeleton className="h-44 w-full" />
    </div>
  ),
});

const LazyAdminUsersView = dynamic(
  () => import("@/components/AdminUsersView").then((m) => m.AdminUsersView),
  {
    loading: () => <Skeleton className="h-48 w-full" />,
  }
);

export function AdminAuditView() {
  const config = usePublicConfig();
  const { triggerWaking, markReady } = useServerStatus();
  const [activeTab, setActiveTab] = useState("overview");

  const [verifying, setVerifying] = useState(false);
  const [result, setResult] = useState<AuditVerifyResponse | null>(null);
  const [checkedAt, setCheckedAt] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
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

  const overviewContent = (
    <div className="space-y-5">
      <Card
        title="Administrator Role Boundaries (R-1.4)"
        description="Separation of duties isolates user/audit governance from underwriting decisions."
      >
        <div className="grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
          <div className="rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] p-3.5 text-[var(--success-fg)]">
            <div className="flex items-center gap-2 font-semibold">
              <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              <span>Permitted Actions</span>
            </div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs">
              <li>Verify full SHA-256 hash-chain linkage across the append-only audit log.</li>
              <li>Inspect per-process request latency and aggregate PSI drift metrics.</li>
              <li>Manage staff user invitations, roles, and account activation.</li>
            </ul>
          </div>
          <div className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-bg)] p-3.5 text-[var(--warning-fg)]">
            <div className="flex items-center gap-2 font-semibold">
              <Terminal className="h-4 w-4" aria-hidden="true" />
              <span>Prohibited Actions</span>
            </div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs">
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
            <Alert tone="danger" title="Audit verification failed">
              {errorMsg}
            </Alert>
          )}

          {!result && !errorMsg && (
            <p className="text-sm text-muted">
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
                  ? "rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] p-4 text-[var(--success-fg)]"
                  : "rounded-lg border border-[var(--danger-border)] bg-[var(--danger-bg)] p-4 text-[var(--danger-fg)]"
              }
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {result.valid ? (
                    <ShieldCheck className="h-5 w-5" aria-hidden="true" />
                  ) : (
                    <XCircle className="h-5 w-5" aria-hidden="true" />
                  )}
                  <h2 className="text-base font-bold">
                    {result.valid ? "Audit chain verified — OK" : "Audit chain mismatch detected"}
                  </h2>
                </div>
                {checkedAt && (
                  <span className="text-xs tabular-nums opacity-85">
                    Checked {formatKarachiDateTime(checkedAt)}
                  </span>
                )}
              </div>
              <p className="mt-1.5 text-sm">{result.message}</p>
              <dl className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
                <div>
                  <dt className="opacity-80">Total Verified Entries</dt>
                  <dd className="font-mono font-semibold tabular-nums">{result.total_entries}</dd>
                </div>
                {result.broken_seq != null && (
                  <div>
                    <dt className="opacity-80">First Broken Sequence</dt>
                    <dd className="font-mono font-semibold tabular-nums">
                      Broken at seq #{result.broken_seq}
                    </dd>
                  </div>
                )}
              </dl>
            </div>
          )}
        </div>
      </Card>
    </div>
  );

  const settingsContent = (
    <div className="space-y-5">
      <Card
        title="Runtime Configuration (Read-Only)"
        description="Effective public deployment mode, document validation limits, and password policy from /config. No secrets are exposed."
      >
        <dl className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <KeyValue
            label="Deployment mode"
            value={config.deployment_mode === "production" ? "Production" : "Demo"}
          />
          <KeyValue label="Fictional samples" value={config.samples_enabled ? "Enabled" : "Disabled"} />
          <KeyValue label="Product version" value={config.product_version} mono />
          <KeyValue label="Max upload size" value={formatBytes(config.max_upload_bytes)} mono />
          <KeyValue label="Max PDF pages" value={`${config.max_pdf_pages} pages`} mono />
          <KeyValue label="Min selectable text" value={`${config.min_pdf_text_chars} chars`} mono />
          <KeyValue
            label="Password length policy"
            value={`${config.password_policy.min_length}–${config.password_policy.max_length} characters`}
            mono
          />
          <KeyValue
            label="Uppercase & special required"
            value={
              config.password_policy.require_uppercase && config.password_policy.require_special
                ? "Yes (A-Z + ASCII punctuation)"
                : "Configured via env"
            }
          />
          <KeyValue label="Product name" value={config.product_name} />
        </dl>
      </Card>
    </div>
  );

  const tabs: TabDefinition[] = [
    { id: "overview", label: "Overview", content: overviewContent },
    {
      id: "monitoring",
      label: "Monitoring",
      content: (
        <LazyAdminMonitoringPanel
          rateLimitSeconds={rateLimitSeconds}
          onRateLimit={setRateLimitSeconds}
          onServerWaking={triggerWaking}
          onReady={markReady}
        />
      ),
    },
    {
      id: "users",
      label: "Users",
      content: <LazyAdminUsersView />,
    },
    {
      id: "settings",
      label: "Settings",
      content: settingsContent,
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Administration"
        subtitle="Cryptographic audit-log chain verification, operational monitoring, staff users, & runtime configuration."
      />

      {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

      <Tabs tabs={tabs} activeId={activeTab} onChange={setActiveTab} />
    </div>
  );
}
