"use client";

import { useState } from "react";
import { AlertCircle, CheckCircle2, ShieldCheck, Terminal, XCircle } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { formatKarachiDateTime } from "@/lib/format";
import { AuditVerifyResponseSchema, type AuditVerifyResponse } from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import { Badge, Card } from "@/components/ui/DataDisplay";

export function AdminAuditView() {
  const { triggerWaking, markReady } = useServerStatus();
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

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Administration</h1>
        <p className="mt-1 text-sm text-slate-600">
          Cryptographic audit-log chain verification &amp; administrative governance boundaries.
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
              <li>Cannot view applicant documents, scores, memos, or application audit payloads.</li>
              <li>Cannot submit first or second underwriting decisions (enforced with HTTP 403).</li>
            </ul>
          </div>
        </div>
      </Card>

      <Card
        title="Tamper-Evident Audit Chain Verification"
        description="Recomputes every sequential SHA-256 entry hash in Postgres without exposing raw audit entries."
        actions={
          <Button
            onClick={() => void handleVerify()}
            loading={verifying}
            loadingLabel="Verifying..."
            disabled={rateLimitSeconds > 0}
          >
            Verify audit chain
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
              hashes from entry #1 through the current chain head.
            </p>
          )}

          {result && (
            <div
              role="status"
              aria-live="polite"
              className={
                result.valid
                  ? "rounded-md border border-emerald-300 bg-emerald-50 p-4 text-emerald-950"
                  : "rounded-md border border-rose-300 bg-rose-50 p-4 text-rose-950"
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
    </div>
  );
}
