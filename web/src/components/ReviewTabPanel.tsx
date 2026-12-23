"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  Copy,
  FileWarning,
  Printer,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import { clsx } from "clsx";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import {
  formatPkr,
  RECOMMENDATION_DESCRIPTIONS,
  RECOMMENDATION_LABELS,
} from "@/lib/format";
import {
  PolicyRulesListResponseSchema,
  ReviewPacketSchema,
  type DecisionResult,
  type PolicyRulesListResponse,
  type ReviewPacket,
  type VerificationCheckItem,
} from "@/lib/schemas";
import { DecisionPanel } from "@/components/DecisionPanel";
import { Button } from "@/components/ui/Button";
import { Badge, Card, Skeleton, Spinner, Table, ZoneBadge } from "@/components/ui/DataDisplay";

const LazyRuleDetailDialog = dynamic(() => import("@/components/RuleDetailDialog"), {
  loading: () => null,
});

let cachedThresholds: { t_low_percent: number; t_high_percent: number } | null = null;

function buildFallbackChecks(review: ReviewPacket): VerificationCheckItem[] {
  return review.flags.map((flg) => ({
    key: flg.flag,
    category: "document",
    label: flg.flag.replace(/_/g, " "),
    status:
      flg.flag === "income_mismatch" && flg.severity !== "above_escalation_threshold"
        ? "attention"
        : "blocking",
    rule_ids: flg.rule_ids,
    severity: flg.severity,
    detail:
      flg.flag === "injection_present"
        ? "Document contained instruction-like text and was quarantined."
        : flg.summary,
  }));
}

function VerificationStatusBadge({ status }: { status: VerificationCheckItem["status"] }) {
  if (status === "pass") {
    return (
      <Badge tone="success" icon={<CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />}>
        Pass
      </Badge>
    );
  }
  if (status === "attention") {
    return (
      <Badge tone="warning" icon={<AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />}>
        Attention
      </Badge>
    );
  }
  if (status === "blocking") {
    return (
      <Badge tone="danger" icon={<XCircle className="h-3.5 w-3.5" aria-hidden="true" />}>
        Blocking
      </Badge>
    );
  }
  return (
    <Badge tone="neutral" icon={<FileWarning className="h-3.5 w-3.5" aria-hidden="true" />}>
      Unavailable
    </Badge>
  );
}

function RiskGaugeSvg({
  probability,
  riskDisplay,
  zone,
  tLowPercent,
  tHighPercent,
}: {
  probability: number | null;
  riskDisplay: string;
  zone: string;
  tLowPercent: number;
  tHighPercent: number;
}) {
  const pct = probability !== null && Number.isFinite(probability)
    ? Math.max(0, Math.min(100, probability * 100))
    : null;
  const barX = 16;
  const barY = 24;
  const barW = 568;
  const barH = 18;
  const lowW = (tLowPercent / 100) * barW;
  const midW = ((tHighPercent - tLowPercent) / 100) * barW;
  const highW = barW - lowW - midW;
  const markerX = pct !== null ? barX + (pct / 100) * barW : null;

  const ariaSummary =
    pct !== null
      ? `Calibrated default risk ${riskDisplay} in ${zone} zone. Threshold boundaries at ${tLowPercent.toFixed(1)}% (approve-eligible limit) and ${tHighPercent.toFixed(1)}% (decline cutoff).`
      : `Risk score unavailable. Threshold boundaries at ${tLowPercent.toFixed(1)}% and ${tHighPercent.toFixed(1)}%.`;

  return (
    <svg
      role="img"
      aria-label={ariaSummary}
      viewBox="0 0 600 84"
      className="h-auto w-full max-w-2xl"
    >
      <title>{ariaSummary}</title>
      <rect x={barX} y={barY} width={lowW} height={barH} rx={3} fill="#bbf7d0" stroke="#15803d" strokeWidth="1" />
      <rect x={barX + lowW} y={barY} width={midW} height={barH} fill="#fde68a" stroke="#b45309" strokeWidth="1" />
      <rect x={barX + lowW + midW} y={barY} width={highW} height={barH} rx={3} fill="#fecdd3" stroke="#be123c" strokeWidth="1" />

      {/* Threshold ticks */}
      <line x1={barX + lowW} y1={barY - 4} x2={barX + lowW} y2={barY + barH + 14} stroke="#1e293b" strokeWidth="1.5" strokeDasharray="3 2" />
      <text x={barX + lowW} y={barY + barH + 26} textAnchor="middle" fontSize="11" fontWeight="600" fill="#1e293b">
        {tLowPercent.toFixed(1)}%
      </text>

      <line x1={barX + lowW + midW} y1={barY - 4} x2={barX + lowW + midW} y2={barY + barH + 14} stroke="#1e293b" strokeWidth="1.5" strokeDasharray="3 2" />
      <text x={barX + lowW + midW} y={barY + barH + 26} textAnchor="middle" fontSize="11" fontWeight="600" fill="#1e293b">
        {tHighPercent.toFixed(1)}%
      </text>

      <text x={barX} y={barY + barH + 26} textAnchor="start" fontSize="10" fill="#475569">
        0% (Low)
      </text>
      <text x={barX + barW} y={barY + barH + 26} textAnchor="end" fontSize="10" fill="#475569">
        100% (High)
      </text>

      {/* Applicant marker */}
      {markerX !== null && (
        <g>
          <line x1={markerX} y1={10} x2={markerX} y2={barY + barH + 4} stroke="#0f172a" strokeWidth="2.5" />
          <circle cx={markerX} cy={barY + barH / 2} r={6} fill="#1d4ed8" stroke="#ffffff" strokeWidth="2" />
          <text
            x={Math.max(40, Math.min(560, markerX))}
            y={12}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fill="#0f172a"
          >
            {riskDisplay}
          </text>
        </g>
      )}
    </svg>
  );
}

export function ReviewTabPanel({
  applicationId,
  appStatus,
  latestDecision,
  officerId,
  officerRole,
  rateLimitSeconds,
  onRateLimit,
  onServerWaking,
  onGoToDocumentTab,
  onDecisionRecorded,
}: {
  applicationId: string;
  appStatus: string;
  latestDecision?: DecisionResult | null;
  officerId: string;
  officerRole: string;
  rateLimitSeconds: number;
  onRateLimit: (seconds: number) => void;
  onServerWaking: () => void;
  onGoToDocumentTab: () => void;
  onDecisionRecorded: (result: DecisionResult) => Promise<void> | void;
}) {
  const [review, setReview] = useState<ReviewPacket | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notScored, setNotScored] = useState(false);
  const [thresholds, setThresholds] = useState(
    cachedThresholds ?? { t_low_percent: 13.2, t_high_percent: 29.0 }
  );
  const [selectedRuleId, setSelectedRuleId] = useState<string | null>(null);
  const [copiedMemo, setCopiedMemo] = useState(false);

  const isNotScoredYet = appStatus === "received" || appStatus === "document_uploaded";
  const isScoring = appStatus === "scoring";

  const fetchReviewData = useCallback(async () => {
    if (isNotScoredYet || isScoring) return;
    setLoading(true);
    setLoadError(null);
    setNotScored(false);
    try {
      const revRes = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/review`,
        {
          method: "GET",
          schema: ReviewPacketSchema,
          contextCode: "review_packet",
          onServerWaking,
        }
      );
      setReview(revRes.data);

      if (!cachedThresholds) {
        try {
          const rulesRes = await bffRequest("/api/bff/policy/rules", {
            method: "GET",
            schema: PolicyRulesListResponseSchema,
            contextCode: "policy_thresholds",
          });
          const data: PolicyRulesListResponse = rulesRes.data;
          cachedThresholds = data.thresholds;
          setThresholds(data.thresholds);
        } catch {
          // Keep safe defaults (13.2% / 29.0%) if threshold lookup fails transiently
        }
      }
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 409) {
          setNotScored(true);
        } else if (err.status === 429) {
          onRateLimit(err.retryAfterSeconds ?? 30);
          setLoadError("Rate limit exceeded while loading review packet.");
        } else if (isServerUnavailableError(err)) {
          onServerWaking();
          setLoadError("Backend server is waking up. Retry loading the review packet shortly.");
        } else {
          setLoadError(err.message);
        }
      } else {
        setLoadError("Unable to load review packet right now.");
      }
    } finally {
      setLoading(false);
    }
  }, [applicationId, isNotScoredYet, isScoring, onRateLimit, onServerWaking]);

  useEffect(() => {
    if (isNotScoredYet || isScoring) return;
    let active = true;
    void Promise.resolve().then(() => {
      if (active) void fetchReviewData();
    });
    return () => {
      active = false;
    };
  }, [fetchReviewData, isNotScoredYet, isScoring, appStatus]);

  if (isNotScoredYet || notScored) {
    return (
      <Card title="Underwriting Review Not Ready">
        <div className="space-y-3 text-sm text-slate-700">
          <p>
            This application has not been scored by the underwriting assistant yet. Upload a synthetic
            salary slip and run the assistant on the Document tab first.
          </p>
          <Button variant="primary" onClick={onGoToDocumentTab} className="no-print">
            Go to Document &amp; Scoring tab
          </Button>
        </div>
      </Card>
    );
  }

  if (isScoring) {
    return (
      <Card title="Assistant Scoring in Progress">
        <div className="space-y-3 py-2">
          <Spinner label="Scoring run in progress — polling for review packet completion..." />
          <p className="text-xs text-slate-600">
            This panel updates automatically once scoring finishes and moves to Pending review.
          </p>
        </div>
      </Card>
    );
  }

  if (loading && !review) {
    return (
      <div className="space-y-4" aria-label="Loading underwriting review packet">
        <Skeleton className="h-14 w-full" />
        <Skeleton className="h-40 w-full" />
        <Skeleton className="h-56 w-full" />
      </div>
    );
  }

  if (loadError && !review) {
    return (
      <Card>
        <div role="alert" className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm text-rose-900">
            <AlertCircle className="h-4 w-4 text-rose-700" aria-hidden="true" />
            <span>{loadError}</span>
          </div>
          <Button variant="secondary" onClick={() => void fetchReviewData()}>
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Retry</span>
          </Button>
        </div>
      </Card>
    );
  }

  if (!review) return null;

  const checkRows =
    review.verification_checks && review.verification_checks.length > 0
      ? review.verification_checks
      : buildFallbackChecks(review);

  const maxFactorAbs = Math.max(
    0.05,
    ...review.top_factors.map((f) => Math.abs(f.contribution))
  );

  const handleCopyMemo = async () => {
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(review.memo_text);
        setCopiedMemo(true);
        window.setTimeout(() => setCopiedMemo(false), 2000);
      }
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  return (
    <div className="space-y-5">
      {/* 1. Advisory Banner */}
      <section aria-labelledby="review-advisory-heading">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-blue-200 bg-blue-50 px-4 py-3 text-sm text-blue-950">
          <div className="flex items-center gap-2.5">
            <ShieldAlert className="h-4 w-4 shrink-0 text-blue-800" aria-hidden="true" />
            <div>
              <h2 id="review-advisory-heading" className="font-semibold">
                Advisory only. A human officer decides.
              </h2>
              <p className="text-xs text-blue-900">{review.advisory_notice}</p>
            </div>
          </div>
          <Button
            variant="secondary"
            onClick={() => window.print()}
            className="no-print min-h-9 px-3 py-1 text-xs"
          >
            <Printer className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Print review</span>
          </Button>
        </div>
      </section>

      {/* 2. Recommendation Card */}
      <section aria-labelledby="review-rec-heading">
        <Card>
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 id="review-rec-heading" className="text-base font-semibold text-slate-900">
                  Policy Recommendation
                </h2>
                <p className="mt-1 text-xl font-bold text-slate-900">
                  {RECOMMENDATION_LABELS[review.recommendation] ?? review.recommendation}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {review.requires_second_review && (
                  <Badge tone="warning">Second review required</Badge>
                )}
                <ZoneBadge zone={review.zone} />
              </div>
            </div>
            <p className="text-sm text-slate-700">
              {RECOMMENDATION_DESCRIPTIONS[review.recommendation] ??
                "Review supporting verification findings and policy citations below."}
            </p>
            {review.applicable_rule_ids.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-xs font-medium text-slate-600">Governing rules:</span>
                {review.applicable_rule_ids.map((rid) => (
                  <button
                    key={rid}
                    type="button"
                    onClick={() => setSelectedRuleId(rid)}
                    className="inline-flex items-center gap-1 rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono text-xs font-medium text-blue-900 hover:bg-blue-100 cursor-pointer"
                  >
                    <BookOpen className="h-3 w-3" aria-hidden="true" />
                    <span>{rid}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </Card>
      </section>

      {/* 3. Risk Panel */}
      <section aria-labelledby="review-risk-heading">
        <Card>
          <div className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 id="review-risk-heading" className="text-base font-semibold text-slate-900">
                    Calibrated Credit Risk
                  </h2>
                  <span
                    data-testid="coverage-chip"
                    className="inline-flex items-center rounded-full border border-slate-300 bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-800"
                  >
                    Model input coverage{" "}
                    {review.supplied_inputs_count != null
                      ? `${review.supplied_inputs_count} of ${review.total_model_features ?? 205}`
                      : review.input_coverage != null
                        ? `${Math.round(review.input_coverage * 100)}%`
                        : "13 of 205"}
                  </span>
                </div>
                <p className="mt-1 text-3xl font-bold tabular-nums text-slate-900">
                  {review.score_status === "insufficient_inputs"
                    ? "Not enough inputs to assess"
                    : review.calibrated_risk_display}
                </p>
              </div>
              <div className="flex flex-col items-start sm:items-end gap-1">
                <ZoneBadge zone={review.zone} />
                <p className="text-xs text-slate-600 tabular-nums">
                  Policy bands: Low &lt; {thresholds.t_low_percent.toFixed(1)}% • Medium{" "}
                  {thresholds.t_low_percent.toFixed(1)}%–{thresholds.t_high_percent.toFixed(1)}% • High ≥{" "}
                  {thresholds.t_high_percent.toFixed(1)}%
                </p>
              </div>
            </div>

            {review.score_status === "insufficient_inputs" ? (
              <div
                data-testid="coverage-gated-panel"
                role="status"
                className="rounded-md border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950"
              >
                <p className="font-semibold">Not enough inputs to assess</p>
                <p className="mt-1 text-xs text-amber-900">
                  Model input coverage ({review.supplied_inputs_count ?? 0} of{" "}
                  {review.total_model_features ?? 205} features) is below the configured minimum
                  coverage gate. Numeric risk is withheld and manual officer review is required
                  (reason: insufficient_model_inputs).
                </p>
              </div>
            ) : (
              <RiskGaugeSvg
                probability={review.calibrated_probability}
                riskDisplay={review.calibrated_risk_display}
                zone={review.zone}
                tLowPercent={thresholds.t_low_percent}
                tHighPercent={thresholds.t_high_percent}
              />
            )}

            <div className="space-y-1 text-xs text-slate-600">
              <p className="font-medium text-slate-800">
                The risk number comes only from the credit model
              </p>
              <p>
                {review.score_status === "insufficient_inputs"
                  ? "Raw and calibrated model outputs are recorded for audit only and withheld from display when input coverage is below the minimum threshold."
                  : "Demo applicants supply only a few of the model's 205 inputs, so this score demonstrates the pipeline and is not a real assessment."}
              </p>
            </div>
          </div>
        </Card>
      </section>

      {/* 4. Verification Findings & Eligibility Table */}
      <section aria-labelledby="review-verification-heading">
        <Card>
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2
                id="review-verification-heading"
                className="text-base font-semibold text-slate-900"
              >
                Verification &amp; Eligibility Findings
              </h2>
              <div className="flex flex-wrap gap-3 text-xs tabular-nums text-slate-700">
                <span>Declared: {formatPkr(review.declared_monthly_income)}</span>
                <span>
                  Verified Net:{" "}
                  {review.verified_net_salary !== null
                    ? formatPkr(review.verified_net_salary)
                    : "Unavailable"}
                </span>
              </div>
            </div>

            {checkRows.length === 0 ? (
              <p className="text-sm text-slate-600">All verification checks passed cleanly.</p>
            ) : (
              <>
                <div className="hidden md:block">
                  <Table caption="Verification checks and eligibility findings">
                    <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-600">
                      <tr>
                        <th className="px-3.5 py-2.5">Check</th>
                        <th className="px-3.5 py-2.5">Status</th>
                        <th className="px-3.5 py-2.5">Details</th>
                        <th className="px-3.5 py-2.5">Rules</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 text-sm">
                      {checkRows.map((row) => (
                        <tr key={`${row.category}-${row.key}`}>
                          <td className="px-3.5 py-2.5 font-medium text-slate-900">
                            {row.label}
                          </td>
                          <td className="px-3.5 py-2.5">
                            <VerificationStatusBadge status={row.status} />
                          </td>
                          <td className="px-3.5 py-2.5 text-slate-700">
                            <span>{row.detail}</span>
                            {row.months_old !== null && row.months_old !== undefined && (
                              <span className="ml-2 text-xs text-slate-500 tabular-nums">
                                ({row.months_old} mo old)
                              </span>
                            )}
                            {row.severity && (
                              <span className="ml-2 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                                {row.severity}
                              </span>
                            )}
                          </td>
                          <td className="px-3.5 py-2.5">
                            <div className="flex flex-wrap gap-1">
                              {row.rule_ids.map((rid) => (
                                <button
                                  key={rid}
                                  type="button"
                                  onClick={() => setSelectedRuleId(rid)}
                                  className="rounded border border-blue-200 bg-blue-50 px-1.5 py-0.5 font-mono text-xs text-blue-900 hover:bg-blue-100 cursor-pointer"
                                >
                                  {rid}
                                </button>
                              ))}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </Table>
                </div>

                {/* Narrow-screen cards (< 768px / 360px safe) */}
                <ul className="space-y-3 md:hidden">
                  {checkRows.map((row) => (
                    <li
                      key={`${row.category}-${row.key}-m`}
                      className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900">{row.label}</span>
                        <VerificationStatusBadge status={row.status} />
                      </div>
                      <p className="mt-1.5 text-xs text-slate-700">{row.detail}</p>
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600">
                        {row.severity && (
                          <span className="rounded bg-white px-1.5 py-0.5 font-mono border border-slate-200">
                            {row.severity}
                          </span>
                        )}
                        {row.rule_ids.map((rid) => (
                          <button
                            key={rid}
                            type="button"
                            onClick={() => setSelectedRuleId(rid)}
                            className="rounded border border-blue-200 bg-blue-50 px-1.5 py-0.5 font-mono text-blue-900 cursor-pointer"
                          >
                            {rid}
                          </button>
                        ))}
                      </div>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        </Card>
      </section>

      {/* 5. Top-5 Model Factors */}
      <section aria-labelledby="review-factors-heading">
        <Card>
          <div className="space-y-4">
            <h2 id="review-factors-heading" className="text-base font-semibold text-slate-900">
              Top-5 Model Factors (TreeSHAP Associations)
            </h2>

            {review.top_factors.length === 0 ? (
              <p className="text-sm text-slate-600">Feature attribution details unavailable.</p>
            ) : (
              <ul className="space-y-3">
                {review.top_factors.map((fac) => {
                  const pctWidth = Math.max(
                    4,
                    Math.round((Math.abs(fac.contribution) / maxFactorAbs) * 100)
                  );
                  const raises = fac.contribution > 0 || fac.direction.includes("raise");
                  return (
                    <li
                      key={fac.feature}
                      className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <span className="font-medium text-slate-900">{fac.friendly_name}</span>
                          {fac.value !== null && fac.value !== undefined && (
                            <span className="ml-2 text-xs text-slate-600 tabular-nums">
                              (value: {String(fac.value)})
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-2 text-xs">
                          <Badge tone={raises ? "danger" : "success"}>{fac.direction}</Badge>
                          <span className="font-mono font-semibold tabular-nums text-slate-900">
                            {fac.contribution >= 0 ? "+" : ""}
                            {fac.contribution.toFixed(3)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200" aria-hidden="true">
                        <div
                          className={clsx(
                            "h-full rounded-full",
                            raises ? "bg-rose-600" : "bg-emerald-600"
                          )}
                          style={{ width: `${pctWidth}%` }}
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}

            <p className="text-xs text-slate-600">
              Associations in the model, not causes. Gender, age, marital status, education and
              children are not model inputs.
            </p>
          </div>
        </Card>
      </section>

      {/* 6. Policy Citations (Two Separated Groups) */}
      <section aria-labelledby="review-policy-heading">
        <Card>
          <div className="space-y-5">
            <h2 id="review-policy-heading" className="text-base font-semibold text-slate-900">
              Policy Citations
            </h2>

            <div className="space-y-2.5">
              <h3 className="text-sm font-semibold text-slate-800">
                Rules applied (deterministic)
              </h3>
              {review.applicable_rule_ids.length === 0 ? (
                <p className="text-xs text-slate-600">No deterministic policy rule IDs recorded.</p>
              ) : (
                <ul className="space-y-2">
                  {review.applicable_rule_ids.map((rid) => (
                    <li
                      key={rid}
                      className="flex flex-wrap items-start gap-2.5 rounded-md border border-slate-200 bg-slate-50 p-3 text-sm"
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedRuleId(rid)}
                        className="shrink-0 rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono text-xs font-semibold text-blue-900 hover:bg-blue-100 cursor-pointer"
                      >
                        {rid}
                      </button>
                      <span className="text-xs leading-relaxed text-slate-700">
                        {review.rule_reasons[rid] ?? "Applied during deterministic policy evaluation."}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="space-y-2.5 border-t border-slate-200 pt-4">
              <h3 className="text-sm font-semibold text-slate-800">
                Related rules retrieved (supporting evidence)
              </h3>
              {review.supporting_rules.length === 0 ? (
                <p className="text-xs text-slate-600">No supporting retrieved rules attached.</p>
              ) : (
                <ul className="space-y-2">
                  {review.supporting_rules.map((sr) => (
                    <li
                      key={sr.rule_id}
                      className="rounded-md border border-slate-200 bg-white p-3 text-sm"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setSelectedRuleId(sr.rule_id)}
                            className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono text-xs font-semibold text-blue-900 hover:bg-blue-100 cursor-pointer"
                          >
                            {sr.rule_id}
                          </button>
                          <span className="font-medium text-slate-900">{sr.title}</span>
                        </div>
                        <span className="text-xs tabular-nums text-slate-500">
                          Relevance: {sr.score.toFixed(3)}
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-700">{sr.snippet}</p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </Card>
      </section>

      {/* 7. Memo */}
      <section aria-labelledby="review-memo-heading">
        <Card>
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 id="review-memo-heading" className="text-base font-semibold text-slate-900">
                  Underwriting Memo
                </h2>
                <Badge tone={review.memo_source === "llm" ? "info" : "neutral"}>
                  {review.memo_source === "llm" ? "AI draft" : "Template"}
                </Badge>
              </div>
              <div className="flex items-center gap-2 no-print">
                <Button variant="secondary" onClick={() => void handleCopyMemo()} className="min-h-9 px-3 py-1 text-xs">
                  {copiedMemo ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copy</span>
                    </>
                  )}
                </Button>
              </div>
            </div>

            <div className="rounded-md border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-900">
              {review.memo_text}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <p>Draft for the officer; verify against the facts above</p>
              <span role="status" aria-live="polite" className="sr-only">
                {copiedMemo ? "Memo copied to clipboard" : ""}
              </span>
            </div>

            {latestDecision === null && review.validation_error && (
              <p className="text-xs text-amber-800">{review.validation_error}</p>
            )}

            <details className="rounded-md border border-slate-200 bg-white px-3.5 py-2 text-xs">
              <summary className="flex cursor-pointer items-center justify-between font-medium text-slate-700">
                <span>Processing notes &amp; recorded error codes</span>
                <ChevronDown className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
              </summary>
              <div className="mt-2 text-slate-600">
                {review.validation_error ? (
                  <p className="font-mono text-rose-800">{review.validation_error}</p>
                ) : (
                  <p>No pending graph validation errors recorded on this review packet.</p>
                )}
              </div>
            </details>
          </div>
        </Card>
      </section>

      {/* 8. Decision Panel */}
      <section aria-labelledby="review-decision-heading">
        <h2 id="review-decision-heading" className="sr-only">
          Human Underwriting Decision
        </h2>
        <DecisionPanel
          applicationId={applicationId}
          status={appStatus}
          review={review}
          latestDecision={latestDecision}
          officerId={officerId}
          officerRole={officerRole}
          rateLimitSeconds={rateLimitSeconds}
          onRateLimit={onRateLimit}
          onServerWaking={onServerWaking}
          onDecisionRecorded={onDecisionRecorded}
        />
      </section>

      <LazyRuleDetailDialog
        ruleId={selectedRuleId}
        onClose={() => setSelectedRuleId(null)}
        onRateLimit={onRateLimit}
        onServerWaking={onServerWaking}
      />
    </div>
  );
}

export default ReviewTabPanel;
