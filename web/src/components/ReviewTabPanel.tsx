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
  Gavel,
  Printer,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import { clsx } from "clsx";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { usePublicConfig } from "@/lib/public-config";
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
import { Alert, Dialog, Tooltip } from "@/components/ui/Interactive";

const LazyRuleDetailDialog = dynamic(() => import("@/components/RuleDetailDialog"), {
  loading: () => null,
});

let cachedThresholds: { t_low_percent: number; t_high_percent: number } | null = null;

const SECTION_LINKS = [
  { id: "review-verification", label: "Verification" },
  { id: "review-risk", label: "Risk" },
  { id: "review-factors", label: "Factors" },
  { id: "review-policy", label: "Policy" },
  { id: "review-memo", label: "Memo" },
] as const;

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
  const pct =
    probability !== null && Number.isFinite(probability)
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
    <div className="space-y-1.5">
      <svg
        role="img"
        aria-label={ariaSummary}
        viewBox="0 0 600 84"
        className="h-auto w-full max-w-2xl"
      >
        <title>{ariaSummary}</title>
        <rect
          x={barX}
          y={barY}
          width={lowW}
          height={barH}
          rx={3}
          fill="#bbf7d0"
          stroke="#15803d"
          strokeWidth="1"
        />
        <rect
          x={barX + lowW}
          y={barY}
          width={midW}
          height={barH}
          fill="#fde68a"
          stroke="#b45309"
          strokeWidth="1"
        />
        <rect
          x={barX + lowW + midW}
          y={barY}
          width={highW}
          height={barH}
          rx={3}
          fill="#fecdd3"
          stroke="#be123c"
          strokeWidth="1"
        />

        <line
          x1={barX + lowW}
          y1={barY - 4}
          x2={barX + lowW}
          y2={barY + barH + 14}
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray="3 2"
        />
        <text
          x={barX + lowW}
          y={barY + barH + 26}
          textAnchor="middle"
          fontSize="11"
          fontWeight="600"
          fill="currentColor"
        >
          {tLowPercent.toFixed(1)}%
        </text>

        <line
          x1={barX + lowW + midW}
          y1={barY - 4}
          x2={barX + lowW + midW}
          y2={barY + barH + 14}
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray="3 2"
        />
        <text
          x={barX + lowW + midW}
          y={barY + barH + 26}
          textAnchor="middle"
          fontSize="11"
          fontWeight="600"
          fill="currentColor"
        >
          {tHighPercent.toFixed(1)}%
        </text>

        <text x={barX} y={barY + barH + 26} textAnchor="start" fontSize="10" fill="currentColor" opacity="0.75">
          0% (Low)
        </text>
        <text
          x={barX + barW}
          y={barY + barH + 26}
          textAnchor="end"
          fontSize="10"
          fill="currentColor"
          opacity="0.75"
        >
          100% (High)
        </text>

        {markerX !== null && (
          <g>
            <line x1={markerX} y1={10} x2={markerX} y2={barY + barH + 4} stroke="currentColor" strokeWidth="2.5" />
            <circle cx={markerX} cy={barY + barH / 2} r={6} fill="#1d4ed8" stroke="#ffffff" strokeWidth="2" />
            <text
              x={Math.max(40, Math.min(560, markerX))}
              y={12}
              textAnchor="middle"
              fontSize="11"
              fontWeight="700"
              fill="currentColor"
            >
              {riskDisplay}
            </text>
          </g>
        )}
      </svg>
      <p className="sr-only">{ariaSummary}</p>
    </div>
  );
}

export function ReviewTabPanel({
  applicationId,
  appStatus,
  applicantName,
  requestedLoanAmount,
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
  applicantName?: string;
  requestedLoanAmount?: number;
  latestDecision?: DecisionResult | null;
  officerId: string;
  officerRole: string;
  rateLimitSeconds: number;
  onRateLimit: (seconds: number) => void;
  onServerWaking: () => void;
  onGoToDocumentTab: () => void;
  onDecisionRecorded: (result: DecisionResult) => Promise<void> | void;
}) {
  const config = usePublicConfig();
  const [review, setReview] = useState<ReviewPacket | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notScored, setNotScored] = useState(false);
  const [thresholds, setThresholds] = useState(
    cachedThresholds ?? { t_low_percent: 13.2, t_high_percent: 29.0 }
  );
  const [selectedRuleId, setSelectedRuleId] = useState<string | null>(null);
  const [copiedMemo, setCopiedMemo] = useState(false);
  const [activeSection, setActiveSection] = useState<string>(SECTION_LINKS[0].id);
  const [mobileDecisionOpen, setMobileDecisionOpen] = useState(false);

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

  // Lightweight scroll-spy across review sections
  useEffect(() => {
    if (!review || typeof window === "undefined") return;
    const handleScroll = () => {
      let current: string = SECTION_LINKS[0].id;
      for (const sec of SECTION_LINKS) {
        const el = document.getElementById(sec.id);
        if (el) {
          const rect = el.getBoundingClientRect();
          if (rect.top <= 200) {
            current = sec.id;
          }
        }
      }
      setActiveSection(current);
    };
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, [review]);

  if (isNotScoredYet || notScored) {
    return (
      <Card title="Underwriting Review Not Ready">
        <div className="space-y-3 text-sm text-muted">
          <p>
            This application has not been scored by the underwriting assistant yet. Upload a salary
            slip and run the assistant on the Document tab first.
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
          <p className="text-xs text-muted">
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
          <div className="flex items-center gap-2 text-sm text-[var(--danger-fg)]">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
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

  const coverageText =
    review.supplied_inputs_count != null
      ? `${review.supplied_inputs_count} of ${review.total_model_features ?? 205}`
      : review.input_coverage != null
        ? `${Math.round(review.input_coverage * 100)}%`
        : "13 of 205";

  const isGated = review.score_status === "insufficient_inputs";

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

  const decisionPanelElement = (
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
      onDecisionRecorded={async (res) => {
        setMobileDecisionOpen(false);
        await onDecisionRecorded(res);
      }}
    />
  );

  return (
    <div className="space-y-5 pb-20 lg:pb-0">
      {/* Sticky Review Summary Bar + Section Nav */}
      <div className="rounded-xl border border-border bg-surface/95 px-4 py-3 shadow-xs backdrop-blur">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            {applicantName && <span className="text-sm font-semibold text-primary">{applicantName}</span>}
            {requestedLoanAmount != null && (
              <span className="text-xs font-medium tabular-nums text-muted">
                {formatPkr(requestedLoanAmount)}
              </span>
            )}
            <Badge tone="info">
              Rec: {RECOMMENDATION_LABELS[review.recommendation] ?? review.recommendation}
            </Badge>
            <span className="font-mono text-sm font-bold tabular-nums text-primary">
              Risk: {isGated ? "Insufficient inputs" : review.calibrated_risk_display}
            </span>
            <ZoneBadge zone={review.zone} />
            <span
              data-testid="coverage-chip"
              className="inline-flex items-center rounded-full border border-border-strong bg-subtle px-2.5 py-0.5 text-xs font-medium text-primary"
            >
              Model input coverage {coverageText}
            </span>
          </div>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => window.print()}
            className="no-print"
          >
            <Printer className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Print review</span>
          </Button>
        </div>

        <nav
          aria-label="Review sections"
          className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-border pt-2.5 no-print"
        >
          {SECTION_LINKS.map((sec) => (
            <a
              key={sec.id}
              href={`#${sec.id}`}
              onClick={() => setActiveSection(sec.id)}
              className={clsx(
                "rounded-md px-2.5 py-1 text-xs font-medium transition-colors",
                activeSection === sec.id
                  ? "bg-accent text-accent-fg"
                  : "text-muted hover:bg-subtle hover:text-primary"
              )}
            >
              {sec.label}
            </a>
          ))}
        </nav>
      </div>

      {/* Two-Column Desktop Layout (Findings Left / Sticky Decision Right) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-5 lg:col-span-7 xl:col-span-8">
          {/* 1. Advisory Banner */}
          <section aria-labelledby="review-advisory-heading">
            <Alert tone="info" title="Advisory only. A human officer decides.">
              <div className="flex items-start gap-2">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span id="review-advisory-heading">{review.advisory_notice}</span>
              </div>
            </Alert>
          </section>

          {/* 2. Recommendation Card */}
          <section aria-labelledby="review-rec-heading">
            <Card>
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 id="review-rec-heading" className="text-base font-semibold text-primary">
                      Policy Recommendation
                    </h2>
                    <p className="mt-1 text-xl font-bold text-primary">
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
                <p className="text-sm text-muted">
                  {RECOMMENDATION_DESCRIPTIONS[review.recommendation] ??
                    "Review supporting verification findings and policy citations below."}
                </p>
                {review.applicable_rule_ids.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    <span className="text-xs font-medium text-muted">Governing rules:</span>
                    {review.applicable_rule_ids.map((rid) => (
                      <button
                        key={rid}
                        type="button"
                        onClick={() => setSelectedRuleId(rid)}
                        className="inline-flex cursor-pointer items-center gap-1 rounded border border-[var(--info-border)] bg-[var(--info-bg)] px-2 py-0.5 font-mono text-xs font-medium text-[var(--info-fg)] hover:opacity-85"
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

          {/* 3. Verification Checklist */}
          <section id="review-verification" aria-labelledby="review-verif-heading">
            <Card>
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 id="review-verif-heading" className="text-base font-semibold text-primary">
                    Verification Checklist
                  </h2>
                  <div className="flex flex-wrap gap-4 text-xs text-muted tabular-nums">
                    <span>
                      Declared: <strong className="text-primary">{formatPkr(review.declared_monthly_income)}</strong>
                    </span>
                    <span>
                      Verified:{" "}
                      <strong className="text-primary">
                        {review.verified_net_salary != null ? formatPkr(review.verified_net_salary) : "Unavailable"}
                      </strong>
                    </span>
                  </div>
                </div>

                {checkRows.length === 0 ? (
                  <p className="text-sm text-muted">No verification findings recorded.</p>
                ) : (
                  <>
                    <div className="hidden md:block">
                      <Table caption="Verification findings and policy rule references">
                        <thead className="border-b border-border bg-subtle text-xs font-semibold text-muted">
                          <tr>
                            <th scope="col" className="px-3.5 py-2.5">Check</th>
                            <th scope="col" className="px-3.5 py-2.5">Status</th>
                            <th scope="col" className="px-3.5 py-2.5">Finding</th>
                            <th scope="col" className="px-3.5 py-2.5">Rule IDs</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {checkRows.map((row) => (
                            <tr key={`${row.category}-${row.key}`}>
                              <td className="px-3.5 py-2.5 font-medium text-primary">{row.label}</td>
                              <td className="px-3.5 py-2.5">
                                <VerificationStatusBadge status={row.status} />
                              </td>
                              <td className="px-3.5 py-2.5 text-muted">
                                <span>{row.detail}</span>
                                {row.severity && (
                                  <span className="ml-2 rounded border border-border bg-subtle px-1.5 py-0.5 font-mono text-[11px] text-primary">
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
                                      className="cursor-pointer rounded border border-[var(--info-border)] bg-[var(--info-bg)] px-1.5 py-0.5 font-mono text-xs text-[var(--info-fg)] hover:opacity-85"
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

                    <ul className="space-y-3 md:hidden">
                      {checkRows.map((row) => (
                        <li
                          key={`${row.category}-${row.key}-m`}
                          className="rounded-lg border border-border bg-subtle p-3 text-sm"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-semibold text-primary">{row.label}</span>
                            <VerificationStatusBadge status={row.status} />
                          </div>
                          <p className="mt-1.5 text-xs text-muted">{row.detail}</p>
                          <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
                            {row.severity && (
                              <span className="rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-primary">
                                {row.severity}
                              </span>
                            )}
                            {row.rule_ids.map((rid) => (
                              <button
                                key={rid}
                                type="button"
                                onClick={() => setSelectedRuleId(rid)}
                                className="cursor-pointer rounded border border-[var(--info-border)] bg-[var(--info-bg)] px-1.5 py-0.5 font-mono text-[var(--info-fg)]"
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

          {/* 4. Risk Panel */}
          <section id="review-risk" aria-labelledby="review-risk-heading">
            <Card>
              <div className="space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <h2 id="review-risk-heading" className="text-base font-semibold text-primary">
                      Calibrated Credit Risk
                    </h2>
                    <p className="mt-1 text-3xl font-bold tabular-nums text-primary">
                      {isGated ? "Not enough inputs to assess" : review.calibrated_risk_display}
                    </p>
                  </div>
                  <div className="flex flex-col items-start gap-1 sm:items-end">
                    <ZoneBadge zone={review.zone} />
                    <p className="text-xs tabular-nums text-muted">
                      Thresholds: {thresholds.t_low_percent.toFixed(1)}% /{" "}
                      {thresholds.t_high_percent.toFixed(1)}%
                    </p>
                  </div>
                </div>

                {isGated ? (
                  <div data-testid="coverage-gated-panel">
                    <Alert tone="warning" title="Coverage gate active">
                      Not enough inputs to assess calibrated risk ({coverageText} supplied). This
                      case routes to manual review without presenting a numeric risk percentage.
                    </Alert>
                  </div>
                ) : (
                  <div className="text-primary">
                    <RiskGaugeSvg
                      probability={review.calibrated_probability}
                      riskDisplay={review.calibrated_risk_display}
                      zone={review.zone}
                      tLowPercent={thresholds.t_low_percent}
                      tHighPercent={thresholds.t_high_percent}
                    />
                  </div>
                )}

                <div className="space-y-1 rounded-lg border border-border bg-subtle px-3.5 py-2.5 text-xs text-muted">
                  <p>The risk number comes only from the credit model, never from an LLM.</p>
                  {config.demo_mode && (
                    <p>
                      Demo applicants supply only a few of the model&apos;s 205 inputs, so treat the
                      percentage as a demonstration figure rather than a real credit decision.
                    </p>
                  )}
                </div>
              </div>
            </Card>
          </section>

          {/* 5. Top-5 Model Factors */}
          <section id="review-factors" aria-labelledby="review-factors-heading">
            <Card>
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 id="review-factors-heading" className="text-base font-semibold text-primary">
                    Top-5 Model Factors (TreeSHAP Associations)
                  </h2>
                  <span className="text-xs text-muted">
                    Associations in the model, not causes.
                  </span>
                </div>

                {review.top_factors.length === 0 ? (
                  <p className="text-sm text-muted">Feature attribution details unavailable.</p>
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
                          className="rounded-lg border border-border bg-subtle p-3 text-sm"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div>
                              <Tooltip content={`Raw feature: ${fac.feature}`}>
                                <span className="cursor-help font-medium text-primary underline decoration-dotted underline-offset-2">
                                  {fac.friendly_name}
                                </span>
                              </Tooltip>
                              {fac.value !== null && fac.value !== undefined && (
                                <span className="ml-2 text-xs tabular-nums text-muted">
                                  (value: {String(fac.value)})
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-2 text-xs">
                              <Badge tone={raises ? "danger" : "success"}>{fac.direction}</Badge>
                              <span className="font-mono font-semibold tabular-nums text-primary">
                                {fac.contribution >= 0 ? "+" : ""}
                                {fac.contribution.toFixed(3)}
                              </span>
                            </div>
                          </div>
                          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-surface">
                            <div
                              className={clsx(
                                "h-full rounded-full transition-all",
                                raises ? "bg-[var(--danger-fg)]" : "bg-[var(--success-fg)]"
                              )}
                              style={{ width: `${pctWidth}%` }}
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            </Card>
          </section>

          {/* 6. Policy Citations */}
          <section id="review-policy" aria-labelledby="review-policy-heading">
            <Card>
              <div className="space-y-4">
                <h2 id="review-policy-heading" className="text-base font-semibold text-primary">
                  Policy Citations
                </h2>

                <details open className="rounded-lg border border-border bg-subtle px-3.5 py-2.5">
                  <summary className="flex cursor-pointer items-center justify-between text-sm font-semibold text-primary">
                    <span>Rules applied (deterministic)</span>
                    <ChevronDown className="h-4 w-4 text-muted" aria-hidden="true" />
                  </summary>
                  <div className="mt-3">
                    {review.applicable_rule_ids.length === 0 ? (
                      <p className="text-xs text-muted">No policy exceptions or blocking rules triggered.</p>
                    ) : (
                      <ul className="space-y-2 text-xs">
                        {review.applicable_rule_ids.map((rid) => (
                          <li
                            key={rid}
                            className="flex flex-wrap items-start justify-between gap-2 rounded-md border border-border bg-surface p-2.5"
                          >
                            <div className="space-y-0.5">
                              <button
                                type="button"
                                onClick={() => setSelectedRuleId(rid)}
                                className="cursor-pointer font-mono font-semibold text-accent hover:underline"
                              >
                                {rid}
                              </button>
                              {review.rule_reasons[rid] && (
                                <p className="text-muted">{review.rule_reasons[rid]}</p>
                              )}
                            </div>
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => setSelectedRuleId(rid)}
                            >
                              View rule
                            </Button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </details>

                <details open className="rounded-lg border border-border bg-subtle px-3.5 py-2.5">
                  <summary className="flex cursor-pointer items-center justify-between text-sm font-semibold text-primary">
                    <span>Related rules retrieved (supporting evidence)</span>
                    <ChevronDown className="h-4 w-4 text-muted" aria-hidden="true" />
                  </summary>
                  <div className="mt-3">
                    {review.supporting_rules.length === 0 ? (
                      <p className="text-xs text-muted">No additional supporting policy snippets retrieved.</p>
                    ) : (
                      <ul className="space-y-2.5">
                        {review.supporting_rules.map((sr) => (
                          <li
                            key={sr.rule_id}
                            className="rounded-md border border-border bg-surface p-3 text-sm"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setSelectedRuleId(sr.rule_id)}
                                  className="cursor-pointer rounded border border-[var(--info-border)] bg-[var(--info-bg)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--info-fg)] hover:opacity-85"
                                >
                                  {sr.rule_id}
                                </button>
                                <span className="font-medium text-primary">{sr.title}</span>
                              </div>
                              <span className="text-xs tabular-nums text-muted">
                                Relevance: {sr.score.toFixed(3)}
                              </span>
                            </div>
                            <p className="mt-1.5 text-xs leading-relaxed text-muted">{sr.snippet}</p>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </details>
              </div>
            </Card>
          </section>

          {/* 7. Memo */}
          <section id="review-memo" aria-labelledby="review-memo-heading">
            <Card>
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <h2 id="review-memo-heading" className="text-base font-semibold text-primary">
                      Underwriting Memo
                    </h2>
                    <Badge tone={review.memo_source === "llm" ? "info" : "neutral"}>
                      {review.memo_source === "llm" ? "AI draft" : "Template"}
                    </Badge>
                  </div>
                  <div className="flex items-center gap-2 no-print">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => void handleCopyMemo()}
                    >
                      {copiedMemo ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-[var(--success-fg)]" aria-hidden="true" />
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

                <div className="rounded-lg border border-border bg-subtle p-4 text-sm leading-relaxed whitespace-pre-wrap text-primary">
                  {review.memo_text}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                  <p>Draft for the officer; verify against the facts above</p>
                  <span role="status" aria-live="polite" className="sr-only">
                    {copiedMemo ? "Memo copied to clipboard" : ""}
                  </span>
                </div>

                {latestDecision === null && review.validation_error && (
                  <p className="text-xs text-[var(--warning-fg)]">{review.validation_error}</p>
                )}

                <details className="rounded-lg border border-border bg-surface px-3.5 py-2 text-xs">
                  <summary className="flex cursor-pointer items-center justify-between font-medium text-primary">
                    <span>Processing notes &amp; recorded error codes</span>
                    <ChevronDown className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
                  </summary>
                  <div className="mt-2 text-muted">
                    {review.validation_error ? (
                      <p className="font-mono text-[var(--danger-fg)]">{review.validation_error}</p>
                    ) : (
                      <p>No pending graph validation errors recorded on this review packet.</p>
                    )}
                  </div>
                </details>
              </div>
            </Card>
          </section>
        </div>

        {/* Desktop Sticky Decision Column */}
        <aside
          aria-labelledby="review-decision-heading"
          className="hidden lg:col-span-5 lg:block xl:col-span-4"
        >
          <h2 id="review-decision-heading" className="sr-only">
            Human Underwriting Decision
          </h2>
          <div className="lg:sticky lg:top-24">{!mobileDecisionOpen && decisionPanelElement}</div>
        </aside>
      </div>

      {/* Mobile Sticky Bottom Action Bar + Radix Dialog Bottom Sheet */}
      <div className="fixed inset-x-0 bottom-0 z-20 border-t border-border bg-surface/95 px-4 py-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))] shadow-lg backdrop-blur lg:hidden no-print">
        <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold text-primary">
              Rec: {RECOMMENDATION_LABELS[review.recommendation] ?? review.recommendation}
            </p>
            <p className="text-[11px] tabular-nums text-muted">
              {isGated ? "Insufficient inputs" : review.calibrated_risk_display}
            </p>
          </div>
          <Button variant="primary" size="sm" onClick={() => setMobileDecisionOpen(true)}>
            <Gavel className="h-4 w-4" aria-hidden="true" />
            <span>
              {appStatus === "decided" || appStatus === "escalated" || appStatus === "documents_requested"
                ? "View decision"
                : "Record decision"}
            </span>
          </Button>
        </div>
      </div>

      <Dialog
        open={mobileDecisionOpen}
        title="Underwriting Decision"
        onClose={() => setMobileDecisionOpen(false)}
        maxWidthClass="max-w-lg"
      >
        {mobileDecisionOpen && decisionPanelElement}
      </Dialog>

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
