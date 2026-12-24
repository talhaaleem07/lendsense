"use client";

import { useRef, useState, type FormEvent } from "react";
import { AlertCircle, CheckCircle2, Lock, Send } from "lucide-react";
import { clsx } from "clsx";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import {
  APPLICATION_STATUS_LABELS,
  formatKarachiDateTime,
  HUMAN_ACTION_LABELS,
  RECOMMENDATION_LABELS,
  RECOMMENDATION_TO_HUMAN_ACTION,
} from "@/lib/format";
import {
  DecisionRequestSchema,
  DecisionResultSchema,
  HUMAN_ACTION_VALUES,
  type DecisionResult,
  type HumanAction,
  type ReviewPacket,
} from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Badge, Card, StatusBadge, Stepper } from "@/components/ui/DataDisplay";
import { Textarea } from "@/components/ui/FormControls";
import { Alert, Dialog, useToast } from "@/components/ui/Interactive";

const MAX_REASON_LEN = 1000;

const ACTION_DESCRIPTIONS: Record<HumanAction, string> = {
  approve: "Approve application for disbursement subject to verification compliance.",
  decline: "Decline loan application based on credit risk or non-waivable policy rules.",
  request_documents: "Return case to applicant to supply certified or corrected salary documentation.",
  escalate: "Escalate case for senior risk committee review.",
};

export function DecisionPanel({
  applicationId,
  status,
  review,
  latestDecision,
  officerId,
  officerRole,
  rateLimitSeconds,
  onRateLimit,
  onServerWaking,
  onDecisionRecorded,
}: {
  applicationId: string;
  status: string;
  review: ReviewPacket;
  latestDecision?: DecisionResult | null;
  officerId: string;
  officerRole: string;
  rateLimitSeconds: number;
  onRateLimit: (seconds: number) => void;
  onServerWaking: () => void;
  onDecisionRecorded: (result: DecisionResult) => Promise<void> | void;
}) {
  const { pushToast } = useToast();
  const [selectedAction, setSelectedAction] = useState<HumanAction | "">("");
  const [reason, setReason] = useState("");
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [lastOutcome, setLastOutcome] = useState<DecisionResult | null>(null);

  const submittingRef = useRef(false);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  const flagSet = new Set(review.flags.map((f) => f.flag));
  const ruleSet = new Set(review.applicable_rule_ids);
  const hasInjection = flagSet.has("injection_present");
  const expectedAction = RECOMMENDATION_TO_HUMAN_ACTION[review.recommendation];

  const firstReview = review.first_review ?? latestDecision?.first_review ?? null;
  const secondReview = latestDecision?.second_review ?? null;

  // Determine read-only guard vs interactive authority (mirrored safely; API always remains authoritative)
  let readOnlyTitle: string | null = null;
  let readOnlyMessage: string | null = null;

  if (status === "decided" || status === "documents_requested" || status === "escalated") {
    readOnlyTitle = "Decision already recorded";
    readOnlyMessage =
      "This application has reached a post-review state and no further human decision actions are pending.";
  } else if (status === "awaiting_second_review") {
    if (officerRole !== "senior_officer") {
      readOnlyTitle = "This case needs a senior officer";
      readOnlyMessage =
        "Four-eyes second review and escalated cases require the senior_officer role (R-8.3, R-10.2).";
    } else if (firstReview?.officer_id && officerId && firstReview.officer_id === officerId) {
      readOnlyTitle = "A different senior officer must give the second review";
      readOnlyMessage = `Under four-eyes separation of duties (R-8.3), first reviewer ${firstReview.officer_id} cannot complete the second sign-off.`;
    }
  } else if (status === "pending_review") {
    if (officerRole === "admin") {
      readOnlyTitle = "Decision submission disabled for administrators";
      readOnlyMessage = "Admin accounts manage users and audit integrity and never decide loans (R-1.4).";
    } else if (
      officerRole === "officer" &&
      (hasInjection || review.recommendation === "escalate_senior_review")
    ) {
      readOnlyTitle = "This case needs a senior officer";
      readOnlyMessage = hasInjection
        ? "Quarantined documents triggering prompt-injection protection (R-4.8, R-10.2) must be reviewed by a senior officer."
        : "Escalated applications (R-10.2) require senior officer review.";
    }
  } else {
    readOnlyTitle = "Decision unavailable in current status";
    readOnlyMessage = `Application is currently "${APPLICATION_STATUS_LABELS[status] ?? status}".`;
  }

  const needsReasonHint = Boolean(
    status === "awaiting_second_review" ||
      (selectedAction && selectedAction !== expectedAction) ||
      (selectedAction === "approve" &&
        (review.recommendation === "request_documents" || hasInjection))
  );

  const needsOverrideWordHint = Boolean(
    selectedAction === "approve" && (review.recommendation === "request_documents" || hasInjection)
  );

  const reasonTrimmedLen = reason.trim().length;
  const reasonOverLimit = reason.length > MAX_REASON_LEN;

  const showFourEyesStepper = Boolean(
    review.requires_second_review ||
      firstReview ||
      secondReview ||
      status === "awaiting_second_review"
  );

  const fourEyesSteps: Array<{
    id: string;
    label: string;
    status: "done" | "current" | "upcoming";
  }> = [
    {
      id: "first",
      label: "First decision",
      status: firstReview ? "done" : status === "pending_review" ? "current" : "done",
    },
    {
      id: "second",
      label: "Second review",
      status: secondReview
        ? "done"
        : status === "awaiting_second_review"
          ? "current"
          : firstReview
            ? "done"
            : "upcoming",
    },
    {
      id: "completed",
      label: "Completed",
      status:
        status === "decided" || status === "escalated" || status === "documents_requested"
          ? "done"
          : "upcoming",
    },
  ];

  const handleOpenConfirm = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setSubmitError(null);
    if (!selectedAction) {
      setSubmitError("Select an underwriting decision action before submitting.");
      window.setTimeout(() => errorBannerRef.current?.focus(), 0);
      return;
    }
    const check = DecisionRequestSchema.safeParse({
      action: selectedAction,
      reason,
    });
    if (!check.success) {
      setSubmitError(check.error.issues[0]?.message ?? "Decision input exceeds limits.");
      window.setTimeout(() => errorBannerRef.current?.focus(), 0);
      return;
    }
    setConfirmOpen(true);
  };

  const handleConfirmedSubmit = async () => {
    if (!selectedAction || submitting || submittingRef.current || rateLimitSeconds > 0) return;
    submittingRef.current = true;
    setSubmitting(true);
    setSubmitError(null);

    try {
      const res = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/decision`,
        {
          method: "POST",
          body: { action: selectedAction, reason },
          schema: DecisionResultSchema,
          contextCode: "submit_decision",
          onServerWaking,
        }
      );
      setConfirmOpen(false);
      setLastOutcome(res.data);
      setReason("");
      setSelectedAction("");
      const auditSuffix = res.data.audit_id ? ` (Audit: ${res.data.audit_id})` : "";
      pushToast(
        res.data.status === "awaiting_second_review"
          ? `First review recorded. Case is awaiting second senior review.${auditSuffix}`
          : `Decision recorded: ${APPLICATION_STATUS_LABELS[res.data.status] ?? res.data.status}${auditSuffix}`,
        "success"
      );
      await onDecisionRecorded(res.data);
    } catch (err: unknown) {
      setConfirmOpen(false);
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          onRateLimit(err.retryAfterSeconds ?? 30);
          setSubmitError("Rate limit exceeded. Please wait before submitting again.");
        } else if (isServerUnavailableError(err)) {
          onServerWaking();
          setSubmitError("The backend server is waking up. Retry submitting shortly.");
        } else {
          setSubmitError(err.message);
        }
      } else {
        setSubmitError("Failed to submit decision. Please retry.");
      }
      window.setTimeout(() => errorBannerRef.current?.focus(), 0);
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  return (
    <Card
      title={status === "awaiting_second_review" ? "Second-Officer Decision (Four-Eyes)" : "Officer Decision"}
      description="Decisions execute through the LangGraph human_approval checkpoint using your authenticated session identity."
      className="no-print"
    >
      <div className="space-y-4">
        {showFourEyesStepper && (
          <div className="rounded-lg border border-border bg-subtle p-3">
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-muted">
              Four-eyes workflow
            </p>
            <Stepper steps={fourEyesSteps} />
          </div>
        )}

        {lastOutcome && (
          <div
            role="status"
            aria-live="polite"
            className="flex items-start gap-2.5 rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] px-4 py-3 text-sm text-[var(--success-fg)]"
          >
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-semibold">
                Decision submitted — status now &ldquo;
                {APPLICATION_STATUS_LABELS[lastOutcome.status] ?? lastOutcome.status}&rdquo;
              </p>
              <p className="mt-0.5 text-xs">
                Action: {HUMAN_ACTION_LABELS[lastOutcome.action] ?? lastOutcome.action}
                {lastOutcome.audit_id ? ` • Audit ID: ${lastOutcome.audit_id}` : ""}
              </p>
            </div>
          </div>
        )}

        {firstReview && (
          <div className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-bg)] p-4 text-sm text-[var(--warning-fg)]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-semibold">First Review Summary</p>
              <Badge tone="warning">
                {HUMAN_ACTION_LABELS[firstReview.action] ?? firstReview.action}
              </Badge>
            </div>
            <dl className="mt-2 grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
              <div>
                <dt className="opacity-80">First Officer ID</dt>
                <dd className="font-mono font-semibold">{firstReview.officer_id}</dd>
              </div>
              <div>
                <dt className="opacity-80">Recorded At</dt>
                <dd className="tabular-nums">{formatKarachiDateTime(firstReview.decided_at)}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="opacity-80">Written Rationale</dt>
                <dd className="mt-0.5 whitespace-pre-wrap">{firstReview.reason}</dd>
              </div>
            </dl>
          </div>
        )}

        {secondReview && (
          <div className="rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] p-4 text-sm text-[var(--success-fg)]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-semibold">Second Review Summary (Final Sign-Off)</p>
              <Badge tone="success">
                {HUMAN_ACTION_LABELS[secondReview.action] ?? secondReview.action}
              </Badge>
            </div>
            <dl className="mt-2 grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
              <div>
                <dt className="opacity-80">Second Officer ID</dt>
                <dd className="font-mono font-semibold">{secondReview.officer_id}</dd>
              </div>
              <div>
                <dt className="opacity-80">Recorded At</dt>
                <dd className="tabular-nums">{formatKarachiDateTime(secondReview.decided_at)}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="opacity-80">Written Rationale</dt>
                <dd className="mt-0.5 whitespace-pre-wrap">{secondReview.reason}</dd>
              </div>
            </dl>
          </div>
        )}

        {readOnlyTitle ? (
          <div
            role="status"
            className="flex items-start gap-2.5 rounded-lg border border-border bg-subtle px-4 py-3 text-sm text-primary"
          >
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-muted" aria-hidden="true" />
            <div className="space-y-1">
              <p className="font-semibold text-primary">{readOnlyTitle}</p>
              <p className="text-xs text-muted">{readOnlyMessage}</p>
              {latestDecision && (
                <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-muted">
                  <span>Current outcome:</span>
                  <StatusBadge status={latestDecision.status} />
                  {latestDecision.audit_id && (
                    <span className="font-mono text-muted">Audit: {latestDecision.audit_id}</span>
                  )}
                </div>
              )}
            </div>
          </div>
        ) : (
          <form onSubmit={handleOpenConfirm} className="space-y-4">
            {submitError && (
              <div
                ref={errorBannerRef}
                tabIndex={-1}
                role="alert"
                aria-live="assertive"
                className="flex items-start gap-2 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3.5 py-2.5 text-sm text-[var(--danger-fg)] focus:outline-none focus:ring-2 focus:ring-accent"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <div>
                  <p className="font-semibold">Decision refused</p>
                  <p className="mt-0.5 text-xs sm:text-sm">{submitError}</p>
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-subtle px-3.5 py-2 text-xs text-muted">
              <span>
                Acting Officer:{" "}
                <strong className="font-mono text-primary">{officerId || "session"}</strong> (
                {officerRole.replace("_", " ")})
              </span>
              <span>Verified Bearer JWT session</span>
            </div>

            {officerRole === "officer" && (ruleSet.has("R-3.1") || ruleSet.has("R-3.5")) && (
              <Alert tone="warning" title="Senior officer required for policy exception">
                Granting an approval exception for tenure (R-3.1) or debt-burden ratio (R-3.5)
                requires a senior_officer (R-10.1).
              </Alert>
            )}

            <fieldset className="space-y-2">
              <legend className="text-sm font-medium text-primary">
                Select action <span className="text-[var(--danger-fg)]">*</span>
              </legend>
              <div className="grid grid-cols-1 gap-2">
                {HUMAN_ACTION_VALUES.map((act) => {
                  const checked = selectedAction === act;
                  const isRecommended = expectedAction === act;
                  return (
                    <label
                      key={act}
                      className={clsx(
                        "flex cursor-pointer items-start gap-2.5 rounded-lg border p-3 transition-colors duration-150",
                        checked
                          ? "border-accent bg-[var(--info-bg)]"
                          : "border-border bg-surface hover:border-border-strong hover:bg-subtle/50"
                      )}
                    >
                      <input
                        type="radio"
                        name="decision_action"
                        value={act}
                        checked={checked}
                        onChange={() => {
                          setSelectedAction(act);
                          setSubmitError(null);
                        }}
                        className="mt-1 h-4 w-4 accent-[var(--accent)]"
                      />
                      <span className="flex-1 text-sm">
                        <span className="flex flex-wrap items-center gap-2 font-semibold text-primary">
                          <span>{HUMAN_ACTION_LABELS[act]}</span>
                          {isRecommended && <Badge tone="info">Matches assistant</Badge>}
                        </span>
                        <span className="mt-0.5 block text-xs text-muted">
                          {ACTION_DESCRIPTIONS[act]}
                        </span>
                      </span>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            <div>
              <Textarea
                label={
                  needsReasonHint
                    ? "Written rationale (required)"
                    : "Written rationale (optional when confirming)"
                }
                name="decision_reason"
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                rows={4}
                maxLength={1200}
                placeholder="Summarize verification evidence, risk zone rationale, and policy rule references (e.g., R-5.1, R-8.2)..."
                hint={
                  needsOverrideWordHint
                    ? 'Guidance: approving against "request_documents" or quarantine is refused unless the rationale explicitly records a valid override.'
                    : needsReasonHint
                      ? "Guidance: written rationale is required whenever overriding the recommendation or recording a second review (R-8.2)."
                      : "Optional when matching the assistant recommendation; required for any override or second review."
                }
                error={reasonOverLimit ? "Maximum 1000 characters allowed." : undefined}
              />
              <p
                className={clsx(
                  "mt-1 text-right text-xs tabular-nums",
                  reasonOverLimit ? "font-semibold text-[var(--danger-fg)]" : "text-muted"
                )}
              >
                {reason.length} / {MAX_REASON_LEN} characters ({reasonTrimmedLen} trimmed)
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              <Button
                type="submit"
                disabled={submitting || rateLimitSeconds > 0 || reasonOverLimit}
                className="w-full sm:w-auto"
              >
                <Send className="h-4 w-4" aria-hidden="true" />
                <span>Submit decision</span>
              </Button>
            </div>
          </form>
        )}
      </div>

      <Dialog
        open={confirmOpen}
        title="Confirm Underwriting Decision"
        onClose={() => {
          if (!submitting) setConfirmOpen(false);
        }}
        maxWidthClass="max-w-lg"
      >
        <div className="space-y-4 text-sm">
          <p className="text-muted">
            Review the decision summary below before recording it to the immutable audit trail.
          </p>
          <dl className="space-y-2.5 rounded-lg border border-border bg-subtle p-3.5 text-xs">
            <div className="flex justify-between gap-2">
              <dt className="text-muted">System Recommendation</dt>
              <dd className="font-semibold text-primary">
                {RECOMMENDATION_LABELS[review.recommendation] ?? review.recommendation}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-muted">Chosen Action</dt>
              <dd className="font-semibold text-primary">
                {selectedAction ? HUMAN_ACTION_LABELS[selectedAction] : "—"}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-muted">Acting Officer (JWT)</dt>
              <dd className="font-mono font-semibold text-primary">{officerId}</dd>
            </div>
            <div>
              <dt className="text-muted">Written Reason</dt>
              <dd className="mt-1 whitespace-pre-wrap rounded border border-border bg-surface p-2 text-primary">
                {reason.trim() || "(None entered)"}
              </dd>
            </div>
          </dl>
          <div className="flex flex-wrap justify-end gap-2">
            <Button
              variant="secondary"
              disabled={submitting}
              onClick={() => setConfirmOpen(false)}
            >
              Cancel
            </Button>
            <Button
              variant={selectedAction === "decline" ? "danger" : "primary"}
              loading={submitting}
              loadingLabel="Submitting..."
              onClick={() => void handleConfirmedSubmit()}
            >
              Confirm decision
            </Button>
          </div>
        </div>
      </Dialog>
    </Card>
  );
}
