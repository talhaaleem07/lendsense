const PKR_NUM_FMT = new Intl.NumberFormat("en-PK", {
  maximumFractionDigits: 0,
});

const KARACHI_DATE_TIME_FMT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Karachi",
  year: "numeric",
  month: "short",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

export function formatPkr(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) {
    return "—";
  }
  return `PKR ${PKR_NUM_FMT.format(Math.round(amount))}`;
}

export function formatPercentFromProbability(prob: number | null | undefined): string {
  if (prob === null || prob === undefined || !Number.isFinite(prob)) {
    return "—";
  }
  return `${(prob * 100).toFixed(2)}%`;
}

export function formatKarachiDateTime(iso: string | null | undefined): string {
  if (!iso) {
    return "—";
  }
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) {
    return "—";
  }
  return `${KARACHI_DATE_TIME_FMT.format(d)} PKT`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const APPLICATION_STATUS_LABELS: Record<string, string> = {
  received: "Received",
  document_uploaded: "Document uploaded",
  scoring: "Scoring in progress",
  pending_review: "Pending review",
  awaiting_second_review: "Awaiting 2nd review",
  decided: "Decided",
  documents_requested: "Documents requested",
  escalated: "Escalated",
};

export const ZONE_LABELS: Record<string, string> = {
  low: "Low risk",
  medium: "Medium risk",
  high: "High risk",
  unavailable: "Score unavailable",
};

export const RECOMMENDATION_LABELS: Record<string, string> = {
  approve_eligible: "Approve eligible",
  manual_review: "Manual review",
  request_documents: "Request documents",
  recommend_decline: "Recommend decline",
  escalate_senior_review: "Escalate (senior review)",
};

export const RECOMMENDATION_DESCRIPTIONS: Record<string, string> = {
  approve_eligible:
    "Low calibrated risk with all salary-slip verification and affordability checks passing; ready for human approval confirmation.",
  manual_review:
    "Moderate calibrated risk, quarantined text, or verification attention requires individual officer judgment before deciding.",
  request_documents:
    "Salary-slip verification detected missing, stale, or inconsistent document details; request certified documentation first.",
  escalate_senior_review:
    "Significant income variance (> 25%) or escalated policy finding requires independent Senior Officer review and four-eyes sign-off.",
  recommend_decline:
    "Calibrated default probability meets or exceeds the high-risk decline cutoff; confirm decline or record a justified override.",
};

export const RECOMMENDATION_TO_HUMAN_ACTION: Record<string, string> = {
  approve_eligible: "approve",
  recommend_decline: "decline",
  request_documents: "request_documents",
  escalate_senior_review: "escalate",
};

export const HUMAN_ACTION_LABELS: Record<string, string> = {
  approve: "Approve",
  decline: "Decline",
  request_documents: "Request documents",
  escalate: "Escalate",
};

export function formatRecommendation(rec: string | null | undefined): string {
  if (!rec) {
    return "—";
  }
  return RECOMMENDATION_LABELS[rec] ?? rec.replace(/_/g, " ");
}

export function formatScoreErrorCode(code: string | null | undefined): string {
  switch (code) {
    case "scoring_timeout":
      return "Scoring timed out before finishing. You can re-run the assistant safely.";
    case "scoring_stale_timeout":
      return "Previous scoring run stalled and was reset automatically. Please run the assistant again.";
    case "llm_auth_error":
      return "Upstream AI service authentication is temporarily unavailable.";
    case "scoring_cancelled":
      return "Scoring run was interrupted during service restart. Please retry.";
    case "scoring_failed":
      return "Scoring could not complete due to an internal error. Please try again.";
    default:
      return code ? `Scoring failed (${code}).` : "";
  }
}

export interface AuditEventSummaryInput {
  action: string;
  ts: string;
  payload: Record<string, unknown>;
}

/**
 * Format an audit log event into a safe human-readable sentence strictly from whitelisted fields.
 * Unknown event types display only the event type name and timestamp (never raw payload JSON).
 */
export function formatAuditEventSentence(ev: AuditEventSummaryInput): string {
  const p = ev.payload ?? {};
  switch (ev.action) {
    case "application_created": {
      const amt = typeof p.requested_loan_amount === "number" ? formatPkr(p.requested_loan_amount) : "requested loan";
      const term = typeof p.loan_term_months === "number" ? `${p.loan_term_months} months` : "unspecified term";
      return `Application submitted (${amt} over ${term}).`;
    }
    case "document_uploaded": {
      const ver = typeof p.version === "number" ? `v${p.version}` : "new version";
      const size = typeof p.size_bytes === "number" ? formatBytes(p.size_bytes) : "unknown size";
      const pages = typeof p.page_count === "number" ? `, ${p.page_count} page(s)` : "";
      return `Synthetic salary slip uploaded (${ver}, ${size}${pages}).`;
    }
    case "score_run": {
      const zone = typeof p.zone === "string" ? ZONE_LABELS[p.zone] ?? p.zone : "scored";
      const rec = typeof p.recommendation === "string" ? formatRecommendation(p.recommendation) : "pending";
      const prob = typeof p.calibrated_probability === "number" ? formatPercentFromProbability(p.calibrated_probability) : null;
      const ver = typeof p.document_version === "number" ? ` for slip v${p.document_version}` : "";
      return `Underwriting assistant scored${ver}: ${prob ? `${prob} calibrated risk ` : ""}(${zone}), recommendation "${rec}".`;
    }
    case "score_failed": {
      const code = typeof p.code === "string" ? p.code : "scoring_failed";
      return `Scoring run did not complete (error code: ${code}).`;
    }
    case "score_stale_recovered": {
      const code = typeof p.code === "string" ? p.code : "scoring_stale_timeout";
      return `Stale scoring lock recovered to document_uploaded (${code}).`;
    }
    case "decision_submitted": {
      const actRaw = typeof p.final_action === "string" ? p.final_action : typeof p.action === "string" ? p.action : "submitted";
      const act = HUMAN_ACTION_LABELS[actRaw] ?? actRaw;
      const statusAfter = typeof p.status_after === "string" ? APPLICATION_STATUS_LABELS[p.status_after] ?? p.status_after : "updated";
      const stageNote = p.requires_second_review === true && p.status_after === "awaiting_second_review"
        ? " (awaiting second officer review)"
        : "";
      return `Decision recorded: ${act} -> status "${statusAfter}"${stageNote}.`;
    }
    case "decision_refused": {
      const attemptedRaw = typeof p.attempted_action === "string" ? p.attempted_action : "action";
      const attempted = HUMAN_ACTION_LABELS[attemptedRaw] ?? attemptedRaw;
      const code = typeof p.reason_code === "string" ? p.reason_code : "policy_refusal";
      return `Attempted decision (${attempted}) was refused (${code}).`;
    }
    case "second_review": {
      const actRaw = typeof p.final_action === "string" ? p.final_action : "completed";
      const act = HUMAN_ACTION_LABELS[actRaw] ?? actRaw;
      const statusAfter = typeof p.status_after === "string" ? APPLICATION_STATUS_LABELS[p.status_after] ?? p.status_after : "finalized";
      const firstId = typeof p.first_officer_id === "string" ? p.first_officer_id : "1st officer";
      const secondId = typeof p.second_officer_id === "string" ? p.second_officer_id : "2nd officer";
      return `Four-eyes second review completed (${firstId} -> ${secondId}): ${act} -> status "${statusAfter}".`;
    }
    default:
      return `Event "${ev.action}" recorded at ${formatKarachiDateTime(ev.ts)}.`;
  }
}
