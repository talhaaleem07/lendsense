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
