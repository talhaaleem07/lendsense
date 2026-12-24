"use client";

import dynamic from "next/dynamic";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
} from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  ExternalLink,
  FileText,
  Info,
  Play,
  RefreshCw,
  UploadCloud,
} from "lucide-react";
import { clsx } from "clsx";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { isUnderwriterRole } from "@/lib/constants";
import { usePublicConfig } from "@/lib/public-config";
import {
  formatAuditEventSentence,
  formatBytes,
  formatKarachiDateTime,
  formatPkr,
  formatRecommendation,
  formatScoreErrorCode,
} from "@/lib/format";
import {
  ApplicationAuditResponseSchema,
  ApplicationDetailSchema,
  DocumentMetadataSchema,
  ScoreEndpointResponseSchema,
  type ApplicationDetail,
  type AuditEvent,
  type PublicConfig,
} from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import {
  Badge,
  Breadcrumbs,
  Card,
  KeyValue,
  Skeleton,
  StatusBadge,
  Stepper,
} from "@/components/ui/DataDisplay";
import { Alert, Tabs, Tooltip, useToast, type TabDefinition } from "@/components/ui/Interactive";

const LazyReviewTabPanel = dynamic(() => import("@/components/ReviewTabPanel"), {
  loading: () => (
    <div className="space-y-4">
      <Skeleton className="h-14 w-full" />
      <Skeleton className="h-44 w-full" />
    </div>
  ),
});

const LazyAuditTabPanel = dynamic(() => import("@/components/AuditTabPanel"), {
  loading: () => (
    <div className="space-y-3">
      <Skeleton className="h-14 w-full" />
      <Skeleton className="h-14 w-full" />
    </div>
  ),
});

const TERMINAL_STATUSES = new Set(["decided", "escalated"]);

function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return formatKarachiDateTime(iso);
  const diffSec = Math.round((Date.now() - ts) / 1000);
  if (diffSec < 60) return "just now";
  const diffMin = Math.round(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDays = Math.round(diffHr / 24);
  if (diffDays < 30) return `${diffDays}d ago`;
  return formatKarachiDateTime(iso);
}

const ASSISTANT_STEPS = [
  { id: "queued", label: "Queued" },
  { id: "reading", label: "Reading document" },
  { id: "verifying", label: "Verifying" },
  { id: "scoring", label: "Scoring" },
  { id: "memo", label: "Drafting memo" },
] as const;

export function mapUploadErrorMessage(
  err: BffClientError,
  maxUploadMb: number,
  maxPdfPages: number
): string {
  if (err.code === "demo_document_rejected") {
    return `Only synthetic demo documents are accepted. Uploaded PDFs must be 1–${maxPdfPages} pages and contain the exact marker "SYNTHETIC DOCUMENT - DEMO ONLY".`;
  }
  if (err.code === "document_encrypted") {
    return "Encrypted or password-protected PDFs are not supported. Upload an unlocked PDF.";
  }
  if (err.code === "document_active_content") {
    return "Uploaded PDF contains disallowed active content (JavaScript, actions, or embedded files).";
  }
  if (err.code === "document_no_text") {
    return "Uploaded PDF has no selectable text. Scanned or image-only PDFs are not supported yet (no OCR).";
  }
  if (err.code === "document_too_many_pages") {
    return `Uploaded PDF exceeds the ${maxPdfPages}-page limit.`;
  }
  if (err.code === "document_quota_exceeded") {
    return "Application document storage quota exceeded.";
  }
  if (err.code === "document_scan_rejected") {
    return "Uploaded PDF failed security scanning.";
  }
  if (err.code === "payload_too_large" || err.status === 413) {
    return `Upload rejected (413): File exceeds the ${maxUploadMb} MB size limit.`;
  }
  if (err.code === "unsupported_media_type" || err.status === 415) {
    return "Upload rejected (415): File must be a valid PDF document.";
  }
  if (err.status === 409) {
    return `Cannot upload right now: ${err.message}`;
  }
  return err.message;
}

function getNextStepGuidance(detail: ApplicationDetail): {
  title: string;
  body: string;
  targetTab?: "document" | "review";
  actionLabel?: string;
} {
  switch (detail.status) {
    case "received":
    case "documents_requested":
      return {
        title: "Upload a salary slip PDF",
        body: "Upload a 1-page or multi-page salary slip with selectable text on the Document tab to begin underwriting.",
        targetTab: "document",
        actionLabel: "Go to Document tab",
      };
    case "document_uploaded":
      return {
        title: "Run the underwriting assistant",
        body: "Salary slip is stored. Run the underwriting assistant to verify income, compute calibrated risk, and draft the advisory memo.",
        targetTab: "document",
        actionLabel: "Open Document & Assistant",
      };
    case "scoring":
      return {
        title: "Underwriting assistant is running",
        body: "The assistant is extracting salary slip fields, computing the model score, and drafting the memo. This page refreshes automatically.",
        targetTab: "document",
        actionLabel: "View assistant progress",
      };
    case "pending_review":
      return {
        title: "Officer review required",
        body: "Inspect the calibrated risk score, SHAP drivers, policy citations, and advisory memo on the Review tab, then record your decision.",
        targetTab: "review",
        actionLabel: "Open Review tab",
      };
    case "awaiting_second_review":
      return {
        title: "Awaiting senior officer second review",
        body: "An officer recorded an initial recommendation that requires senior officer confirmation before finalization.",
        targetTab: "review",
        actionLabel: "View Review tab",
      };
    case "decided":
    case "escalated":
      return {
        title: `Application ${detail.status}`,
        body: "A final underwriting decision or escalation has been recorded in the immutable audit trail.",
        targetTab: "review",
        actionLabel: "View Decision",
      };
    default:
      return {
        title: "Review application details",
        body: "Inspect the intake parameters, uploaded document, and audit timeline.",
      };
  }
}

function buildWorkflowSteps(detail: ApplicationDetail): Array<{
  id: string;
  label: string;
  status: "done" | "current" | "upcoming";
}> {
  const hasDoc = Boolean(detail.latest_document);
  const hasScore = Boolean(detail.latest_score);
  const isScoring = detail.status === "scoring";
  const isReviewStage =
    detail.status === "pending_review" || detail.status === "awaiting_second_review";
  const isDecided = detail.status === "decided" || detail.status === "escalated";

  return [
    { id: "application", label: "Application", status: "done" },
    {
      id: "document",
      label: "Document",
      status: hasDoc && detail.status !== "received" ? "done" : "current",
    },
    {
      id: "assistant",
      label: "Assistant",
      status:
        hasScore || isReviewStage || isDecided
          ? "done"
          : isScoring || (hasDoc && detail.status === "document_uploaded")
            ? "current"
            : "upcoming",
    },
    {
      id: "review",
      label: "Review",
      status: isDecided ? "done" : isReviewStage ? "current" : "upcoming",
    },
    {
      id: "decision",
      label: "Decision",
      status: isDecided ? "done" : "upcoming",
    },
  ];
}

export function ApplicationDetailView({
  applicationId,
  officerId = "",
  officerRole,
  initialTab = "summary",
  pollIntervalMs = 2000,
  maxPollDurationMs = 180_000,
  configOverride,
}: {
  applicationId: string;
  officerId?: string;
  officerRole: string;
  initialTab?: string;
  pollIntervalMs?: number;
  maxPollDurationMs?: number;
  configOverride?: PublicConfig;
}) {
  const router = useRouter();
  const { pushToast } = useToast();
  const { triggerWaking, markReady } = useServerStatus();
  const config = usePublicConfig(configOverride);
  const maxUploadMb = Math.round((config.max_upload_bytes / (1024 * 1024)) * 10) / 10;

  const [detail, setDetail] = useState<ApplicationDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);

  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState(initialTab);
  const [draggingOver, setDraggingOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [startingScore, setStartingScore] = useState(false);
  const [scoreActionError, setScoreActionError] = useState<string | null>(null);
  const [pollTimedOut, setPollTimedOut] = useState(false);
  const [rateLimitSeconds, setRateLimitSeconds] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
  const scoringStartedAtRef = useRef<number | null>(null);
  const detailInFlightRef = useRef(false);
  const detailStatusRef = useRef<string | null>(null);

  useRateLimitCountdown(rateLimitSeconds, setRateLimitSeconds);

  const underwriterVisible = isUnderwriterRole(officerRole);

  const fetchAuditEvents = useCallback(async () => {
    if (!underwriterVisible) return;
    setAuditLoading(true);
    setAuditError(null);
    try {
      const res = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/audit`,
        {
          method: "GET",
          schema: ApplicationAuditResponseSchema,
          contextCode: "application_audit_timeline",
        }
      );
      if (mountedRef.current) {
        setAuditEvents(res.data.events);
      }
    } catch (err: unknown) {
      if (!mountedRef.current) return;
      if (err instanceof BffClientError) {
        if (err.code === "daily_quota_reached") {
          setScoreActionError(
            err.message ||
              "The daily assistant quota is used up; try again tomorrow (UTC)."
          );
        } else if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else {
          setAuditError(err.message);
        }
      } else {
        setAuditError("Unable to load audit timeline.");
      }
    } finally {
      if (mountedRef.current) {
        setAuditLoading(false);
      }
    }
  }, [applicationId, underwriterVisible]);

  const fetchDetail = useCallback(
    async (opts: { background?: boolean } = {}) => {
      if (opts.background && detailInFlightRef.current) {
        return null;
      }
      detailInFlightRef.current = true;
      if (!opts.background) {
        setLoading(true);
      }
      setLoadError(null);
      setNotFound(false);

      try {
        const res = await bffRequest(
          `/api/bff/applications/${encodeURIComponent(applicationId)}`,
          {
            method: "GET",
            schema: ApplicationDetailSchema,
            contextCode: "application_detail",
            onServerWaking: triggerWaking,
          }
        );
        if (!mountedRef.current) return null;
        markReady();
        setDetail(res.data);
        if (res.data.status !== "scoring") {
          scoringStartedAtRef.current = null;
          setPollTimedOut(false);
        }
        if (res.data.status !== "scoring" && detailStatusRef.current === "scoring") {
          void fetchAuditEvents();
        }
        detailStatusRef.current = res.data.status;
        return res.data;
      } catch (err: unknown) {
        if (!mountedRef.current) return null;
        if (err instanceof BffClientError) {
          if (err.status === 404) {
            setNotFound(true);
          } else if (err.status === 429) {
            setRateLimitSeconds(err.retryAfterSeconds ?? 30);
          } else if (isServerUnavailableError(err)) {
            triggerWaking();
            if (!opts.background) {
              setLoadError("Waiting for the backend server to wake up...");
            }
          } else if (!opts.background) {
            setLoadError(err.message);
          }
        } else if (!opts.background) {
          setLoadError("Failed to load application detail.");
        }
        return null;
      } finally {
        detailInFlightRef.current = false;
        if (mountedRef.current) {
          setLoading(false);
        }
      }
    },
    [applicationId, fetchAuditEvents, markReady, triggerWaking]
  );

  useEffect(() => {
    mountedRef.current = true;
    let active = true;
    void Promise.resolve().then(() => {
      if (active && mountedRef.current) {
        void fetchDetail();
        if (underwriterVisible) {
          void fetchAuditEvents();
        }
      }
    });
    return () => {
      active = false;
      mountedRef.current = false;
    };
  }, [fetchDetail, fetchAuditEvents, underwriterVisible]);

  const isScoring = detail?.status === "scoring";

  // Poll every 2 seconds while scoring; pause on hidden tab; stop cleanly after 3 minutes or unmount
  useEffect(() => {
    if (!isScoring) return;

    if (scoringStartedAtRef.current === null) {
      scoringStartedAtRef.current = Date.now();
    }

    const tick = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") {
        return;
      }
      const elapsed = Date.now() - (scoringStartedAtRef.current ?? Date.now());
      if (elapsed >= maxPollDurationMs) {
        setPollTimedOut(true);
        return;
      }
      void fetchDetail({ background: true });
    };

    const intervalId = window.setInterval(tick, pollIntervalMs);

    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        tick();
      }
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      window.clearInterval(intervalId);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [fetchDetail, isScoring, maxPollDurationMs, pollIntervalMs]);

  const validateAndUploadFile = async (file: File) => {
    if (!detail || uploading || rateLimitSeconds > 0) return;
    setUploadError(null);

    if (TERMINAL_STATUSES.has(detail.status) || detail.status === "scoring") {
      setUploadError(
        `Uploads are disabled while the application is in status "${detail.status}".`
      );
      return;
    }

    const lowerName = file.name.toLowerCase();
    const isPdfMime =
      !file.type ||
      file.type === "application/pdf" ||
      file.type === "application/x-pdf" ||
      file.type === "application/octet-stream";
    if (!lowerName.endsWith(".pdf") || !isPdfMime) {
      setUploadError("Only PDF salary slip files (.pdf) are accepted.");
      return;
    }
    if (file.size === 0) {
      setUploadError("Selected file is empty.");
      return;
    }
    if (file.size > config.max_upload_bytes) {
      setUploadError(`File exceeds the ${maxUploadMb} MB maximum upload size limit.`);
      return;
    }

    setUploading(true);
    setUploadProgress(25);
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      setUploadProgress(60);
      const res = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/documents`,
        {
          method: "POST",
          formData: fd,
          schema: DocumentMetadataSchema,
          contextCode: "upload_document",
          onServerWaking: triggerWaking,
        }
      );
      setUploadProgress(100);
      pushToast(`Uploaded ${res.data.original_filename} (v${res.data.version})`, "success");
      await Promise.all([fetchDetail({ background: true }), fetchAuditEvents()]);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.code === "daily_quota_reached") {
          setScoreActionError(
            err.message ||
              "The daily assistant quota is used up; try again tomorrow (UTC)."
          );
        } else if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setUploadError("Backend server is waking up. Retry upload shortly.");
        } else {
          setUploadError(mapUploadErrorMessage(err, maxUploadMb, config.max_pdf_pages));
        }
      } else {
        setUploadError("Document upload failed. Please try again.");
      }
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) {
      void validateAndUploadFile(file);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDraggingOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void validateAndUploadFile(file);
    }
  };

  const handleDropKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputRef.current?.click();
    }
  };

  const handleRunAssistant = async () => {
    if (!detail || startingScore || rateLimitSeconds > 0) return;
    setStartingScore(true);
    setScoreActionError(null);
    setPollTimedOut(false);

    const forceFlag = detail.status === "pending_review" ? "&force=true" : "";
    try {
      const res = await bffRequest(
        `/api/bff/applications/${encodeURIComponent(applicationId)}/score?wait=false${forceFlag}`,
        {
          method: "POST",
          schema: ScoreEndpointResponseSchema,
          contextCode: "score_async",
          onServerWaking: triggerWaking,
        }
      );

      if (res.status === 202) {
        scoringStartedAtRef.current = Date.now();
        setDetail((prev) => (prev ? { ...prev, status: "scoring", last_score_error: null } : prev));
        pushToast("Assistant scoring queued.", "info");
      } else {
        pushToast("Loaded cached scoring result.", "success");
        await Promise.all([fetchDetail({ background: true }), fetchAuditEvents()]);
      }
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.code === "daily_quota_reached") {
          setScoreActionError(
            err.message ||
              "The daily assistant quota is used up; try again tomorrow (UTC)."
          );
        } else if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setScoreActionError("Server is waking up. Please wait a moment and retry.");
        } else {
          setScoreActionError(err.message);
        }
      } else {
        setScoreActionError("Could not start underwriting assistant.");
      }
    } finally {
      setStartingScore(false);
    }
  };

  if (loading) {
    return (
      <div className="space-y-4" aria-label="Loading application detail">
        <Skeleton className="h-10 w-64" />
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-44 w-full" />
      </div>
    );
  }

  if (notFound) {
    return (
      <Card title="Application not found">
        <p className="text-sm text-muted">
          No application matches ID <span className="font-mono text-primary">{applicationId}</span>.
        </p>
        <div className="mt-4">
          <Link
            href="/applications"
            className="inline-flex min-h-10 items-center rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover"
          >
            Back to applications
          </Link>
        </div>
      </Card>
    );
  }

  if (loadError || !detail) {
    return (
      <Card>
        <div role="alert" className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm text-[var(--danger-fg)]">
            <AlertCircle className="h-5 w-5 shrink-0" aria-hidden="true" />
            <span>{loadError ?? "Could not load application."}</span>
          </div>
          <Button onClick={() => void fetchDetail()}>Retry</Button>
        </div>
      </Card>
    );
  }

  const isTerminal = TERMINAL_STATUSES.has(detail.status);
  const canRunAssistant =
    Boolean(detail.latest_document) &&
    (detail.status === "document_uploaded" || detail.status === "pending_review") &&
    !isTerminal &&
    !isScoring;

  const incomeDiff =
    detail.latest_score?.verified_net_salary != null
      ? detail.declared_monthly_income - detail.latest_score.verified_net_salary
      : null;

  const documentVersionHistory = auditEvents
    .filter((ev) => ev.action === "document_uploaded")
    .slice()
    .reverse();

  const nextGuidance = getNextStepGuidance(detail);
  const workflowSteps = buildWorkflowSteps(detail);

  // Assistant step progress: driven strictly by real state (startingScore, isScoring, latest_score, auditEvents)
  const hasScoreComplete = Boolean(detail.latest_score) && !isScoring;
  const activeAssistantStepIndex = hasScoreComplete
    ? ASSISTANT_STEPS.length
    : isScoring
      ? 1
      : startingScore
        ? 0
        : -1;

  const handleDecisionRecorded = async () => {
    await Promise.all([fetchDetail({ background: true }), fetchAuditEvents()]);
    router.refresh();
  };

  const summaryTabContent = (
    <div className="space-y-5">
      <Card title="What happens next">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <p className="text-sm font-semibold text-primary">{nextGuidance.title}</p>
            <p className="text-xs text-muted">{nextGuidance.body}</p>
          </div>
          {nextGuidance.targetTab && underwriterVisible && (
            <Button
              variant="secondary"
              onClick={() => setActiveTab(nextGuidance.targetTab!)}
            >
              <span>{nextGuidance.actionLabel}</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Button>
          )}
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card title="Applicant & Intake">
          <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <KeyValue label="Full name" value={detail.full_name} />
            <KeyValue label="Client reference" value={detail.client_reference ?? "—"} mono />
            <KeyValue label="Created by" value={detail.created_by} mono />
            <KeyValue
              label="Created at"
              value={
                <Tooltip content={formatKarachiDateTime(detail.created_at)}>
                  <span className="cursor-help underline decoration-dotted underline-offset-2">
                    {formatRelativeTime(detail.created_at)}
                  </span>
                </Tooltip>
              }
            />
          </dl>
        </Card>

        <Card title="Loan Request">
          <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <KeyValue
              label="Requested amount"
              value={formatPkr(detail.requested_loan_amount)}
              mono
            />
            <KeyValue label="Loan term" value={`${detail.loan_term_months} months`} mono />
            <KeyValue label="Application ID" value={detail.application_id} mono />
            <KeyValue label="Current status" value={<StatusBadge status={detail.status} />} />
          </dl>
        </Card>

        <Card title="Employment">
          <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <KeyValue label="Employer" value={detail.employer_name} />
            <KeyValue label="Designation" value={detail.designation ?? "—"} />
            <KeyValue label="Employment tenure" value={`${detail.employment_years} years`} mono />
          </dl>
        </Card>

        <Card title="Declared vs Verified Income">
          <div className="space-y-3">
            <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <KeyValue
                label="Declared monthly income"
                value={formatPkr(detail.declared_monthly_income)}
                mono
              />
              <KeyValue
                label="Verified net salary"
                value={
                  detail.latest_score
                    ? detail.latest_score.verified_net_salary !== null
                      ? formatPkr(detail.latest_score.verified_net_salary)
                      : "Unavailable"
                    : "Pending assistant scoring"
                }
                mono
              />
            </dl>
            {incomeDiff !== null && incomeDiff !== 0 && (
              <Alert tone="warning" title="Income variance detected">
                {incomeDiff > 0
                  ? `+${formatPkr(incomeDiff)} declared above verified net salary.`
                  : `${formatPkr(Math.abs(incomeDiff))} verified above declared income.`}
              </Alert>
            )}
          </div>
        </Card>
      </div>

      <Card title="Status Timeline">
        <ol className="space-y-2.5 text-sm">
          {auditEvents.length > 0 ? (
            auditEvents.map((ev) => (
              <li key={ev.seq} className="flex items-start gap-2.5">
                <CheckCircle2
                  className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success-fg)]"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-medium text-primary">{formatAuditEventSentence(ev)}</p>
                  <p className="text-xs tabular-nums text-muted">
                    {formatKarachiDateTime(ev.ts)} • {ev.actor}
                  </p>
                </div>
              </li>
            ))
          ) : (
            <>
              <li className="flex items-start gap-2.5">
                <CheckCircle2
                  className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success-fg)]"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-medium text-primary">Application received</p>
                  <p className="text-xs tabular-nums text-muted">
                    {formatKarachiDateTime(detail.created_at)}
                  </p>
                </div>
              </li>
              <li className="flex items-start gap-2.5">
                {detail.latest_document ? (
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success-fg)]"
                    aria-hidden="true"
                  />
                ) : (
                  <Clock className="mt-0.5 h-4 w-4 shrink-0 text-muted" aria-hidden="true" />
                )}
                <div>
                  <p className="font-medium text-primary">
                    {detail.latest_document
                      ? `Document v${detail.latest_document.version} uploaded (${detail.latest_document.original_filename})`
                      : "Awaiting salary slip upload"}
                  </p>
                  {detail.latest_document && (
                    <p className="text-xs tabular-nums text-muted">
                      {formatKarachiDateTime(detail.latest_document.uploaded_at)}
                    </p>
                  )}
                </div>
              </li>
              <li className="flex items-start gap-2.5">
                {detail.latest_score ? (
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success-fg)]"
                    aria-hidden="true"
                  />
                ) : detail.last_score_error ? (
                  <AlertCircle
                    className="mt-0.5 h-4 w-4 shrink-0 text-[var(--danger-fg)]"
                    aria-hidden="true"
                  />
                ) : (
                  <Clock className="mt-0.5 h-4 w-4 shrink-0 text-muted" aria-hidden="true" />
                )}
                <div>
                  <p className="font-medium text-primary">
                    {detail.latest_score
                      ? detail.latest_score.score_status === "insufficient_inputs"
                        ? `Insufficient inputs • ${formatRecommendation(detail.latest_score.recommendation)}`
                        : `Scored (${detail.latest_score.calibrated_risk_display} • ${formatRecommendation(detail.latest_score.recommendation)})`
                      : detail.status === "scoring"
                        ? "Assistant scoring running..."
                        : detail.last_score_error
                          ? formatScoreErrorCode(detail.last_score_error)
                          : "Awaiting assistant scoring"}
                  </p>
                  {detail.latest_score && (
                    <p className="text-xs tabular-nums text-muted">
                      {formatKarachiDateTime(detail.latest_score.scored_at)}
                    </p>
                  )}
                </div>
              </li>
            </>
          )}
        </ol>
      </Card>
    </div>
  );

  const documentTabContent = (
    <div className="space-y-5">
      {detail.latest_score && (
        <Alert tone="warning" title="Re-uploading invalidates the current result">
          Uploading a new salary slip version will invalidate the previous score and memo, requiring
          you to re-run the underwriting assistant.
        </Alert>
      )}

      {detail.last_score_error && (
        <Alert tone="danger" title="Previous scoring attempt did not complete">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>{formatScoreErrorCode(detail.last_score_error)}</span>
            {canRunAssistant && (
              <Button variant="secondary" size="sm" onClick={handleRunAssistant}>
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Retry assistant
              </Button>
            )}
          </div>
        </Alert>
      )}

      <Card
        title={config.demo_mode ? "Salary Slip Upload (Demo Mode)" : "Salary Slip Upload"}
        description={
          config.demo_mode
            ? `Upload a 1–${config.max_pdf_pages} page synthetic PDF salary slip (max ${maxUploadMb} MB).`
            : `Upload a 1–${config.max_pdf_pages} page PDF salary slip (max ${maxUploadMb} MB) with selectable text.`
        }
      >
        <div className="space-y-4">
          <div className="rounded-lg border border-border bg-subtle p-3.5 text-xs text-muted">
            <p className="flex items-center gap-1.5 font-semibold text-primary">
              <Info className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
              <span>Document requirements</span>
            </p>
            <ul className="mt-1.5 grid grid-cols-1 gap-1 sm:grid-cols-2">
              <li>• Format: PDF (.pdf) only, unencrypted, no active scripts</li>
              <li>• Max size: {maxUploadMb} MB</li>
              <li>• Page limit: 1–{config.max_pdf_pages} pages</li>
              <li>• Text: Selectable text required (scanned images not supported)</li>
              {config.demo_mode && (
                <li className="sm:col-span-2">
                  • Demo marker: Must include &ldquo;SYNTHETIC DOCUMENT - DEMO ONLY&rdquo;
                </li>
              )}
            </ul>
          </div>

          {uploadError && (
            <Alert tone="danger" title="Upload failed">
              {uploadError}
            </Alert>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            onChange={handleFileChange}
            disabled={uploading || isTerminal || isScoring}
            className="sr-only"
            aria-label="Choose PDF salary slip file"
          />

          <div
            role="button"
            tabIndex={uploading || isTerminal || isScoring ? -1 : 0}
            aria-disabled={uploading || isTerminal || isScoring}
            aria-label="Upload salary slip PDF. Press Enter or Space or drop a file here."
            onClick={() => {
              if (!uploading && !isTerminal && !isScoring) {
                fileInputRef.current?.click();
              }
            }}
            onKeyDown={handleDropKeyDown}
            onDragOver={(e) => {
              e.preventDefault();
              if (!uploading && !isTerminal && !isScoring) setDraggingOver(true);
            }}
            onDragLeave={() => setDraggingOver(false)}
            onDrop={handleDrop}
            className={clsx(
              "flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors",
              uploading || isTerminal || isScoring
                ? "cursor-not-allowed border-border bg-subtle text-muted"
                : draggingOver
                  ? "cursor-pointer border-accent bg-[var(--info-bg)] text-primary"
                  : "cursor-pointer border-border-strong bg-subtle/60 text-primary hover:border-accent hover:bg-[var(--info-bg)]/50"
            )}
          >
            <UploadCloud className="h-8 w-8 text-accent" aria-hidden="true" />
            <p className="mt-2 text-sm font-medium text-primary">
              {uploading
                ? "Validating and uploading PDF..."
                : isTerminal
                  ? `Uploads disabled in "${detail.status}" state`
                  : isScoring
                    ? "Upload paused while scoring completes"
                    : "Drag and drop PDF here, or click / press Enter to select a file"}
            </p>
            <p className="mt-1 text-xs text-muted">
              {config.demo_mode
                ? `PDF only • Max ${maxUploadMb} MB • Must include “SYNTHETIC DOCUMENT - DEMO ONLY”`
                : `PDF only • Max ${maxUploadMb} MB • 1–${config.max_pdf_pages} pages`}
            </p>
          </div>

          {uploading && (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-xs text-muted">
                <span>Uploading and validating PDF...</span>
                <span className="tabular-nums">{uploadProgress}%</span>
              </div>
              <div
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={uploadProgress}
                aria-label="Document upload progress"
                className="h-2 w-full overflow-hidden rounded-full bg-subtle"
              >
                <div
                  className="h-full rounded-full bg-accent transition-all duration-200"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {detail.latest_document && (
            <div className="rounded-lg border border-border bg-subtle p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <FileText className="h-4 w-4 text-accent" aria-hidden="true" />
                  <span className="text-sm font-semibold text-primary">
                    {detail.latest_document.original_filename}
                  </span>
                  <Badge tone="info">Version {detail.latest_document.version}</Badge>
                  {config.demo_mode && detail.latest_document.demo_marker_verified && (
                    <Badge tone="success">Demo marker verified</Badge>
                  )}
                </div>
                {underwriterVisible && (
                  <a
                    href={`/api/bff/applications/${encodeURIComponent(applicationId)}/documents/${detail.latest_document.version}/file`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex min-h-9 items-center gap-1.5 rounded-md border border-border-strong bg-surface px-3 py-1.5 text-xs font-medium text-primary hover:bg-subtle"
                  >
                    <span>Open document</span>
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                )}
              </div>
              <dl className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div>
                  <dt className="text-muted">Size</dt>
                  <dd className="font-medium tabular-nums text-primary">
                    {formatBytes(detail.latest_document.size_bytes)}
                  </dd>
                </div>
                <div>
                  <dt className="text-muted">Pages</dt>
                  <dd className="font-medium tabular-nums text-primary">
                    {detail.latest_document.page_count}
                  </dd>
                </div>
                <div>
                  <dt className="text-muted">SHA-256</dt>
                  <dd className="font-mono text-primary">
                    {detail.latest_document.sha256.slice(0, 12)}...
                  </dd>
                </div>
                <div>
                  <dt className="text-muted">Uploaded</dt>
                  <dd className="tabular-nums text-primary">
                    {formatKarachiDateTime(detail.latest_document.uploaded_at)}
                  </dd>
                </div>
              </dl>
            </div>
          )}

          {documentVersionHistory.length > 0 && (
            <div className="rounded-lg border border-border bg-surface p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted">
                Document Version History
              </h3>
              <ul className="mt-2.5 divide-y divide-border text-xs">
                {documentVersionHistory.map((ev) => {
                  const p = ev.payload ?? {};
                  const ver = typeof p.version === "number" ? p.version : null;
                  const sz = typeof p.size_bytes === "number" ? formatBytes(p.size_bytes) : "—";
                  const pg = typeof p.page_count === "number" ? `${p.page_count} pg` : "—";
                  const sha = typeof p.sha256 === "string" ? `${p.sha256.slice(0, 12)}...` : "—";
                  const isLatest = ver !== null && detail.latest_document?.version === ver;
                  return (
                    <li
                      key={ev.seq}
                      className="flex flex-wrap items-center justify-between gap-2 py-2"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-primary">Version {ver ?? "?"}</span>
                        {isLatest && <Badge tone="info">Current</Badge>}
                        <span className="tabular-nums text-muted">
                          {sz} • {pg}
                        </span>
                        <span className="font-mono text-muted">{sha}</span>
                      </div>
                      <div className="flex items-center gap-3">
                        <span className="tabular-nums text-muted">
                          {formatKarachiDateTime(ev.ts)} • {ev.actor}
                        </span>
                        {underwriterVisible && ver !== null && (
                          <a
                            href={`/api/bff/applications/${encodeURIComponent(applicationId)}/documents/${ver}/file`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 font-medium text-accent hover:underline"
                          >
                            <span>Open</span>
                            <ExternalLink className="h-3 w-3" aria-hidden="true" />
                          </a>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
        </div>
      </Card>

      {/* Asynchronous Assistant Scoring Card */}
      <Card
        title="Underwriting Assistant & Progress"
        description="Runs deterministic verification, frozen risk scoring + SHAP associations, policy retrieval, and advisory memo."
        actions={
          detail.latest_document ? (
            <Button
              onClick={handleRunAssistant}
              disabled={!canRunAssistant || rateLimitSeconds > 0}
              loading={startingScore || isScoring}
              loadingLabel={isScoring ? "Scoring..." : "Queuing..."}
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>
                {detail.status === "pending_review" ? "Re-run assistant" : "Run assistant"}
              </span>
            </Button>
          ) : undefined
        }
      >
        <div className="space-y-4">
          {scoreActionError && (
            <Alert tone="danger" title="Assistant could not start">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span>{scoreActionError}</span>
                {canRunAssistant && (
                  <Button variant="secondary" size="sm" onClick={handleRunAssistant}>
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    Retry
                  </Button>
                )}
              </div>
            </Alert>
          )}

          {pollTimedOut && isScoring && (
            <Alert tone="warning" title="Scoring is taking longer than expected">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span>
                  Scoring has been running for over 3 minutes (cold-start or background worker
                  delay). Check status manually.
                </span>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => void fetchDetail({ background: true })}
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  Check status
                </Button>
              </div>
            </Alert>
          )}

          {/* 5-step visual progress indicator driven by actual application state */}
          <ol
            aria-label="Assistant progress"
            aria-live="polite"
            className="grid grid-cols-1 gap-2 sm:grid-cols-5"
          >
            {ASSISTANT_STEPS.map((item, idx) => {
              const isDone =
                activeAssistantStepIndex >= ASSISTANT_STEPS.length ||
                (activeAssistantStepIndex > idx && isScoring);
              const isCurrent =
                (isScoring && idx >= 1 && idx <= 4) ||
                (startingScore && idx === 0);
              return (
                <li
                  key={item.id}
                  className={clsx(
                    "flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium",
                    isDone
                      ? "border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-fg)]"
                      : isCurrent
                        ? "border-accent bg-[var(--info-bg)] text-[var(--info-fg)]"
                        : "border-border bg-subtle text-muted"
                  )}
                >
                  <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-surface text-[11px] font-semibold">
                    {isDone ? "✓" : idx + 1}
                  </span>
                  <span>{item.label}</span>
                </li>
              );
            })}
          </ol>

          {detail.status === "pending_review" && detail.latest_score && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--success-border)] bg-[var(--success-bg)] p-4">
              <div>
                <p className="text-sm font-semibold text-[var(--success-fg)]">Ready for review</p>
                <p className="mt-0.5 text-xs text-[var(--success-fg)]">
                  {detail.latest_score.score_status === "insufficient_inputs"
                    ? `Insufficient model inputs (${detail.latest_score.supplied_inputs_count ?? 0} of ${detail.latest_score.total_model_features}) • ${formatRecommendation(detail.latest_score.recommendation)}`
                    : `Calibrated risk ${detail.latest_score.calibrated_risk_display} • ${formatRecommendation(detail.latest_score.recommendation)}`}
                </p>
              </div>
              {underwriterVisible && (
                <Button variant="primary" onClick={() => setActiveTab("review")}>
                  <span>Go to Review tab</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </Button>
              )}
            </div>
          )}
        </div>
      </Card>
    </div>
  );

  const tabs: TabDefinition[] = [
    {
      id: "summary",
      label: "Summary",
      content: summaryTabContent,
    },
    ...(underwriterVisible
      ? [
          {
            id: "document",
            label: "Document & Scoring",
            badge: detail.latest_document ? `v${detail.latest_document.version}` : undefined,
            content: documentTabContent,
          },
          {
            id: "review",
            label: "Review",
            content: (
              <LazyReviewTabPanel
                applicationId={applicationId}
                appStatus={detail.status}
                applicantName={detail.full_name}
                requestedLoanAmount={detail.requested_loan_amount}
                latestDecision={detail.latest_decision}
                officerId={officerId}
                officerRole={officerRole}
                rateLimitSeconds={rateLimitSeconds}
                onRateLimit={setRateLimitSeconds}
                onServerWaking={triggerWaking}
                onGoToDocumentTab={() => setActiveTab("document")}
                onDecisionRecorded={handleDecisionRecorded}
              />
            ),
          },
          {
            id: "audit",
            label: "Audit",
            badge: auditEvents.length > 0 ? String(auditEvents.length) : undefined,
            content: (
              <LazyAuditTabPanel
                applicationId={applicationId}
                externalEvents={auditEvents}
                externalLoading={auditLoading}
                externalError={auditError}
                onReload={fetchAuditEvents}
                onRateLimit={setRateLimitSeconds}
                onServerWaking={triggerWaking}
              />
            ),
          },
        ]
      : []),
  ];

  const validTabIds = new Set(tabs.map((t) => t.id));
  const resolvedTab = validTabIds.has(activeTab) ? activeTab : "summary";

  return (
    <div className="space-y-5">
      <Breadcrumbs
        items={[
          { label: "Applications", href: "/applications" },
          { label: detail.application_id },
        ]}
      />

      {/* Sticky Header + Progress Stepper */}
      <div className="sticky top-0 z-10 rounded-xl border border-border bg-surface/95 px-4 py-3.5 shadow-xs backdrop-blur">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-xl font-semibold tracking-tight text-primary">
                {detail.full_name}
              </h1>
              <span className="rounded bg-subtle px-2 py-0.5 font-mono text-xs text-muted">
                {detail.application_id}
              </span>
              <StatusBadge status={detail.status} />
            </div>
            <p className="mt-1 text-sm text-muted">
              {detail.employer_name} •{" "}
              <span className="font-medium tabular-nums text-primary">
                {formatPkr(detail.requested_loan_amount)}
              </span>{" "}
              ({detail.loan_term_months} mo)
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 no-print">
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                void fetchDetail({ background: true });
                if (underwriterVisible) void fetchAuditEvents();
              }}
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </Button>
            <Link
              href="/applications"
              className="inline-flex min-h-9 items-center rounded-md border border-border-strong bg-surface px-3 py-1.5 text-xs font-medium text-primary hover:bg-subtle"
            >
              All applications
            </Link>
          </div>
        </div>
        <div className="mt-3 border-t border-border pt-2.5">
          <Stepper steps={workflowSteps} />
        </div>
      </div>

      {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

      <Tabs tabs={tabs} activeId={resolvedTab} onChange={setActiveTab} />
    </div>
  );
}
