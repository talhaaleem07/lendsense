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
  FileText,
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
  Card,
  Skeleton,
  StatusBadge,
} from "@/components/ui/DataDisplay";
import { Tabs, useToast, type TabDefinition } from "@/components/ui/Interactive";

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
              "The demo's daily assistant quota is used up; try again tomorrow (UTC)."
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
              setLoadError("Waiting for the demo server to wake up...");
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
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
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
      pushToast(`Uploaded ${res.data.original_filename} (v${res.data.version})`, "success");
      await Promise.all([fetchDetail({ background: true }), fetchAuditEvents()]);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.code === "daily_quota_reached") {
          setScoreActionError(
            err.message ||
              "The demo's daily assistant quota is used up; try again tomorrow (UTC)."
          );
        } else if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
        } else if (err.status === 413) {
          setUploadError(`Upload rejected (413): File exceeds the ${maxUploadMb} MB size limit.`);
        } else if (err.status === 415) {
          setUploadError("Upload rejected (415): File must be a valid PDF document.");
        } else if (err.code === "demo_document_rejected") {
          setUploadError(
            `Only synthetic demo documents are accepted. Uploaded PDFs must be 1–${config.max_pdf_pages} pages and contain the exact marker "SYNTHETIC DOCUMENT - DEMO ONLY".`
          );
        } else if (err.code === "document_encrypted") {
          setUploadError("Encrypted or password-protected PDFs are not supported. Upload an unlocked PDF.");
        } else if (err.code === "document_active_content") {
          setUploadError("Uploaded PDF contains disallowed active content (JavaScript, actions, or embedded files).");
        } else if (err.code === "document_no_text") {
          setUploadError("Uploaded PDF has no selectable text. Scanned or image-only PDFs are not supported yet (no OCR).");
        } else if (err.code === "document_too_many_pages") {
          setUploadError(`Uploaded PDF exceeds the ${config.max_pdf_pages}-page limit.`);
        } else if (err.code === "document_quota_exceeded") {
          setUploadError("Application document storage quota exceeded.");
        } else if (err.code === "document_scan_rejected") {
          setUploadError("Uploaded PDF failed security scanning.");
        } else if (err.status === 409) {
          setUploadError(`Cannot upload right now: ${err.message}`);
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setUploadError("Backend server is waking up. Retry upload shortly.");
        } else {
          setUploadError(err.message);
        }
      } else {
        setUploadError("Document upload failed. Please try again.");
      }
    } finally {
      setUploading(false);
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
              "The demo's daily assistant quota is used up; try again tomorrow (UTC)."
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
        <Skeleton className="h-40 w-full" />
      </div>
    );
  }

  if (notFound) {
    return (
      <Card title="Application not found">
        <p className="text-sm text-slate-600">
          No application matches ID <span className="font-mono">{applicationId}</span>.
        </p>
        <div className="mt-4">
          <Link
            href="/applications"
            className="inline-flex min-h-10 items-center rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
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
          <div className="flex items-center gap-2 text-sm text-rose-900">
            <AlertCircle className="h-5 w-5 text-rose-700" aria-hidden="true" />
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

  const progressStage =
    detail.status === "pending_review" ||
    detail.status === "awaiting_second_review" ||
    detail.status === "decided" ||
    detail.status === "documents_requested" ||
    detail.status === "escalated"
      ? 3
      : detail.status === "scoring"
      ? 2
      : 1;

  const incomeDiff =
    detail.latest_score?.verified_net_salary != null
      ? detail.declared_monthly_income - detail.latest_score.verified_net_salary
      : null;

  const documentVersionHistory = auditEvents
    .filter((ev) => ev.action === "document_uploaded")
    .slice()
    .reverse();

  const handleDecisionRecorded = async () => {
    await Promise.all([fetchDetail({ background: true }), fetchAuditEvents()]);
    router.refresh();
  };

  const summaryTabContent = (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card title="Intake Parameters">
          <dl className="grid grid-cols-1 gap-3 text-sm sm:grid-cols-2">
            <div>
              <dt className="text-xs text-slate-500">Full name</dt>
              <dd className="font-medium text-slate-900">{detail.full_name}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Employer</dt>
              <dd className="font-medium text-slate-900">{detail.employer_name}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Designation</dt>
              <dd className="text-slate-900">{detail.designation ?? "—"}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Employment tenure</dt>
              <dd className="tabular-nums text-slate-900">{detail.employment_years} years</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Declared monthly income</dt>
              <dd className="font-medium tabular-nums text-slate-900">
                {formatPkr(detail.declared_monthly_income)}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Requested loan</dt>
              <dd className="font-medium tabular-nums text-slate-900">
                {formatPkr(detail.requested_loan_amount)} ({detail.loan_term_months} mo)
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Client reference</dt>
              <dd className="font-mono text-xs text-slate-800">{detail.client_reference ?? "—"}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Created by</dt>
              <dd className="font-mono text-xs text-slate-800">{detail.created_by}</dd>
            </div>
          </dl>
        </Card>

        <Card title="Declared vs Verified Income & Status Timeline">
          <div className="space-y-4">
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <div className="grid grid-cols-2 gap-3 text-sm">
                <div>
                  <p className="text-xs text-slate-500">Declared Monthly</p>
                  <p className="font-semibold tabular-nums text-slate-900">
                    {formatPkr(detail.declared_monthly_income)}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-500">Verified Net Salary</p>
                  <p className="font-semibold tabular-nums text-slate-900">
                    {detail.latest_score
                      ? detail.latest_score.verified_net_salary !== null
                        ? formatPkr(detail.latest_score.verified_net_salary)
                        : "Unavailable"
                      : "Pending scoring"}
                  </p>
                </div>
              </div>
              {incomeDiff !== null && incomeDiff !== 0 && (
                <p className="mt-2 text-xs text-amber-900 tabular-nums">
                  Difference vs slip: {incomeDiff > 0 ? `+${formatPkr(incomeDiff)} declared above slip` : `${formatPkr(Math.abs(incomeDiff))} above declared`}
                </p>
              )}
            </div>

            <ol className="space-y-2.5 text-sm">
              {auditEvents.length > 0 ? (
                auditEvents.map((ev) => (
                  <li key={ev.seq} className="flex items-start gap-2.5">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                    <div>
                      <p className="font-medium text-slate-900">{formatAuditEventSentence(ev)}</p>
                      <p className="text-xs tabular-nums text-slate-600">
                        {formatKarachiDateTime(ev.ts)} • {ev.actor}
                      </p>
                    </div>
                  </li>
                ))
              ) : (
                <>
                  <li className="flex items-start gap-2.5">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                    <div>
                      <p className="font-medium text-slate-900">Application received</p>
                      <p className="text-xs tabular-nums text-slate-600">
                        {formatKarachiDateTime(detail.created_at)}
                      </p>
                    </div>
                  </li>

                  <li className="flex items-start gap-2.5">
                    {detail.latest_document ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                    ) : (
                      <Clock className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                    )}
                    <div>
                      <p className="font-medium text-slate-900">
                        {detail.latest_document
                          ? `Document v${detail.latest_document.version} uploaded (${detail.latest_document.original_filename})`
                          : "Awaiting salary slip upload"}
                      </p>
                      {detail.latest_document && (
                        <p className="text-xs tabular-nums text-slate-600">
                          {formatKarachiDateTime(detail.latest_document.uploaded_at)}
                        </p>
                      )}
                    </div>
                  </li>

                  <li className="flex items-start gap-2.5">
                    {detail.latest_score ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                    ) : detail.last_score_error ? (
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                    ) : (
                      <Clock className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                    )}
                    <div>
                      <p className="font-medium text-slate-900">
                        {detail.latest_score
                          ? `Scored (${detail.latest_score.calibrated_risk_display} • ${formatRecommendation(detail.latest_score.recommendation)})`
                          : detail.status === "scoring"
                          ? "Assistant scoring running..."
                          : detail.last_score_error
                          ? formatScoreErrorCode(detail.last_score_error)
                          : "Awaiting assistant scoring"}
                      </p>
                      {detail.latest_score && (
                        <p className="text-xs tabular-nums text-slate-600">
                          {formatKarachiDateTime(detail.latest_score.scored_at)}
                        </p>
                      )}
                    </div>
                  </li>
                </>
              )}
            </ol>
          </div>
        </Card>
      </div>
    </div>
  );

  const documentTabContent = (
    <div className="space-y-5">
      {detail.latest_score && (
        <div
          role="note"
          className="rounded-md border border-amber-300 bg-amber-50 px-4 py-2.5 text-sm text-amber-950"
        >
          Uploading a new salary slip version will invalidate the current score and require
          re-running the underwriting assistant.
        </div>
      )}

      {detail.last_score_error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-md border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-950"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
          <div>
            <p className="font-semibold">Previous scoring attempt did not complete</p>
            <p className="mt-0.5">{formatScoreErrorCode(detail.last_score_error)}</p>
          </div>
        </div>
      )}

      <Card
        title={config.demo_mode ? "Salary Slip Upload (Demo Mode)" : "Salary Slip Upload"}
        description={
          config.demo_mode
            ? `Upload a 1–${config.max_pdf_pages} page synthetic PDF salary slip (max ${maxUploadMb} MB) bearing the demo marker.`
            : `Upload a 1–${config.max_pdf_pages} page PDF salary slip (max ${maxUploadMb} MB) with selectable text.`
        }
      >
        <div className="space-y-4">
          {uploadError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{uploadError}</span>
            </div>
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
              "flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors",
              uploading || isTerminal || isScoring
                ? "border-slate-200 bg-slate-100 text-slate-400 cursor-not-allowed"
                : draggingOver
                ? "border-blue-600 bg-blue-50 text-blue-900 cursor-pointer"
                : "border-slate-300 bg-slate-50 text-slate-700 hover:border-blue-500 hover:bg-blue-50/40 cursor-pointer"
            )}
          >
            <UploadCloud className="h-8 w-8 text-blue-700" aria-hidden="true" />
            <p className="mt-2 text-sm font-medium text-slate-900">
              {uploading
                ? "Validating and uploading PDF..."
                : isTerminal
                ? `Uploads disabled in "${detail.status}" state`
                : isScoring
                ? "Upload paused while scoring completes"
                : "Drag and drop PDF here, or click / press Enter to select a file"}
            </p>
            <p className="mt-1 text-xs text-slate-600">
              {config.demo_mode
                ? `PDF only • Max ${maxUploadMb} MB • Must include “SYNTHETIC DOCUMENT - DEMO ONLY”`
                : `PDF only • Max ${maxUploadMb} MB • 1–${config.max_pdf_pages} pages • Selectable text required (no scans)`}
            </p>
          </div>

          {detail.latest_document && (
            <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-blue-700" aria-hidden="true" />
                  <span className="text-sm font-semibold text-slate-900">
                    {detail.latest_document.original_filename}
                  </span>
                  <Badge tone="info">Version {detail.latest_document.version}</Badge>
                </div>
                {config.demo_mode && detail.latest_document.demo_marker_verified && (
                  <Badge tone="success">Demo marker verified</Badge>
                )}
              </div>
              <dl className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div>
                  <dt className="text-slate-500">Size</dt>
                  <dd className="font-medium tabular-nums text-slate-900">
                    {formatBytes(detail.latest_document.size_bytes)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Pages</dt>
                  <dd className="font-medium tabular-nums text-slate-900">
                    {detail.latest_document.page_count}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">SHA-256</dt>
                  <dd className="font-mono text-slate-800">
                    {detail.latest_document.sha256.slice(0, 12)}...
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Uploaded</dt>
                  <dd className="tabular-nums text-slate-800">
                    {formatKarachiDateTime(detail.latest_document.uploaded_at)}
                  </dd>
                </div>
              </dl>
            </div>
          )}

          {documentVersionHistory.length > 0 && (
            <div className="rounded-md border border-slate-200 bg-white p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                Document Version History
              </h3>
              <ul className="mt-2.5 divide-y divide-slate-200 text-xs">
                {documentVersionHistory.map((ev) => {
                  const p = ev.payload ?? {};
                  const ver = typeof p.version === "number" ? p.version : null;
                  const sz = typeof p.size_bytes === "number" ? formatBytes(p.size_bytes) : "—";
                  const pg = typeof p.page_count === "number" ? `${p.page_count} pg` : "—";
                  const sha = typeof p.sha256 === "string" ? `${p.sha256.slice(0, 12)}...` : "—";
                  const isLatest = ver !== null && detail.latest_document?.version === ver;
                  return (
                    <li key={ev.seq} className="flex flex-wrap items-center justify-between gap-2 py-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-slate-900">
                          Version {ver ?? "?"}
                        </span>
                        {isLatest && <Badge tone="info">Current</Badge>}
                        <span className="tabular-nums text-slate-600">
                          {sz} • {pg}
                        </span>
                        <span className="font-mono text-slate-500">{sha}</span>
                      </div>
                      <span className="tabular-nums text-slate-500">
                        {formatKarachiDateTime(ev.ts)} • {ev.actor}
                      </span>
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
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{scoreActionError}</span>
            </div>
          )}

          {pollTimedOut && isScoring && (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-sm text-amber-950"
            >
              <span>
                Scoring has been running for over 3 minutes. Check status manually or wait for
                stale-claim recovery.
              </span>
              <Button variant="secondary" onClick={() => void fetchDetail({ background: true })}>
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Check status
              </Button>
            </div>
          )}

          {/* 3-step visual progress indicator */}
          <ol
            aria-label="Scoring progress"
            aria-live="polite"
            className="grid grid-cols-1 gap-2 sm:grid-cols-3"
          >
            {[
              { step: 1, label: "1. Document uploaded" },
              { step: 2, label: "2. Assistant scoring" },
              { step: 3, label: "3. Ready for review" },
            ].map((item) => {
              const reached = Boolean(detail.latest_document) && progressStage >= item.step;
              const active = Boolean(detail.latest_document) && progressStage === item.step;
              return (
                <li
                  key={item.step}
                  className={clsx(
                    "rounded-md border px-3 py-2 text-xs font-medium",
                    active && isScoring && item.step === 2
                      ? "border-blue-400 bg-blue-50 text-blue-900"
                      : reached
                      ? "border-emerald-300 bg-emerald-50 text-emerald-950"
                      : "border-slate-200 bg-slate-50 text-slate-500"
                  )}
                >
                  {item.label}
                </li>
              );
            })}
          </ol>

          {detail.status === "pending_review" && detail.latest_score && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-300 bg-emerald-50 p-4">
              <div>
                <p className="text-sm font-semibold text-emerald-950">Ready for review</p>
                <p className="mt-0.5 text-xs text-emerald-900">
                  Calibrated risk {detail.latest_score.calibrated_risk_display} •{" "}
                  {formatRecommendation(detail.latest_score.recommendation)}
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
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="font-mono text-2xl font-bold tracking-tight text-slate-900">
              {detail.application_id}
            </h1>
            <StatusBadge status={detail.status} />
          </div>
          <p className="mt-1 text-sm text-slate-700">
            {detail.full_name} • {detail.employer_name} •{" "}
            <span className="tabular-nums">{formatPkr(detail.requested_loan_amount)}</span> (
            {detail.loan_term_months} mo)
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 no-print">
          <Button
            variant="secondary"
            onClick={() => {
              void fetchDetail({ background: true });
              if (underwriterVisible) void fetchAuditEvents();
            }}
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            <span>Refresh</span>
          </Button>
          <Link
            href="/applications"
            className="inline-flex min-h-10 items-center rounded-md border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50"
          >
            All applications
          </Link>
        </div>
      </div>

      {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

      <Tabs tabs={tabs} activeId={resolvedTab} onChange={setActiveTab} />
    </div>
  );
}
