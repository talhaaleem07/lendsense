"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AlertCircle, ChevronDown, ChevronRight, Download } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import type { DemoSampleItem } from "@/lib/demo-samples";
import { usePublicConfig } from "@/lib/public-config";
import {
  ApplicationCreateSchema,
  ApplicationDetailSchema,
  MODEL_INPUT_SPECS,
  type ModelInputsFormValues,
  type PublicConfig,
} from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { Input, Select } from "@/components/ui/FormControls";
import { useToast } from "@/components/ui/Interactive";

type FieldErrorMap = Record<string, string>;

const ORDERED_FIELD_KEYS = [
  "full_name",
  "employer_name",
  "designation",
  "employment_years",
  "declared_monthly_income",
  "requested_loan_amount",
  "loan_term_months",
  "client_reference",
  ...MODEL_INPUT_SPECS.map((s) => `model_inputs.${s.key}`),
] as const;

export function NewApplicationView({ configOverride }: { configOverride?: PublicConfig } = {}) {
  const router = useRouter();
  const { pushToast } = useToast();
  const { triggerWaking } = useServerStatus();
  const config = usePublicConfig(configOverride);

  const [samples, setSamples] = useState<DemoSampleItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState("");
  const [showModelInputs, setShowModelInputs] = useState(false);

  const [fullName, setFullName] = useState("");
  const [employerName, setEmployerName] = useState("");
  const [designation, setDesignation] = useState("");
  const [employmentYears, setEmploymentYears] = useState("");
  const [declaredIncome, setDeclaredIncome] = useState("");
  const [requestedAmount, setRequestedAmount] = useState("");
  const [loanTermMonths, setLoanTermMonths] = useState("");
  const [clientReference, setClientReference] = useState("");
  const [modelInputStrings, setModelInputStrings] = useState<Record<string, string>>({});

  const [fieldErrors, setFieldErrors] = useState<FieldErrorMap>({});
  const [summaryError, setSummaryError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [rateLimitSeconds, setRateLimitSeconds] = useState(0);

  const fieldRefs = useRef<Record<string, HTMLInputElement | null>>({});

  useRateLimitCountdown(rateLimitSeconds, setRateLimitSeconds);

  useEffect(() => {
    if (!config.samples_enabled) {
      return;
    }
    let active = true;
    fetch("/demo/samples.json", { cache: "no-store" })
      .then((res) => (res.ok ? res.json() : []))
      .then((data: unknown) => {
        if (active && Array.isArray(data)) {
          setSamples(data as DemoSampleItem[]);
        }
      })
      .catch(() => {
        // Non-fatal: manual form entry still works cleanly without presets
      });
    return () => {
      active = false;
    };
  }, [config.samples_enabled]);

  const visibleSamples = config.samples_enabled ? samples : [];
  const selectedSample = visibleSamples.find((s) => s.sample_id === selectedSampleId) ?? null;

  const applySample = (sampleId: string) => {
    setSelectedSampleId(sampleId);
    const match = samples.find((s) => s.sample_id === sampleId);
    if (!match) return;

    const f = match.form;
    setFullName(f.full_name);
    setEmployerName(f.employer_name);
    setDesignation(f.designation ?? "");
    setEmploymentYears(String(f.employment_years));
    setDeclaredIncome(String(f.declared_monthly_income));
    setRequestedAmount(String(f.requested_loan_amount));
    setLoanTermMonths(String(f.loan_term_months));
    setClientReference(`SAMPLE-${match.sample_id}`);

    const miStrings: Record<string, string> = {};
    for (const spec of MODEL_INPUT_SPECS) {
      const val = f.model_inputs[spec.key];
      if (val !== undefined && val !== null) {
        miStrings[spec.key] = String(val);
      }
    }
    setModelInputStrings(miStrings);
    setShowModelInputs(true);
    setFieldErrors({});
    setSummaryError(null);
  };

  const focusFirstError = (errors: FieldErrorMap) => {
    for (const key of ORDERED_FIELD_KEYS) {
      if (errors[key]) {
        if (key.startsWith("model_inputs.")) {
          setShowModelInputs(true);
          window.setTimeout(() => {
            fieldRefs.current[key]?.focus();
          }, 0);
        } else {
          fieldRefs.current[key]?.focus();
        }
        return;
      }
    }
  };

  const parseStrictNumeric = (
    raw: string,
    { required, integerOnly, label }: { required: boolean; integerOnly: boolean; label: string }
  ): { ok: true; value: number | undefined } | { ok: false; message: string } => {
    const trimmed = raw.trim();
    if (!trimmed) {
      return required ? { ok: false, message: `${label} is required.` } : { ok: true, value: undefined };
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      return { ok: false, message: `${label} must be a valid finite number.` };
    }
    if (integerOnly && !Number.isInteger(parsed)) {
      return { ok: false, message: `${label} must be a whole integer.` };
    }
    return { ok: true, value: parsed };
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting || rateLimitSeconds > 0) return;

    const preErrors: FieldErrorMap = {};

    const empRes = parseStrictNumeric(employmentYears, {
      required: true,
      integerOnly: false,
      label: "Employment years",
    });
    if (!empRes.ok) preErrors.employment_years = empRes.message;

    const incRes = parseStrictNumeric(declaredIncome, {
      required: true,
      integerOnly: true,
      label: "Declared monthly income",
    });
    if (!incRes.ok) preErrors.declared_monthly_income = incRes.message;

    const amtRes = parseStrictNumeric(requestedAmount, {
      required: true,
      integerOnly: true,
      label: "Requested loan amount",
    });
    if (!amtRes.ok) preErrors.requested_loan_amount = amtRes.message;

    const termRes = parseStrictNumeric(loanTermMonths, {
      required: true,
      integerOnly: true,
      label: "Loan term",
    });
    if (!termRes.ok) preErrors.loan_term_months = termRes.message;

    const parsedModelInputs: ModelInputsFormValues = {};
    for (const spec of MODEL_INPUT_SPECS) {
      const miRes = parseStrictNumeric(modelInputStrings[spec.key] ?? "", {
        required: false,
        integerOnly: spec.integerOnly,
        label: spec.label,
      });
      if (!miRes.ok) {
        preErrors[`model_inputs.${spec.key}`] = miRes.message;
      } else if (miRes.value !== undefined) {
        parsedModelInputs[spec.key] = miRes.value;
      }
    }

    const candidatePayload = {
      full_name: fullName,
      employer_name: employerName,
      designation: designation.trim() ? designation : null,
      employment_years: empRes.ok ? (empRes.value ?? Number.NaN) : 0,
      declared_monthly_income: incRes.ok ? (incRes.value ?? 0) : 1,
      requested_loan_amount: amtRes.ok ? (amtRes.value ?? 0) : 1,
      loan_term_months: termRes.ok ? (termRes.value ?? 0) : 1,
      model_inputs: parsedModelInputs,
      client_reference: clientReference.trim() ? clientReference : null,
    };

    const zodRes = ApplicationCreateSchema.safeParse(candidatePayload);
    if (!zodRes.success) {
      for (const issue of zodRes.error.issues) {
        const key = issue.path.join(".");
        if (key && !preErrors[key]) {
          preErrors[key] = issue.message;
        }
      }
    }

    if (Object.keys(preErrors).length > 0 || !zodRes.success) {
      setFieldErrors(preErrors);
      setSummaryError("Please fix the highlighted fields before submitting.");
      focusFirstError(preErrors);
      return;
    }

    setFieldErrors({});
    setSummaryError(null);
    setSubmitting(true);

    try {
      const res = await bffRequest("/api/bff/applications", {
        method: "POST",
        body: zodRes.data,
        schema: ApplicationDetailSchema,
        contextCode: "create_application",
        onServerWaking: triggerWaking,
      });
      pushToast(`Created ${res.data.application_id}`, "success");
      router.push(`/applications/${encodeURIComponent(res.data.application_id)}`);
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          setRateLimitSeconds(err.retryAfterSeconds ?? 30);
          return;
        }
        if (isServerUnavailableError(err)) {
          triggerWaking();
          setSummaryError("Server is waking up. Please wait and retry submitting.");
          return;
        }
        if (err.status === 422 && Array.isArray(err.details)) {
          const mapped: FieldErrorMap = {};
          for (const item of err.details) {
            if (!item || typeof item !== "object") continue;
            const rec = item as Record<string, unknown>;
            let rawField = typeof rec.field === "string" ? rec.field : "";
            if (!rawField && Array.isArray(rec.loc)) {
              rawField = rec.loc.map(String).join(".");
            }
            const cleanField = rawField.replace(/^body\./, "");
            const msg = typeof rec.message === "string" ? rec.message : typeof rec.msg === "string" ? rec.msg : "Invalid value.";
            if (cleanField) {
              mapped[cleanField] = msg;
            }
          }
          if (Object.keys(mapped).length > 0) {
            setFieldErrors(mapped);
            setSummaryError("Please correct the fields rejected by validation.");
            focusFirstError(mapped);
            return;
          }
        }
        setSummaryError(err.message);
      } else {
        setSummaryError("Failed to create application. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">New application</h1>
          <p className="mt-1 text-sm text-slate-600">
            {config.samples_enabled
              ? "Enter applicant details or load one of the 6 curated fictional demo samples."
              : "Enter applicant and loan details for underwriting."}
          </p>
        </div>
        <Link
          href="/applications"
          className="inline-flex min-h-10 items-center rounded-md border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50"
        >
          Back to list
        </Link>
      </div>

      {/* Fictional sample preset selector + matching slip download (demo mode only) */}
      {config.samples_enabled && (
      <Card
        title="Fictional Demo Presets"
        description="Optional shortcut to populate synthetic applicant values and download the paired PDF salary slip."
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex-1">
            <Select
              label="Load a fictional sample"
              value={selectedSampleId}
              onChange={(e) => applySample(e.target.value)}
              options={[
                { value: "", label: "Select a fictional demo sample..." },
                ...visibleSamples.map((s) => ({
                  value: s.sample_id,
                  label: `${s.sample_id} — ${s.scenario} (${s.form.full_name})`,
                })),
              ]}
            />
          </div>
          {selectedSample && (
            <a
              href={selectedSample.slip_path}
              download={selectedSample.slip_filename}
              className="inline-flex min-h-10 items-center justify-center gap-2 rounded-md border border-blue-300 bg-blue-50 px-4 py-2 text-sm font-medium text-blue-900 hover:bg-blue-100"
            >
              <Download className="h-4 w-4" aria-hidden="true" />
              <span>Download {selectedSample.slip_filename}</span>
            </a>
          )}
        </div>
      </Card>
      )}

      <Card title="Applicant & Loan Details">
        <form onSubmit={handleSubmit} noValidate className="space-y-6">
          {rateLimitSeconds > 0 && <RateLimitCountdown secondsRemaining={rateLimitSeconds} />}

          {summaryError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{summaryError}</span>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <Input
              ref={(el) => {
                fieldRefs.current.full_name = el;
              }}
              label="Full name"
              name="full_name"
              required
              maxLength={120}
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              error={fieldErrors.full_name}
              hint="1–120 characters"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.employer_name = el;
              }}
              label="Employer name"
              name="employer_name"
              required
              maxLength={120}
              value={employerName}
              onChange={(e) => setEmployerName(e.target.value)}
              error={fieldErrors.employer_name}
              hint="1–120 characters"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.designation = el;
              }}
              label="Designation (optional)"
              name="designation"
              maxLength={120}
              value={designation}
              onChange={(e) => setDesignation(e.target.value)}
              error={fieldErrors.designation}
            />

            <Input
              ref={(el) => {
                fieldRefs.current.employment_years = el;
              }}
              label="Employment years"
              name="employment_years"
              type="number"
              step="0.1"
              min={0}
              max={60}
              required
              value={employmentYears}
              onChange={(e) => setEmploymentYears(e.target.value)}
              error={fieldErrors.employment_years}
              hint="0 to 60 years"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.declared_monthly_income = el;
              }}
              label="Declared monthly income (PKR)"
              name="declared_monthly_income"
              type="number"
              step="1"
              min={1}
              max={1000000000}
              required
              value={declaredIncome}
              onChange={(e) => setDeclaredIncome(e.target.value)}
              error={fieldErrors.declared_monthly_income}
              hint="Whole PKR integer (1..1,000,000,000)"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.requested_loan_amount = el;
              }}
              label="Requested loan amount (PKR)"
              name="requested_loan_amount"
              type="number"
              step="1"
              min={1}
              max={1000000000}
              required
              value={requestedAmount}
              onChange={(e) => setRequestedAmount(e.target.value)}
              error={fieldErrors.requested_loan_amount}
              hint="Whole PKR integer (1..1,000,000,000)"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.loan_term_months = el;
              }}
              label="Loan term (months)"
              name="loan_term_months"
              type="number"
              step="1"
              min={1}
              max={600}
              required
              value={loanTermMonths}
              onChange={(e) => setLoanTermMonths(e.target.value)}
              error={fieldErrors.loan_term_months}
              hint="1 to 600 months"
            />

            <Input
              ref={(el) => {
                fieldRefs.current.client_reference = el;
              }}
              label="Client reference (optional)"
              name="client_reference"
              maxLength={64}
              value={clientReference}
              onChange={(e) => setClientReference(e.target.value)}
              error={fieldErrors.client_reference}
              hint="Up to 64 characters"
            />
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
            <button
              type="button"
              aria-expanded={showModelInputs}
              aria-controls="model-inputs-section"
              onClick={() => setShowModelInputs((prev) => !prev)}
              className="flex w-full items-center justify-between text-left text-sm font-semibold text-slate-900 cursor-pointer"
            >
              <span>{config.demo_mode ? "Model inputs (demo)" : "Model inputs"}</span>
              {showModelInputs ? (
                <ChevronDown className="h-4 w-4 text-slate-600" aria-hidden="true" />
              ) : (
                <ChevronRight className="h-4 w-4 text-slate-600" aria-hidden="true" />
              )}
            </button>

            {showModelInputs && (
              <div
                id="model-inputs-section"
                className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2"
              >
                {MODEL_INPUT_SPECS.map((spec) => {
                  const errKey = `model_inputs.${spec.key}`;
                  return (
                    <Input
                      key={spec.key}
                      ref={(el) => {
                        fieldRefs.current[errKey] = el;
                      }}
                      label={spec.label}
                      name={errKey}
                      type="number"
                      step={spec.step}
                      min={spec.min}
                      max={spec.max}
                      value={modelInputStrings[spec.key] ?? ""}
                      onChange={(e) =>
                        setModelInputStrings((prev) => ({
                          ...prev,
                          [spec.key]: e.target.value,
                        }))
                      }
                      hint={spec.hint}
                      error={fieldErrors[errKey]}
                    />
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-end gap-3">
            <Button
              type="submit"
              loading={submitting}
              loadingLabel="Creating application..."
              disabled={rateLimitSeconds > 0}
            >
              Create application
            </Button>
          </div>
        </form>
      </Card>
    </div>
  );
}
