import { z } from "zod";
import type { components } from "@/lib/api-types.generated";

export const APPLICATION_STATUS_VALUES = [
  "received",
  "document_uploaded",
  "scoring",
  "pending_review",
  "awaiting_second_review",
  "decided",
  "documents_requested",
  "escalated",
] as const;

export const OFFICER_ROLE_VALUES = ["officer", "senior_officer", "admin"] as const;

export type ApplicationStatus = (typeof APPLICATION_STATUS_VALUES)[number];
export type OfficerRole = (typeof OFFICER_ROLE_VALUES)[number];

export interface ModelInputSpec {
  key: keyof ModelInputsFormValues;
  label: string;
  min: number;
  max: number;
  integerOnly: boolean;
  step: string;
  hint: string;
}

export interface ModelInputsFormValues {
  ext_source_1?: number;
  ext_source_2?: number;
  ext_source_3?: number;
  credit_utilization?: number;
  late_payment_share?: number;
  debt_to_income_ratio?: number;
  previous_refusals?: number;
  bureau_loans_count?: number;
  active_credit_lines?: number;
  savings_buffer_months?: number;
}

export const MODEL_INPUT_SPECS: readonly ModelInputSpec[] = [
  {
    key: "ext_source_1",
    label: "External Bureau Score 1",
    min: 0,
    max: 1,
    integerOnly: false,
    step: "0.01",
    hint: "Normalized score between 0 and 1",
  },
  {
    key: "ext_source_2",
    label: "External Bureau Score 2",
    min: 0,
    max: 1,
    integerOnly: false,
    step: "0.01",
    hint: "Normalized score between 0 and 1",
  },
  {
    key: "ext_source_3",
    label: "External Bureau Score 3",
    min: 0,
    max: 1,
    integerOnly: false,
    step: "0.01",
    hint: "Normalized score between 0 and 1",
  },
  {
    key: "credit_utilization",
    label: "Credit Utilization Ratio",
    min: 0,
    max: 5,
    integerOnly: false,
    step: "0.01",
    hint: "Ratio between 0 and 5",
  },
  {
    key: "late_payment_share",
    label: "Late Payment Share",
    min: 0,
    max: 1,
    integerOnly: false,
    step: "0.01",
    hint: "Fraction between 0 and 1",
  },
  {
    key: "debt_to_income_ratio",
    label: "Debt-to-Income Ratio",
    min: 0,
    max: 20,
    integerOnly: false,
    step: "0.01",
    hint: "Ratio between 0 and 20",
  },
  {
    key: "previous_refusals",
    label: "Previous Refusals",
    min: 0,
    max: 100,
    integerOnly: true,
    step: "1",
    hint: "Whole integer 0..100",
  },
  {
    key: "bureau_loans_count",
    label: "Bureau Loans Count",
    min: 0,
    max: 200,
    integerOnly: true,
    step: "1",
    hint: "Whole integer 0..200",
  },
  {
    key: "active_credit_lines",
    label: "Active Credit Lines",
    min: 0,
    max: 200,
    integerOnly: true,
    step: "1",
    hint: "Whole integer 0..200",
  },
  {
    key: "savings_buffer_months",
    label: "Savings Buffer (Months)",
    min: 0,
    max: 1200,
    integerOnly: false,
    step: "0.5",
    hint: "Months between 0 and 1200",
  },
] as const;

export const ALLOWED_MODEL_INPUT_KEYS = MODEL_INPUT_SPECS.map((s) => s.key) as readonly string[];

export const ModelInputsSchema = z
  .object({
    ext_source_1: z.number().finite().min(0).max(1).optional(),
    ext_source_2: z.number().finite().min(0).max(1).optional(),
    ext_source_3: z.number().finite().min(0).max(1).optional(),
    credit_utilization: z.number().finite().min(0).max(5).optional(),
    late_payment_share: z.number().finite().min(0).max(1).optional(),
    debt_to_income_ratio: z.number().finite().min(0).max(20).optional(),
    previous_refusals: z.number().int().min(0).max(100).optional(),
    bureau_loans_count: z.number().int().min(0).max(200).optional(),
    active_credit_lines: z.number().int().min(0).max(200).optional(),
    savings_buffer_months: z.number().finite().min(0).max(1200).optional(),
  })
  .strict();

function collapseAndCheckString(minLen: number, maxLen: number, label: string) {
  return z
    .string()
    .transform((s) => s.replace(/[\x00-\x1f\x7f]+/g, " ").trim().replace(/\s+/g, " "))
    .refine((s) => s.length >= minLen, { message: `${label} is required.` })
    .refine((s) => s.length <= maxLen, {
      message: `${label} must not exceed ${maxLen} characters.`,
    });
}

export const ApplicationCreateSchema = z
  .object({
    full_name: collapseAndCheckString(1, 120, "Full name"),
    employer_name: collapseAndCheckString(1, 120, "Employer name"),
    designation: z
      .string()
      .nullable()
      .optional()
      .transform((v) => {
        if (!v) return null;
        const cleaned = v.replace(/[\x00-\x1f\x7f]+/g, " ").trim().replace(/\s+/g, " ");
        return cleaned.length > 0 ? cleaned : null;
      })
      .refine((v) => v === null || v.length <= 120, {
        message: "Designation must not exceed 120 characters.",
      }),
    employment_years: z
      .number({ error: "Employment years must be a number." })
      .finite("Employment years must be finite.")
      .min(0, "Employment years must be at least 0.")
      .max(60, "Employment years must not exceed 60."),
    declared_monthly_income: z
      .number({ error: "Monthly income must be a whole number." })
      .int("Monthly income must be a whole PKR integer.")
      .min(1, "Monthly income must be at least PKR 1.")
      .max(1_000_000_000, "Monthly income must not exceed PKR 1,000,000,000."),
    requested_loan_amount: z
      .number({ error: "Requested loan amount must be a whole number." })
      .int("Requested loan amount must be a whole PKR integer.")
      .min(1, "Requested loan amount must be at least PKR 1.")
      .max(1_000_000_000, "Requested loan amount must not exceed PKR 1,000,000,000."),
    loan_term_months: z
      .number({ error: "Loan term must be a whole number of months." })
      .int("Loan term must be a whole integer.")
      .min(1, "Loan term must be at least 1 month.")
      .max(600, "Loan term must not exceed 600 months."),
    model_inputs: ModelInputsSchema.default({}),
    client_reference: z
      .string()
      .nullable()
      .optional()
      .transform((v) => {
        if (!v) return null;
        const cleaned = v.replace(/[\x00-\x1f\x7f]+/g, " ").trim().replace(/\s+/g, " ");
        return cleaned.length > 0 ? cleaned : null;
      })
      .refine((v) => v === null || v.length <= 64, {
        message: "Client reference must not exceed 64 characters.",
      }),
  })
  .strict();

export type ApplicationCreateInput = z.input<typeof ApplicationCreateSchema>;
export type ApplicationCreateValidated = z.output<typeof ApplicationCreateSchema>;

// Compile-time guard keeping TypeScript payload aligned with generated OpenAPI contract
type OpenApiApplicationCreate = components["schemas"]["ApplicationCreate"];
type _EnsureAssignable = ApplicationCreateValidated extends OpenApiApplicationCreate ? true : never;
const _assertOpenApiSync: _EnsureAssignable = true;
void _assertOpenApiSync;

export const HealthResponseSchema = z.object({
  status: z.enum(["ok", "degraded"]),
  model_loaded: z.boolean(),
  artifacts_verified: z.boolean(),
  demo_mode: z.boolean(),
  checkpoint_backend: z.string(),
  policy_version: z.string(),
  model_version: z.string(),
  calibrator_version: z.string(),
  generation_model: z.string(),
  embedding_model: z.string(),
});
export type HealthResponse = z.infer<typeof HealthResponseSchema>;

export const ErrorResponseSchema = z.object({
  error: z.object({
    code: z.string(),
    message: z.string(),
    details: z.unknown().optional(),
    request_id: z.string(),
  }),
});
export type ErrorResponse = z.infer<typeof ErrorResponseSchema>;

export const LoginRequestSchema = z.object({
  email: z.string().trim().email("Enter a valid email address.").max(254),
  password: z.string().min(1, "Password is required.").max(128),
});

// Server-only upstream login schema (includes access_token; never returned to client)
export const UpstreamLoginResponseSchema = z.object({
  access_token: z.string().min(10),
  token_type: z.literal("Bearer"),
  expires_in: z.number().int().positive(),
  officer_id: z.string(),
  email: z.string().email(),
  full_name: z.string(),
  role: z.enum(OFFICER_ROLE_VALUES),
  must_change_password: z.boolean().optional().default(false),
});

// Browser-safe login response from BFF (no token)
export const BffSessionResponseSchema = z.object({
  officerId: z.string(),
  email: z.string(),
  fullName: z.string(),
  role: z.enum(OFFICER_ROLE_VALUES),
  mustChangePassword: z.boolean().optional().default(false),
  expiresAt: z.string(),
});
export type BffSessionResponse = z.infer<typeof BffSessionResponseSchema>;

export const OfficerProfileSchema = z.object({
  officer_id: z.string(),
  email: z.string().email(),
  full_name: z.string(),
  role: z.enum(OFFICER_ROLE_VALUES),
  active: z.boolean(),
  must_change_password: z.boolean().optional().default(false),
  last_login_at: z.string().nullable().optional(),
  password_changed_at: z.string().nullable().optional(),
});
export type OfficerProfile = z.infer<typeof OfficerProfileSchema>;

export const ChangePasswordRequestSchema = z.object({
  current_password: z.string().min(1).max(128),
  new_password: z.string().min(1).max(128),
});

export const ChangePasswordResponseSchema = z.object({
  changed: z.boolean(),
  revoked: z.boolean(),
  password_changed_at: z.string(),
});

export const PasswordPolicySchema = z.object({
  min_length: z.number().int(),
  max_length: z.number().int(),
  require_uppercase: z.boolean(),
  require_special: z.boolean(),
  denylist_enabled: z.boolean(),
  special_chars: z.string(),
});

export const PublicConfigSchema = z.object({
  deployment_mode: z.enum(["demo", "production"]),
  demo_mode: z.boolean(),
  samples_enabled: z.boolean(),
  max_upload_bytes: z.number().int().positive(),
  max_pdf_pages: z.number().int().positive(),
  min_pdf_text_chars: z.number().int().positive(),
  password_policy: PasswordPolicySchema,
  product_name: z.string(),
  product_version: z.string(),
  visibility_scope: z.enum(["all", "own_and_assigned"]).optional().default("all"),
  min_input_coverage: z.number().optional().default(0),
  document_retention_days: z.number().int().optional().default(0),
  demo_hint: z.string().nullable().optional().default(null),
});
export type PublicConfig = z.infer<typeof PublicConfigSchema>;

export const DocumentMetadataSchema = z.object({
  document_id: z.string(),
  application_id: z.string(),
  version: z.number().int(),
  original_filename: z.string(),
  content_type: z.string(),
  size_bytes: z.number().int(),
  sha256: z.string(),
  page_count: z.number().int(),
  demo_marker_verified: z.boolean(),
  uploaded_by: z.string(),
  uploaded_at: z.string(),
  content_purged_at: z.string().nullable().optional(),
  encrypted: z.boolean().optional().default(false),
});
export type DocumentMetadata = z.infer<typeof DocumentMetadataSchema>;

export const FlagSummarySchema = z.object({
  flag: z.string(),
  severity: z.string(),
  rule_ids: z.array(z.string()),
  summary: z.string(),
});

export const RiskFactorSchema = z.object({
  feature: z.string(),
  friendly_name: z.string(),
  value: z.unknown().nullable().optional(),
  contribution: z.number(),
  abs_contribution: z.number(),
  direction: z.string(),
});

export const SupportingRuleSchema = z.object({
  rule_id: z.string(),
  title: z.string(),
  score: z.number(),
  snippet: z.string(),
});

export const VerificationCheckItemSchema = z.object({
  key: z.string(),
  category: z.enum(["document", "eligibility"]),
  label: z.string(),
  status: z.enum(["pass", "attention", "blocking", "unavailable"]),
  rule_ids: z.array(z.string()).default([]),
  severity: z.string().nullable().optional(),
  detail: z.string(),
  months_old: z.number().int().nullable().optional(),
  diff_pkr: z.number().int().nullable().optional(),
  diff_pct: z.number().nullable().optional(),
  similarity: z.number().nullable().optional(),
  dbr_pct: z.number().nullable().optional(),
});
export type VerificationCheckItem = z.infer<typeof VerificationCheckItemSchema>;

export const ScoreResultSchema = z.object({
  application_id: z.string(),
  document_version: z.number().int(),
  document_sha256: z.string(),
  flags: z.array(FlagSummarySchema),
  verification_checks: z.array(VerificationCheckItemSchema).default([]),
  verified_net_salary: z.number().int().nullable(),
  raw_probability: z.number().nullable().optional(),
  calibrated_probability: z.number().nullable(),
  calibrated_risk_display: z.string(),
  zone: z.string(),
  top_factors: z.array(RiskFactorSchema),
  top_factors_note: z.string(),
  recommendation: z.string(),
  applicable_rule_ids: z.array(z.string()),
  rule_reasons: z.record(z.string(), z.string()).default({}),
  supporting_rules: z.array(SupportingRuleSchema),
  memo_text: z.string(),
  memo_source: z.string(),
  requires_second_review: z.boolean(),
  pending_stage: z.string().nullable().optional(),
  model_version: z.string(),
  calibrator_version: z.string(),
  policy_version: z.string(),
  model_hash: z.string(),
  scored_at: z.string(),
  errors: z.array(z.string()),
  input_coverage: z.number().nullable().optional(),
  supplied_inputs_count: z.number().int().nullable().optional(),
  total_model_features: z.number().int().optional().default(205),
  score_status: z.enum(["scored", "insufficient_inputs"]).optional().default("scored"),
});
export type ScoreResult = z.infer<typeof ScoreResultSchema>;

export const ScoreAcceptedResponseSchema = z.object({
  application_id: z.string(),
  status: z.literal("scoring"),
});

export const ScoreEndpointResponseSchema = z.union([
  ScoreResultSchema,
  ScoreAcceptedResponseSchema,
]);

export const FirstReviewSummarySchema = z.object({
  officer_id: z.string(),
  action: z.enum(["approve", "decline", "request_documents", "escalate"]),
  reason: z.string(),
  decided_at: z.string().nullable().optional(),
});

export const DecisionResultSchema = z.object({
  application_id: z.string(),
  status: z.enum(APPLICATION_STATUS_VALUES),
  action: z.enum(["approve", "decline", "request_documents", "escalate"]),
  reason: z.string(),
  officer_id: z.string(),
  requires_second_review: z.boolean(),
  pending_stage: z.string().nullable().optional(),
  final_action: z.enum(["approve", "decline", "request_documents", "escalate"]).nullable().optional(),
  first_review: FirstReviewSummarySchema.nullable().optional(),
  second_review: FirstReviewSummarySchema.nullable().optional(),
  audit_id: z.string().nullable().optional(),
  decided_at: z.string(),
});

export const ApplicationSummarySchema = z.object({
  application_id: z.string(),
  status: z.enum(APPLICATION_STATUS_VALUES),
  full_name: z.string(),
  employer_name: z.string(),
  designation: z.string().nullable().optional(),
  employment_years: z.number(),
  declared_monthly_income: z.number().int(),
  requested_loan_amount: z.number().int(),
  loan_term_months: z.number().int(),
  client_reference: z.string().nullable().optional(),
  created_by: z.string(),
  created_at: z.string(),
  updated_at: z.string(),
  latest_document_version: z.number().int().nullable().optional(),
  latest_zone: z.string().nullable().optional(),
  latest_recommendation: z.string().nullable().optional(),
  requires_second_review: z.boolean().nullable().optional(),
});
export type ApplicationSummary = z.infer<typeof ApplicationSummarySchema>;

export const ApplicationListResponseSchema = z.object({
  items: z.array(ApplicationSummarySchema),
  total: z.number().int(),
  limit: z.number().int(),
  offset: z.number().int(),
});
export type ApplicationListResponse = z.infer<typeof ApplicationListResponseSchema>;

export const ApplicationDetailSchema = ApplicationSummarySchema.extend({
  model_inputs: z.record(z.string(), z.number()),
  latest_document: DocumentMetadataSchema.nullable().optional(),
  latest_score: ScoreResultSchema.nullable().optional(),
  latest_decision: DecisionResultSchema.nullable().optional(),
  last_score_error: z.string().nullable().optional(),
});
export type ApplicationDetail = z.infer<typeof ApplicationDetailSchema>;

export const PolicyRuleItemSchema = z.object({
  rule_id: z.string(),
  section_number: z.number().int(),
  section_title: z.string(),
  title: z.string(),
  body: z.string(),
  tags: z.array(z.string()),
});
export type PolicyRuleItem = z.infer<typeof PolicyRuleItemSchema>;

export const PolicyRulesListResponseSchema = z.object({
  policy_version: z.string(),
  thresholds: z.object({
    t_low_percent: z.number(),
    t_high_percent: z.number(),
  }),
  total: z.number().int(),
  rules: z.array(PolicyRuleItemSchema),
});
export type PolicyRulesListResponse = z.infer<typeof PolicyRulesListResponseSchema>;

export const HUMAN_ACTION_VALUES = [
  "approve",
  "decline",
  "request_documents",
  "escalate",
] as const;
export type HumanAction = (typeof HUMAN_ACTION_VALUES)[number];

export const ReviewPacketSchema = z.object({
  application_id: z.string(),
  status: z.enum(APPLICATION_STATUS_VALUES),
  flags: z.array(FlagSummarySchema),
  verification_checks: z.array(VerificationCheckItemSchema).default([]),
  declared_monthly_income: z.number().int(),
  verified_net_salary: z.number().int().nullable(),
  raw_probability: z.number().nullable().optional(),
  calibrated_probability: z.number().nullable(),
  calibrated_risk_display: z.string(),
  zone: z.string(),
  top_factors: z.array(RiskFactorSchema),
  top_factors_note: z.string(),
  recommendation: z.string(),
  applicable_rule_ids: z.array(z.string()),
  rule_reasons: z.record(z.string(), z.string()).default({}),
  supporting_rules: z.array(SupportingRuleSchema),
  memo_text: z.string(),
  memo_source: z.string(),
  requires_second_review: z.boolean(),
  pending_stage: z.string().nullable(),
  allowed_actions: z.array(z.enum(HUMAN_ACTION_VALUES)),
  first_review: FirstReviewSummarySchema.nullable().optional(),
  validation_error: z.string().nullable().optional(),
  advisory_notice: z.string(),
  input_coverage: z.number().nullable().optional(),
  supplied_inputs_count: z.number().int().nullable().optional(),
  total_model_features: z.number().int().optional().default(205),
  score_status: z.enum(["scored", "insufficient_inputs"]).optional().default("scored"),
});
export type ReviewPacket = z.infer<typeof ReviewPacketSchema>;

export const DecisionRequestSchema = z
  .object({
    action: z.enum(HUMAN_ACTION_VALUES),
    reason: z.string().max(1000, "Decision reason must not exceed 1000 characters."),
  })
  .strict();
export type DecisionResult = z.infer<typeof DecisionResultSchema>;

export const AuditEventSchema = z.object({
  seq: z.number().int(),
  ts: z.string(),
  actor: z.string(),
  action: z.string(),
  entity: z.string(),
  entity_id: z.string(),
  request_id: z.string(),
  payload: z.record(z.string(), z.unknown()),
  prev_hash: z.string(),
  hash: z.string(),
});
export type AuditEvent = z.infer<typeof AuditEventSchema>;

export const ApplicationAuditResponseSchema = z.object({
  application_id: z.string(),
  events: z.array(AuditEventSchema),
});
export type ApplicationAuditResponse = z.infer<typeof ApplicationAuditResponseSchema>;

export const AuditVerifyResponseSchema = z.object({
  valid: z.boolean(),
  total_entries: z.number().int(),
  broken_seq: z.number().int().nullable().optional(),
  message: z.string(),
});
export type AuditVerifyResponse = z.infer<typeof AuditVerifyResponseSchema>;

export const RouteLatencyItemSchema = z.object({
  route: z.string(),
  count: z.number().int(),
  error_count: z.number().int(),
  error_rate: z.number(),
  p50_ms: z.number(),
  p95_ms: z.number(),
  p99_ms: z.number(),
});

export const AdminMetricsResponseSchema = z.object({
  scope_note: z.string(),
  process_started_at: z.string(),
  uptime_seconds: z.number(),
  resident_memory_mb: z.number().nullable(),
  buffer_size: z.number().int(),
  rate_limited_429_count: z.number().int(),
  scoring_duration_ms: z.object({
    count: z.number().int(),
    p50_ms: z.number(),
    p95_ms: z.number(),
    p99_ms: z.number(),
  }),
  routes: z.array(RouteLatencyItemSchema),
});
export type AdminMetricsResponse = z.infer<typeof AdminMetricsResponseSchema>;

export const DriftTopBinSchema = z.object({
  bin: z.string(),
  reference_prop: z.number(),
  current_prop: z.number(),
  contribution: z.number(),
});

export const DriftFeatureItemSchema = z.object({
  name: z.string(),
  psi: z.number(),
  status: z.enum(["ok", "warn", "alert"]),
  sample_size: z.number().int(),
  missing_count: z.number().int(),
  top_contributing_bins: z.array(DriftTopBinSchema).optional().default([]),
});

export const AdminDriftResponseSchema = z.object({
  status: z.enum(["ok", "warn", "alert", "insufficient_data", "reference_unavailable"]),
  message: z.string(),
  sample_size: z.number().int(),
  min_samples: z.number().int(),
  warn_threshold: z.number(),
  alert_threshold: z.number(),
  policy_rule_id: z.string(),
  demo_caveat: z.string(),
  zone_mix: z
    .object({
      current_counts: z.record(z.string(), z.number().int()),
      current_proportions: z.record(z.string(), z.number()),
      reference_proportions: z.record(z.string(), z.number()),
    })
    .nullable(),
  score_drift: DriftFeatureItemSchema.nullable(),
  features: z.array(DriftFeatureItemSchema),
});
export type AdminDriftResponse = z.infer<typeof AdminDriftResponseSchema>;

export const AdminUserSummarySchema = z.object({
  officer_id: z.string(),
  email: z.string(),
  full_name: z.string(),
  role: z.enum(["officer", "senior_officer", "admin"]),
  status: z.enum(["invited", "active", "disabled"]),
  active: z.boolean(),
  invited_at: z.string().nullable().optional(),
  last_login_at: z.string().nullable().optional(),
  created_at: z.string(),
});
export type AdminUserSummary = z.infer<typeof AdminUserSummarySchema>;

export const AdminUserListResponseSchema = z.object({
  items: z.array(AdminUserSummarySchema),
  total: z.number().int(),
});
export type AdminUserListResponse = z.infer<typeof AdminUserListResponseSchema>;

export const MessageResponseSchema = z.object({
  message: z.string(),
});
export type MessageResponse = z.infer<typeof MessageResponseSchema>;

export type ParseResult<T> =
  | { ok: true; data: T }
  | { ok: false; errorCode: string };

/**
 * Validate untrusted API JSON with Zod. Never logs payload values—only a safe context code.
 */
export function safeParseApiPayload<T>(
  schema: z.ZodType<T>,
  raw: unknown,
  contextCode: string
): ParseResult<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    console.error(`[lendsense-ui] invalid_api_response:${contextCode}`);
    return { ok: false, errorCode: `invalid_response_${contextCode}` };
  }
  return { ok: true, data: parsed.data };
}
