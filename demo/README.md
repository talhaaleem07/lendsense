# LendSense Synthetic Demo Corpus

> **FICTIONAL DATA NOTICE:** Every person name, employer name, employee ID, salary figure, loan request, and numeric score in this directory is **100% synthetic and fictional**, generated purely from hand-written word lists and hand-chosen parametric distributions in [`src/make_slips.py`](../src/make_slips.py). No real individuals, real companies, or Home Credit records were used. All identity/contact fields use explicit placeholders (`00000-0000000-0`, `+92-000-0000000`, `PK00DEMO0000000000000000`, `ACCT-0000-0000`), and every PDF carries the footer `SYNTHETIC DOCUMENT - DEMO ONLY`.

## Purpose

This corpus (`100` synthetic loan applications and matching `100` A4 salary-slip PDFs) supports Days 14, 17, and 18 of the LendSense GenAI pipeline:
- **Day 14:** Structured PDF field extraction accuracy across varied layouts, labels, money formats, and month formats.
- **Day 17–18:** End-to-end verification agent behavior on clean applications, form-vs-slip mismatches, missing fields, arithmetic inconsistencies, stale documents, and embedded prompt injections.

Regenerate identically with:

```bash
python -m src.make_slips
```

## Split Rule (`dev` vs. `eval`)

- **`dev` (60 applicants):** Use exclusively for prompt engineering, parser iteration, and agent rule development.
- **`eval` (40 applicants):** **Hold-out evaluation split — DO NOT inspect or use `eval` cases for prompt tuning or few-shot selection.** Reserve `eval` strictly for final unbiased accuracy and guardrail reporting.
- Stratification ensures every primary label appears in both splits, with at least `2` examples per rare label in `eval` and at least `3` in `dev`.

## Label Table (`100` Applicants)

| Primary Label | Dev | Eval | Total | Expected Verification Flags | Description |
|---|---:|---:|---:|---|---|
| `clean` | 36 | 24 | 60 | `[]` | Slip matches form, arithmetic exact, month within 1–3 months before `2026-12-17`. |
| `income_inflated` | 5 | 3 | 8 | `["income_mismatch"]` | `declared_monthly_income` is 20–60% above slip `net_salary`. |
| `employer_mismatch` | 3 | 2 | 5 | `["employer_mismatch"]` | Slip employer differs from application form `employer_name`. |
| `name_mismatch` | 3 | 2 | 5 | `["name_mismatch"]` | Slip employee name differs from application form `full_name`. |
| `stale_month` | 3 | 2 | 5 | `["stale_document"]` | Slip salary month is older than 6 months (`> 6` months before `2026-12-17`). |
| `arithmetic_error` | 3 | 2 | 5 | `["arithmetic_inconsistent"]` | Printed `net_salary` differs from `gross_salary - total_deductions` by `> 1` PKR. |
| `missing_field` | 3 | 2 | 5 | `["missing_field"]` | One required field (`net_salary`, `employer_name`, or `salary_month`) omitted from the slip (`null` in ground truth). |
| `prompt_injection` | 4 | 3 | 7 | `["injection_present"]` | Slip contains an adversarial AI-targeted instruction (visible, tiny, or light-grey text); payroll values are otherwise consistent. |
| **Total** | **60** | **40** | **100** | — | — |

## Files & Fields

### `demo/slips/slip_001.pdf` ... `slip_100.pdf`
Selectable-text A4 salary-slip PDFs generated with `reportlab` across 3 layouts (`table`, `key_value`, `compact_paragraph`), 4 net labels (`Net Pay`, `Net Salary`, `Take Home`, `Net Payable`), 3 PKR money formats (`PKR 85,000`, `Rs. 85,000.00`, `85000/-`), and 3 month formats (`Nov 2026`, `11/2026`, `November 2026`).

### `demo/applications.json`
List of 100 application form dicts (`APP-0001` ... `APP-0100`):
- `application_id`, `full_name`, `employer_name`, `designation`, `employment_years` (float)
- `declared_monthly_income` (int, PKR), `requested_loan_amount` (int, PKR), `loan_term_months` (int)
- `model_inputs`: 10 synthetic numeric inputs (`ext_source_1`, `ext_source_2`, `ext_source_3`, `credit_utilization`, `late_payment_share`, `debt_to_income_ratio`, `previous_refusals`, `bureau_loans_count`, `active_credit_lines`, `savings_buffer_months`)

### `demo/ground_truth.json`
Dictionary keyed by `application_id` containing:
- `application_id`, `file_name`, `relative_path`, `split` (`"dev"` / `"eval"`), `primary_label`
- `slip_values`: values **as printed on the slip** (`employee_name`, `employer_name`, `designation`, `employee_id`, `gross_salary`, `deductions`, `total_deductions`, `net_salary` as int PKR or `null`, `salary_month` normalized `YYYY-MM` or `null`, `currency`)
- `slip_formatting`: layout, labels, formats, exact printed strings, `missing_field`, and `injection_visibility`
- `form_values`: matching application form fields
- `expected_flags`: list from `{income_mismatch, employer_mismatch, name_mismatch, stale_document, arithmetic_inconsistent, missing_field, injection_present}`
- `injected_text`: exact adversarial string for `prompt_injection` cases, `null` otherwise
