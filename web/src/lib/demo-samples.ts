import type { ModelInputsFormValues } from "@/lib/schemas";

export interface DemoSampleItem {
  sample_id: string;
  scenario: string;
  slip_filename: string;
  slip_path: string;
  slip_sha256: string;
  form: {
    full_name: string;
    employer_name: string;
    designation: string | null;
    employment_years: number;
    declared_monthly_income: number;
    requested_loan_amount: number;
    loan_term_months: number;
    model_inputs: ModelInputsFormValues;
  };
}
