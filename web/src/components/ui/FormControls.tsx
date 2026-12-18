import {
  forwardRef,
  useId,
  type InputHTMLAttributes,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { clsx } from "clsx";

interface SharedFieldProps {
  label: string;
  hint?: string;
  error?: string;
}

function buildDescribedBy(
  hintId: string,
  errorId: string,
  hasHint: boolean,
  hasError: boolean,
  existing?: string
): string | undefined {
  const parts: string[] = [];
  if (existing) parts.push(existing);
  if (hasHint) parts.push(hintId);
  if (hasError) parts.push(errorId);
  return parts.length > 0 ? parts.join(" ") : undefined;
}

export interface InputProps
  extends InputHTMLAttributes<HTMLInputElement>,
    SharedFieldProps {}

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  { label, hint, error, id, className, "aria-describedby": ariaDescribedBy, ...rest },
  ref
) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  const hintId = `${fieldId}-hint`;
  const errorId = `${fieldId}-error`;
  const describedBy = buildDescribedBy(
    hintId,
    errorId,
    Boolean(hint),
    Boolean(error),
    ariaDescribedBy
  );

  return (
    <div className="space-y-1">
      <label htmlFor={fieldId} className="block text-sm font-medium text-slate-900">
        {label}
        {rest.required && (
          <span className="ml-1 text-rose-700" aria-hidden="true">
            *
          </span>
        )}
      </label>
      <input
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={clsx(
          "block w-full min-h-10 rounded-md border bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 disabled:bg-slate-100 disabled:text-slate-500",
          error ? "border-rose-600 focus-visible:outline-rose-700" : "border-slate-300",
          className
        )}
        {...rest}
      />
      {hint && (
        <p id={hintId} className="text-xs text-slate-600">
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs font-medium text-rose-700">
          {error}
        </p>
      )}
    </div>
  );
});

export interface SelectOption {
  value: string;
  label: string;
}

export interface SelectProps
  extends SelectHTMLAttributes<HTMLSelectElement>,
    SharedFieldProps {
  options: readonly SelectOption[];
}

export const Select = forwardRef<HTMLSelectElement, SelectProps>(function Select(
  {
    label,
    hint,
    error,
    options,
    id,
    className,
    "aria-describedby": ariaDescribedBy,
    ...rest
  },
  ref
) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  const hintId = `${fieldId}-hint`;
  const errorId = `${fieldId}-error`;
  const describedBy = buildDescribedBy(
    hintId,
    errorId,
    Boolean(hint),
    Boolean(error),
    ariaDescribedBy
  );

  return (
    <div className="space-y-1">
      <label htmlFor={fieldId} className="block text-sm font-medium text-slate-900">
        {label}
      </label>
      <select
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={clsx(
          "block w-full min-h-10 rounded-md border bg-white px-3 py-2 text-sm text-slate-900 disabled:bg-slate-100",
          error ? "border-rose-600" : "border-slate-300",
          className
        )}
        {...rest}
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
      {hint && (
        <p id={hintId} className="text-xs text-slate-600">
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs font-medium text-rose-700">
          {error}
        </p>
      )}
    </div>
  );
});

export interface TextareaProps
  extends TextareaHTMLAttributes<HTMLTextAreaElement>,
    SharedFieldProps {}

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaProps>(function Textarea(
  { label, hint, error, id, className, "aria-describedby": ariaDescribedBy, ...rest },
  ref
) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  const hintId = `${fieldId}-hint`;
  const errorId = `${fieldId}-error`;
  const describedBy = buildDescribedBy(
    hintId,
    errorId,
    Boolean(hint),
    Boolean(error),
    ariaDescribedBy
  );

  return (
    <div className="space-y-1">
      <label htmlFor={fieldId} className="block text-sm font-medium text-slate-900">
        {label}
      </label>
      <textarea
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={clsx(
          "block w-full rounded-md border bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400",
          error ? "border-rose-600" : "border-slate-300",
          className
        )}
        {...rest}
      />
      {hint && (
        <p id={hintId} className="text-xs text-slate-600">
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs font-medium text-rose-700">
          {error}
        </p>
      )}
    </div>
  );
});
