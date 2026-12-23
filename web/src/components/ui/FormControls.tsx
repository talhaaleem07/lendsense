"use client";

import {
  forwardRef,
  useId,
  useState,
  type InputHTMLAttributes,
  type KeyboardEvent,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { Eye, EyeOff } from "lucide-react";
import { cn } from "@/lib/cn";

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

export function FormField({
  label,
  required,
  hint,
  error,
  fieldId,
  children,
}: {
  label: string;
  required?: boolean;
  hint?: string;
  error?: string;
  fieldId: string;
  children: ReactNode;
}) {
  const hintId = `${fieldId}-hint`;
  const errorId = `${fieldId}-error`;
  return (
    <div className="space-y-1">
      <label htmlFor={fieldId} className="block text-sm font-medium text-primary">
        {label}
        {required && (
          <span className="ml-1 text-rose-700 dark:text-rose-400" aria-hidden="true">
            *
          </span>
        )}
      </label>
      {hint && (
        <p id={hintId} className="text-xs text-muted">
          {hint}
        </p>
      )}
      {children}
      {error && (
        <p id={errorId} role="alert" className="text-xs font-medium text-rose-700 dark:text-rose-400">
          {error}
        </p>
      )}
    </div>
  );
}

const CONTROL_BASE =
  "block w-full min-h-10 rounded-md border bg-surface px-3 py-2 text-sm text-primary placeholder:text-muted transition-colors duration-150 disabled:bg-subtle disabled:text-muted";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement>, SharedFieldProps {}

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
    <FormField
      label={label}
      required={rest.required}
      hint={hint}
      error={error}
      fieldId={fieldId}
    >
      <input
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={cn(
          CONTROL_BASE,
          error ? "border-rose-500" : "border-border-strong",
          className
        )}
        {...rest}
      />
    </FormField>
  );
});

export interface PasswordInputProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, "type">,
    SharedFieldProps {
  showCapsLockHint?: boolean;
}

export const PasswordInput = forwardRef<HTMLInputElement, PasswordInputProps>(
  function PasswordInput(
    {
      label,
      hint,
      error,
      id,
      className,
      showCapsLockHint = true,
      "aria-describedby": ariaDescribedBy,
      onKeyDown,
      onKeyUp,
      ...rest
    },
    ref
  ) {
    const generatedId = useId();
    const fieldId = id ?? generatedId;
    const hintId = `${fieldId}-hint`;
    const errorId = `${fieldId}-error`;
    const capsId = `${fieldId}-caps`;
    const [visible, setVisible] = useState(false);
    const [capsOn, setCapsOn] = useState(false);

    const checkCaps = (e: KeyboardEvent<HTMLInputElement>) => {
      if (showCapsLockHint && typeof e.getModifierState === "function") {
        setCapsOn(e.getModifierState("CapsLock"));
      }
    };

    const describedBy = buildDescribedBy(
      hintId,
      errorId,
      Boolean(hint),
      Boolean(error),
      capsOn ? (ariaDescribedBy ? `${ariaDescribedBy} ${capsId}` : capsId) : ariaDescribedBy
    );

    return (
      <FormField
        label={label}
        required={rest.required}
        hint={hint}
        error={error}
        fieldId={fieldId}
      >
        <div className="relative flex items-center">
          <input
            ref={ref}
            id={fieldId}
            type={visible ? "text" : "password"}
            aria-invalid={error ? true : undefined}
            aria-describedby={describedBy}
            onKeyDown={(e) => {
              checkCaps(e);
              onKeyDown?.(e);
            }}
            onKeyUp={(e) => {
              checkCaps(e);
              onKeyUp?.(e);
            }}
            className={cn(
              CONTROL_BASE,
              "pr-11",
              error ? "border-rose-500" : "border-border-strong",
              className
            )}
            {...rest}
          />
          <button
            type="button"
            onClick={() => setVisible((prev) => !prev)}
            aria-pressed={visible}
            aria-label={visible ? "Hide password" : "Show password"}
            className="absolute right-1.5 inline-flex h-8 w-8 items-center justify-center rounded text-muted hover:bg-subtle hover:text-primary cursor-pointer"
          >
            {visible ? (
              <EyeOff className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Eye className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>
        {capsOn && (
          <p id={capsId} className="text-xs font-medium text-amber-800 dark:text-amber-300">
            Caps Lock is on
          </p>
        )}
      </FormField>
    );
  }
);

export interface SelectProps extends SelectHTMLAttributes<HTMLSelectElement>, SharedFieldProps {
  options?: ReadonlyArray<{ value: string; label: string }>;
}

export const Select = forwardRef<HTMLSelectElement, SelectProps>(function Select(
  { label, hint, error, id, className, options, children, "aria-describedby": ariaDescribedBy, ...rest },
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
    <FormField
      label={label}
      required={rest.required}
      hint={hint}
      error={error}
      fieldId={fieldId}
    >
      <select
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={cn(
          CONTROL_BASE,
          error ? "border-rose-500" : "border-border-strong",
          className
        )}
        {...rest}
      >
        {options
          ? options.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))
          : children}
      </select>
    </FormField>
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
    <FormField
      label={label}
      required={rest.required}
      hint={hint}
      error={error}
      fieldId={fieldId}
    >
      <textarea
        ref={ref}
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={cn(
          "block w-full rounded-md border bg-surface px-3 py-2 text-sm text-primary placeholder:text-muted transition-colors duration-150 disabled:bg-subtle disabled:text-muted",
          error ? "border-rose-500" : "border-border-strong",
          className
        )}
        {...rest}
      />
    </FormField>
  );
});

export interface CheckboxProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  label: string;
  hint?: string;
}

export const Checkbox = forwardRef<HTMLInputElement, CheckboxProps>(function Checkbox(
  { label, hint, id, className, ...rest },
  ref
) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  return (
    <label htmlFor={fieldId} className={cn("inline-flex items-start gap-2.5 cursor-pointer", className)}>
      <input
        ref={ref}
        id={fieldId}
        type="checkbox"
        className="mt-0.5 h-4 w-4 rounded border-border-strong text-accent focus:ring-accent"
        {...rest}
      />
      <span className="text-sm text-primary">
        <span>{label}</span>
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </span>
    </label>
  );
});

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
}

export function SegmentedControl<T extends string>({
  label,
  value,
  options,
  onChange,
  className,
}: {
  label: string;
  value: T;
  options: readonly SegmentedOption<T>[];
  onChange: (value: T) => void;
  className?: string;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn(
        "inline-flex rounded-lg border border-border bg-subtle p-1 gap-1",
        className
      )}
    >
      {options.map((opt) => {
        const selected = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={selected}
            onClick={() => onChange(opt.value)}
            className={cn(
              "min-h-8 rounded-md px-3 py-1 text-xs font-medium transition-colors duration-150 cursor-pointer",
              selected
                ? "bg-surface text-primary shadow-xs"
                : "text-muted hover:text-primary"
            )}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
