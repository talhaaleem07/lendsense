"use client";

import { CheckCircle2, Circle } from "lucide-react";
import { cn } from "@/lib/cn";
import {
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  PASSWORD_SPECIAL_CHARS,
  evaluatePasswordPolicy,
  isPasswordPolicySatisfied,
} from "@/lib/password-policy";

export function PasswordPolicyChecklist({ password }: { password: string }) {
  const checks = evaluatePasswordPolicy(password);
  const policyOk = isPasswordPolicySatisfied(password);

  const score =
    (checks.lengthOk ? 1 : 0) +
    (checks.hasUppercase ? 1 : 0) +
    (checks.hasSpecial ? 1 : 0) +
    (/[0-9]/.test(password) && /[a-z]/.test(password) ? 1 : 0);

  const strengthLabel = !password
    ? "Enter password"
    : !policyOk || score <= 2
      ? "Weak"
      : score === 3
        ? "Fair"
        : "Strong";

  const strengthWidth = !password
    ? "w-0"
    : strengthLabel === "Weak"
      ? "w-1/3 bg-rose-500"
      : strengthLabel === "Fair"
        ? "w-2/3 bg-amber-500"
        : "w-full bg-emerald-600";

  const items = [
    {
      key: "len",
      ok: checks.lengthOk,
      label: `${PASSWORD_MIN_LENGTH}–${PASSWORD_MAX_LENGTH} characters`,
    },
    {
      key: "upper",
      ok: checks.hasUppercase,
      label: "At least one uppercase letter (A-Z)",
    },
    {
      key: "special",
      ok: checks.hasSpecial,
      label: "At least one special character",
    },
  ];

  return (
    <div className="rounded-lg border border-border bg-subtle/60 p-3 text-xs text-secondary space-y-2.5">
      <div className="space-y-1">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-primary">Password strength</span>
          <span className="font-medium text-muted">{strengthLabel}</span>
        </div>
        <div
          className="h-1.5 w-full overflow-hidden rounded-full bg-border"
          role="progressbar"
          aria-label="Password strength"
          aria-valuemin={0}
          aria-valuemax={4}
          aria-valuenow={password ? score : 0}
        >
          <div className={cn("h-full transition-all duration-150", strengthWidth)} />
        </div>
      </div>

      <ul className="space-y-1">
        {items.map((item) => (
          <li
            key={item.key}
            className={cn(
              "flex items-center gap-1.5",
              item.ok ? "text-[var(--success-fg)] font-medium" : "text-muted"
            )}
          >
            {item.ok ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <Circle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            )}
            <span>{item.label}</span>
          </li>
        ))}
      </ul>

      <p className="text-[11px] text-muted">
        Allowed special characters: <code className="break-all">{PASSWORD_SPECIAL_CHARS}</code>
      </p>
    </div>
  );
}
