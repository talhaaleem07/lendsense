"use client";

import { useId, useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { AlertCircle, CheckCircle2, Circle, Eye, EyeOff, KeyRound } from "lucide-react";
import { bffRequest, BffClientError } from "@/lib/client-api";
import {
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  PASSWORD_SPECIAL_CHARS,
  evaluatePasswordPolicy,
  isPasswordPolicySatisfied,
  mapPasswordPolicyErrorCode,
} from "@/lib/password-policy";
import { ChangePasswordResponseSchema } from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";

export function ChangePasswordView() {
  const router = useRouter();
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showCurrent, setShowCurrent] = useState(false);
  const [showNew, setShowNew] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const currentId = useId();
  const newId = useId();
  const confirmId = useId();

  const checks = evaluatePasswordPolicy(newPassword);
  const policyOk = isPasswordPolicySatisfied(newPassword);
  const matchesConfirm = newPassword.length > 0 && newPassword === confirmPassword;

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting) return;

    if (!currentPassword) {
      setFormError("Please enter your current password.");
      return;
    }
    if (!policyOk) {
      setFormError("Please satisfy all password requirements below.");
      return;
    }
    if (!matchesConfirm) {
      setFormError("New password and confirmation do not match.");
      return;
    }

    setSubmitting(true);
    setFormError(null);

    try {
      await bffRequest("/api/auth/change-password", {
        method: "POST",
        body: {
          current_password: currentPassword,
          new_password: newPassword,
        },
        schema: ChangePasswordResponseSchema,
        contextCode: "auth_change_password",
        onUnauthorized: () => {},
      });

      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      router.replace("/login?reason=password_changed");
      router.refresh();
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 401) {
          setFormError("Current password is incorrect.");
        } else if (err.status === 422) {
          setFormError(mapPasswordPolicyErrorCode(err.code, err.message));
        } else {
          setFormError("Unable to change password right now. Please try again.");
        }
      } else {
        setFormError("Unable to change password right now. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-lg space-y-6">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50 text-blue-700">
          <KeyRound className="h-5 w-5" aria-hidden="true" />
        </div>
        <div>
          <h1 className="text-xl font-bold text-slate-900">Change password</h1>
          <p className="text-sm text-slate-600">
            Updating your password will sign out your current session.
          </p>
        </div>
      </div>

      <Card>
        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {formError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{formError}</span>
            </div>
          )}

          <div className="space-y-1">
            <label htmlFor={currentId} className="block text-sm font-medium text-slate-900">
              Current password
              <span className="ml-1 text-rose-700" aria-hidden="true">
                *
              </span>
            </label>
            <div className="relative flex items-center">
              <input
                id={currentId}
                name="current_password"
                type={showCurrent ? "text" : "password"}
                autoComplete="current-password"
                required
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                disabled={submitting}
                className="block w-full min-h-10 rounded-md border border-slate-300 bg-white py-2 pr-11 pl-3 text-sm text-slate-900 disabled:bg-slate-100"
              />
              <button
                type="button"
                onClick={() => setShowCurrent((p) => !p)}
                aria-pressed={showCurrent}
                aria-label={showCurrent ? "Hide current password" : "Show current password"}
                className="absolute right-1.5 inline-flex h-8 w-8 items-center justify-center rounded text-slate-600 hover:bg-slate-100"
              >
                {showCurrent ? <EyeOff className="h-4 w-4" aria-hidden="true" /> : <Eye className="h-4 w-4" aria-hidden="true" />}
              </button>
            </div>
          </div>

          <div className="space-y-1">
            <label htmlFor={newId} className="block text-sm font-medium text-slate-900">
              New password
              <span className="ml-1 text-rose-700" aria-hidden="true">
                *
              </span>
            </label>
            <div className="relative flex items-center">
              <input
                id={newId}
                name="new_password"
                type={showNew ? "text" : "password"}
                autoComplete="new-password"
                required
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                disabled={submitting}
                className="block w-full min-h-10 rounded-md border border-slate-300 bg-white py-2 pr-11 pl-3 text-sm text-slate-900 disabled:bg-slate-100"
              />
              <button
                type="button"
                onClick={() => setShowNew((p) => !p)}
                aria-pressed={showNew}
                aria-label={showNew ? "Hide new password" : "Show new password"}
                className="absolute right-1.5 inline-flex h-8 w-8 items-center justify-center rounded text-slate-600 hover:bg-slate-100"
              >
                {showNew ? <EyeOff className="h-4 w-4" aria-hidden="true" /> : <Eye className="h-4 w-4" aria-hidden="true" />}
              </button>
            </div>
          </div>

          <ul aria-label="Password requirements" className="space-y-1.5 rounded-md border border-slate-200 bg-slate-50 p-3 text-xs">
            <li className="flex items-center gap-2 text-slate-800">
              {checks.lengthOk ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />
              ) : (
                <Circle className="h-4 w-4 text-slate-400" aria-hidden="true" />
              )}
              <span>
                {PASSWORD_MIN_LENGTH}–{PASSWORD_MAX_LENGTH} characters
              </span>
            </li>
            <li className="flex items-center gap-2 text-slate-800">
              {checks.hasUppercase ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />
              ) : (
                <Circle className="h-4 w-4 text-slate-400" aria-hidden="true" />
              )}
              <span>At least one uppercase letter (A–Z)</span>
            </li>
            <li className="flex items-center gap-2 text-slate-800">
              {checks.hasSpecial ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />
              ) : (
                <Circle className="h-4 w-4 text-slate-400" aria-hidden="true" />
              )}
              <span>At least one special character ({PASSWORD_SPECIAL_CHARS.slice(0, 12)}…)</span>
            </li>
          </ul>

          <div className="space-y-1">
            <label htmlFor={confirmId} className="block text-sm font-medium text-slate-900">
              Confirm new password
              <span className="ml-1 text-rose-700" aria-hidden="true">
                *
              </span>
            </label>
            <input
              id={confirmId}
              name="confirm_password"
              type="password"
              autoComplete="new-password"
              required
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              disabled={submitting}
              className="block w-full min-h-10 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 disabled:bg-slate-100"
            />
          </div>

          <Button
            type="submit"
            loading={submitting}
            loadingLabel="Updating password..."
            className="w-full"
          >
            Update password
          </Button>
        </form>
      </Card>
    </div>
  );
}
