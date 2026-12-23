"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2 } from "lucide-react";
import { BffClientError, bffRequest } from "@/lib/client-api";
import {
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  PASSWORD_SPECIAL_CHARS,
  evaluatePasswordPolicy,
  isPasswordPolicySatisfied,
  mapPasswordPolicyErrorCode,
} from "@/lib/password-policy";
import { MessageResponseSchema } from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { Input } from "@/components/ui/FormControls";

function mapServerError(code: string, message: string): string {
  switch (code) {
    case "too_short":
    case "too_long":
    case "missing_uppercase":
    case "missing_special":
    case "common_password":
      return message;
    case "rate_limited":
      return "Too many attempts. Please wait a moment and try again.";
    default:
      return message || "Unable to complete request. The link may be invalid or expired.";
  }
}

export function TokenPasswordView({
  mode,
  initialToken,
}: {
  mode: "invite" | "reset";
  initialToken?: string;
}) {
  const [token, setToken] = useState(() => {
    if (initialToken) return initialToken;
    if (typeof window === "undefined") return "";
    return new URLSearchParams(window.location.search).get("token") ?? "";
  });
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    if (params.get("token")) {
      window.history.replaceState(null, "", window.location.pathname);
    }
  }, []);

  const policyCheck = evaluatePasswordPolicy(newPassword);
  const policyValid = isPasswordPolicySatisfied(newPassword);
  const passwordsMatch = newPassword.length > 0 && newPassword === confirmPassword;
  const canSubmit =
    token.trim().length > 0 && policyValid && passwordsMatch && !submitting;

  const isInvite = mode === "invite";
  const title = isInvite ? "Activate your LendSense account" : "Reset your password";
  const endpoint = isInvite ? "/api/bff/auth/accept-invite" : "/api/bff/auth/reset-password";

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError(null);
    if (!token.trim()) {
      setError("Missing token. Please open the full link from your email.");
      return;
    }
    if (!policyValid) {
      setError("New password does not meet all policy requirements.");
      return;
    }
    if (!passwordsMatch) {
      setError("Passwords do not match.");
      return;
    }

    setSubmitting(true);
    try {
      const res = await bffRequest(endpoint, {
        method: "POST",
        body: { token: token.trim(), new_password: newPassword },
        schema: MessageResponseSchema,
        contextCode: isInvite ? "accept_invite" : "reset_password",
        onUnauthorized: () => {},
      });
      setSuccessMsg(res.data.message);
      setNewPassword("");
      setConfirmPassword("");
    } catch (err) {
      if (err instanceof BffClientError) {
        setError(mapPasswordPolicyErrorCode(err.code, mapServerError(err.code, err.message)));
      } else {
        setError("Network error while submitting request.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-md flex-col justify-center px-4 py-8">
      <div className="mb-6 text-center">
        <p className="text-xs font-semibold uppercase tracking-wide text-blue-800">LendSense</p>
        <h1 className="mt-1 text-2xl font-bold text-slate-900">{title}</h1>
        <p className="mt-1 text-sm text-slate-600">
          {isInvite
            ? "Choose a password to activate your staff account."
            : "Choose a new password for your staff account."}
        </p>
      </div>

      <Card>
        {successMsg ? (
          <div className="space-y-4">
            <div
              role="status"
              className="flex items-start gap-2 rounded-md border border-emerald-300 bg-emerald-50 px-3 py-2.5 text-sm text-emerald-950"
            >
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
              <span>{successMsg}</span>
            </div>
            <Link
              href="/login"
              className="inline-flex min-h-10 w-full items-center justify-center rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
            >
              Proceed to sign in
            </Link>
          </div>
        ) : (
          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            {error && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-900"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                <span>{error}</span>
              </div>
            )}

            {!token && (
              <p className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
                No token detected in the link. Open the full link from your invitation or reset email.
              </p>
            )}

            <Input
              label="New password"
              name="new_password"
              type="password"
              autoComplete="new-password"
              required
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              disabled={submitting}
            />

            <div className="rounded-md border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
              <p className="font-semibold text-slate-900">Password requirements</p>
              <ul className="mt-1.5 space-y-1">
                {[
                  {
                    key: "len",
                    ok: policyCheck.lengthOk,
                    label: `${PASSWORD_MIN_LENGTH}–${PASSWORD_MAX_LENGTH} characters`,
                  },
                  {
                    key: "upper",
                    ok: policyCheck.hasUppercase,
                    label: "At least one uppercase letter (A-Z)",
                  },
                  {
                    key: "special",
                    ok: policyCheck.hasSpecial,
                    label: "At least one special character",
                  },
                ].map((req) => (
                  <li
                    key={req.key}
                    className={req.ok ? "text-emerald-800" : "text-slate-600"}
                  >
                    {req.ok ? "✓ " : "○ "}
                    {req.label}
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-[11px] text-slate-500">
                Allowed special characters: <code>{PASSWORD_SPECIAL_CHARS}</code>
              </p>
            </div>

            <Input
              label="Confirm new password"
              name="confirm_password"
              type="password"
              autoComplete="new-password"
              required
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              disabled={submitting}
              error={
                confirmPassword.length > 0 && !passwordsMatch
                  ? "Passwords do not match."
                  : undefined
              }
            />

            <Button
              type="submit"
              loading={submitting}
              loadingLabel="Saving..."
              disabled={!canSubmit}
              className="w-full"
            >
              {isInvite ? "Activate account" : "Reset password"}
            </Button>

            <p className="text-center text-xs text-slate-600">
              <Link href="/login" className="text-blue-700 hover:underline">
                Back to sign in
              </Link>
            </p>
          </form>
        )}
      </Card>
    </main>
  );
}
