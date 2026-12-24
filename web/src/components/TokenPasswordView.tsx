"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { BffClientError, bffRequest } from "@/lib/client-api";
import { isPasswordPolicySatisfied, mapPasswordPolicyErrorCode } from "@/lib/password-policy";
import { MessageResponseSchema } from "@/lib/schemas";
import { PasswordPolicyChecklist } from "@/components/PasswordPolicyChecklist";
import { BrandWordmark } from "@/components/ui/BrandMark";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { PasswordInput } from "@/components/ui/FormControls";
import { Alert } from "@/components/ui/Interactive";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

export function TokenPasswordView({
  mode,
  initialToken,
}: {
  mode: "invite" | "reset";
  initialToken?: string;
}) {
  const [token] = useState(() => {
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
        if (err.code === "rate_limited") {
          setError("Too many attempts. Please wait a moment and try again.");
        } else {
          setError(mapPasswordPolicyErrorCode(err.code, err.message));
        }
      } else {
        setError("Network error while submitting request.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main
      id="main-content"
      className="mx-auto flex min-h-[100dvh] w-full max-w-md flex-col justify-center p-4 sm:p-6"
    >
      <div className="mb-4 flex justify-end">
        <ThemeToggle />
      </div>
      <div className="mb-6 flex flex-col items-center text-center">
        <BrandWordmark subtitle="Officer Portal" />
        <h1 className="mt-4 text-2xl font-semibold tracking-tight text-primary">{title}</h1>
        <p className="mt-1 text-sm text-muted">
          {isInvite
            ? "Choose a password to activate your staff account."
            : "Choose a new password for your staff account."}
        </p>
      </div>

      <Card>
        {successMsg ? (
          <div className="space-y-4">
            <Alert tone="success">{successMsg}</Alert>
            <Link
              href="/login"
              className="inline-flex min-h-10 w-full items-center justify-center rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover"
            >
              Proceed to sign in
            </Link>
          </div>
        ) : (
          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
            {error && <Alert tone="danger">{error}</Alert>}

            {!token && (
              <Alert tone="warning">
                No token detected in the link. Open the full link from your invitation or reset
                email.
              </Alert>
            )}

            <PasswordInput
              label="New password"
              name="new_password"
              autoComplete="new-password"
              required
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              disabled={submitting}
            />

            <PasswordPolicyChecklist password={newPassword} />

            <PasswordInput
              label="Confirm new password"
              name="confirm_password"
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
              size="lg"
              loading={submitting}
              loadingLabel="Saving..."
              disabled={!canSubmit}
              className="w-full"
            >
              {isInvite ? "Activate account" : "Reset password"}
            </Button>

            <p className="text-center text-xs text-muted">
              <Link href="/login" className="text-accent hover:underline">
                Back to sign in
              </Link>
            </p>
          </form>
        )}
      </Card>
    </main>
  );
}
