"use client";

import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { bffRequest, BffClientError } from "@/lib/client-api";
import { isPasswordPolicySatisfied, mapPasswordPolicyErrorCode } from "@/lib/password-policy";
import { ChangePasswordResponseSchema } from "@/lib/schemas";
import { PasswordPolicyChecklist } from "@/components/PasswordPolicyChecklist";
import { Button } from "@/components/ui/Button";
import { Breadcrumbs, Card, PageHeader } from "@/components/ui/DataDisplay";
import { PasswordInput } from "@/components/ui/FormControls";
import { Alert } from "@/components/ui/Interactive";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

export function ChangePasswordView() {
  const router = useRouter();
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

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
          setFormError("Current password is incorrect or your session expired.");
        } else {
          setFormError(mapPasswordPolicyErrorCode(err.code, err.message));
        }
      } else {
        setFormError("Unable to update password right now. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-lg">
      <div className="mb-2 flex items-center justify-between gap-3">
        <Breadcrumbs
          items={[
            { label: "Portal", href: "/applications" },
            { label: "Account & Password" },
          ]}
        />
        <ThemeToggle />
      </div>
      <PageHeader
        title="Change password"
        subtitle="Update your password. After changing it, you will be signed out to log in again."
      />

      <Card>
        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
          {formError && <Alert tone="danger">{formError}</Alert>}

          <PasswordInput
            label="Current password"
            name="current_password"
            autoComplete="current-password"
            required
            value={currentPassword}
            onChange={(e) => setCurrentPassword(e.target.value)}
            disabled={submitting}
          />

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
              confirmPassword.length > 0 && !matchesConfirm
                ? "Passwords do not match."
                : undefined
            }
          />

          <Button
            type="submit"
            size="lg"
            loading={submitting}
            loadingLabel="Updating..."
            className="w-full"
          >
            Update password
          </Button>
        </form>
      </Card>
    </div>
  );
}
