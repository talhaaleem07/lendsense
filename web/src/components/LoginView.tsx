"use client";

import { useId, useState, type FormEvent } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { AlertCircle, Eye, EyeOff, Lock } from "lucide-react";
import { sanitizeNextPath } from "@/lib/bff-security";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { BffSessionResponseSchema, MessageResponseSchema } from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { ServerWakingProvider, useServerStatus } from "@/components/ServerWaking";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { Input } from "@/components/ui/FormControls";

function LoginFooter() {
  const { health } = useServerStatus();
  return (
    <footer className="mt-6 text-center text-xs text-slate-600 tabular-nums">
      {health
        ? `Policy ${health.policy_version} • Model ${health.model_version}`
        : "Checking API status..."}
    </footer>
  );
}

function LoginFormInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const reason = searchParams.get("reason");
  const nextRaw = searchParams.get("next");

  const { triggerWaking, markReady } = useServerStatus();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showForgot, setShowForgot] = useState(false);
  const [forgotEmail, setForgotEmail] = useState("");
  const [forgotSending, setForgotSending] = useState(false);
  const [forgotNotice, setForgotNotice] = useState<string | null>(null);
  const [forgotError, setForgotError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [lockoutSeconds, setLockoutSeconds] = useState(0);

  const passwordInputId = useId();
  const passwordErrorId = useId();

  useRateLimitCountdown(lockoutSeconds, setLockoutSeconds);

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting || lockoutSeconds > 0) return;

    const cleanEmail = email.trim().toLowerCase();
    if (!cleanEmail || !password) {
      setFormError("Please enter both your email and password.");
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      setFormError("Please enter a valid email address.");
      return;
    }

    setSubmitting(true);
    setFormError(null);

    try {
      const res = await bffRequest("/api/auth/login", {
        method: "POST",
        body: { email: cleanEmail, password },
        schema: BffSessionResponseSchema,
        contextCode: "auth_login",
        onUnauthorized: () => {},
        onServerWaking: triggerWaking,
      });

      markReady();
      setPassword("");
      const defaultDest = res.data.role === "admin" ? "/admin" : "/applications";
      const safeNext = sanitizeNextPath(nextRaw);
      const target =
        nextRaw && safeNext !== "/applications"
          ? safeNext
          : res.data.role === "admin"
          ? "/admin"
          : defaultDest;
      router.replace(target);
      router.refresh();
    } catch (err: unknown) {
      if (err instanceof BffClientError) {
        if (err.status === 429) {
          setLockoutSeconds(err.retryAfterSeconds ?? 60);
          setFormError(null);
        } else if (isServerUnavailableError(err)) {
          triggerWaking();
          setFormError("The backend server is waking up. Please wait a moment and retry.");
        } else if (err.status === 401 || err.status === 422) {
          setFormError("Invalid email or password.");
        } else {
          setFormError("Unable to sign in right now. Please try again.");
        }
      } else {
        setFormError("Unable to sign in right now. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main id="main-content" className="mx-auto flex w-full max-w-md flex-col px-4 py-12">
      <div className="mb-6 text-center">
        <div className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-lg bg-blue-700 text-white">
          <Lock className="h-5 w-5" aria-hidden="true" />
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          LendSense Officer Portal
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Sign in with your assigned underwriting or administrator account.
        </p>
      </div>

      {reason === "expired" && (
        <div
          role="status"
          className="mb-4 rounded-md border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-sm text-amber-950"
        >
          Your session has expired or been signed out. Please sign in again.
        </div>
      )}
      {reason === "password_changed" && (
        <div
          role="status"
          className="mb-4 rounded-md border border-emerald-300 bg-emerald-50 px-3.5 py-2.5 text-sm text-emerald-950"
        >
          Password updated. Please sign in with your new password.
        </div>
      )}

      <Card>
        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {lockoutSeconds > 0 && (
            <RateLimitCountdown
              secondsRemaining={lockoutSeconds}
              message="Too many login attempts or temporary lockout active."
            />
          )}

          {formError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{formError}</span>
            </div>
          )}

          <Input
            label="Email"
            name="email"
            type="email"
            autoComplete="username"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            disabled={submitting}
          />

          <div className="space-y-1">
            <label htmlFor={passwordInputId} className="block text-sm font-medium text-slate-900">
              Password
              <span className="ml-1 text-rose-700" aria-hidden="true">
                *
              </span>
            </label>
            <div className="relative flex items-center">
              <input
                id={passwordInputId}
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                disabled={submitting}
                aria-invalid={formError ? true : undefined}
                aria-describedby={formError ? passwordErrorId : undefined}
                className="block w-full min-h-10 rounded-md border border-slate-300 bg-white py-2 pr-11 pl-3 text-sm text-slate-900 placeholder:text-slate-400 disabled:bg-slate-100"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-pressed={showPassword}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute right-1.5 inline-flex h-8 w-8 items-center justify-center rounded text-slate-600 hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
              >
                {showPassword ? (
                  <EyeOff className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Eye className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </div>
            {formError && (
              <span id={passwordErrorId} className="sr-only">
                {formError}
              </span>
            )}
          </div>

          <Button
            type="submit"
            loading={submitting}
            loadingLabel="Signing in..."
            disabled={lockoutSeconds > 0}
            className="w-full"
          >
            Sign in
          </Button>

          <div className="pt-1 text-center">
            <button
              type="button"
              onClick={() => {
                setShowForgot((v) => !v);
                setForgotNotice(null);
                setForgotError(null);
                if (!forgotEmail && email) setForgotEmail(email);
              }}
              className="text-xs font-medium text-blue-700 hover:underline cursor-pointer"
            >
              Forgot password?
            </button>
          </div>
        </form>

        {showForgot && (
          <div className="mt-4 border-t border-slate-200 pt-4 space-y-3">
            <p className="text-xs font-medium text-slate-800">
              Request a password reset link
            </p>
            {forgotNotice && (
              <p
                role="status"
                className="rounded-md border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs text-emerald-950"
              >
                {forgotNotice}
              </p>
            )}
            {forgotError && (
              <p
                role="alert"
                className="rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-900"
              >
                {forgotError}
              </p>
            )}
            <div className="flex flex-col gap-2">
              <Input
                label="Account email"
                name="forgot_email"
                type="email"
                autoComplete="email"
                value={forgotEmail}
                onChange={(e) => setForgotEmail(e.target.value)}
                disabled={forgotSending}
              />
              <Button
                type="button"
                variant="secondary"
                loading={forgotSending}
                loadingLabel="Sending..."
                onClick={() => {
                  const trimmed = forgotEmail.trim();
                  if (!trimmed || !trimmed.includes("@")) {
                    setForgotError("Enter a valid email address.");
                    return;
                  }
                  setForgotError(null);
                  setForgotNotice(null);
                  setForgotSending(true);
                  void bffRequest("/api/bff/auth/forgot-password", {
                    method: "POST",
                    body: { email: trimmed },
                    schema: MessageResponseSchema,
                    contextCode: "forgot_password",
                    onUnauthorized: () => {},
                  })
                    .then((r) => setForgotNotice(r.data.message))
                    .catch((err) => {
                      setForgotError(
                        err instanceof BffClientError
                          ? err.message
                          : "Unable to submit password reset request.",
                      );
                    })
                    .finally(() => setForgotSending(false));
                }}
              >
                Send reset link
              </Button>
            </div>
          </div>
        )}
      </Card>

      <LoginFooter />
    </main>
  );
}

export function LoginView({ maxWaitMs }: { maxWaitMs?: number } = {}) {
  return (
    <ServerWakingProvider checkOnMount={true} maxWaitMs={maxWaitMs}>
      <LoginFormInner />
    </ServerWakingProvider>
  );
}
