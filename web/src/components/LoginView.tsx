"use client";

import { useRef, useState, type FormEvent } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { FileCheck2, ShieldCheck, Sparkles } from "lucide-react";
import { sanitizeNextPath } from "@/lib/bff-security";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { usePublicConfig } from "@/lib/public-config";
import { BffSessionResponseSchema, MessageResponseSchema } from "@/lib/schemas";
import { RateLimitCountdown, useRateLimitCountdown } from "@/components/RateLimitCountdown";
import { ServerWakingProvider, useServerStatus } from "@/components/ServerWaking";
import { BrandWordmark } from "@/components/ui/BrandMark";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { Input, PasswordInput } from "@/components/ui/FormControls";
import { Alert } from "@/components/ui/Interactive";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

function LoginFooter() {
  const { health } = useServerStatus();
  return (
    <footer className="mt-6 text-center text-xs text-muted tabular-nums">
      {health
        ? `Policy ${health.policy_version} • Model ${health.model_version}`
        : "Checking API status..."}
    </footer>
  );
}

const VALUE_STATEMENTS = [
  {
    icon: ShieldCheck,
    title: "Human-in-the-loop",
    body: "AI risk signals are strictly advisory. Loan officers hold sole authority over final lending decisions.",
  },
  {
    icon: Sparkles,
    title: "Explainable",
    body: "Every credit assessment pairs calibrated model scores with TreeSHAP feature factors and cited policy rules.",
  },
  {
    icon: FileCheck2,
    title: "Audited",
    body: "All document checks, overrides, and dispositions are recorded in a tamper-evident SHA-256 audit chain.",
  },
];

function LoginFormInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const reason = searchParams.get("reason");
  const nextRaw = searchParams.get("next");
  const config = usePublicConfig();
  const demoHintText = config.demo_mode ? (config.demo_hint ?? "").trim() : "";

  const { triggerWaking, markReady } = useServerStatus();
  const emailInputRef = useRef<HTMLInputElement | null>(null);

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showForgot, setShowForgot] = useState(false);
  const [forgotEmail, setForgotEmail] = useState("");
  const [forgotSending, setForgotSending] = useState(false);
  const [forgotNotice, setForgotNotice] = useState<string | null>(null);
  const [forgotError, setForgotError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [lockoutSeconds, setLockoutSeconds] = useState(0);

  useRateLimitCountdown(lockoutSeconds, setLockoutSeconds);

  const focusEmailOnError = () => {
    emailInputRef.current?.focus();
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting || lockoutSeconds > 0) return;

    const cleanEmail = email.trim().toLowerCase();
    if (!cleanEmail || !password) {
      setFormError("Please enter both your email and password.");
      focusEmailOnError();
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      setFormError("Please enter a valid email address.");
      focusEmailOnError();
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
          focusEmailOnError();
        } else {
          setFormError("Unable to sign in right now. Please try again.");
          focusEmailOnError();
        }
      } else {
        setFormError("Unable to sign in right now. Please try again.");
        focusEmailOnError();
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main
      id="main-content"
      className="relative mx-auto flex min-h-[100dvh] w-full max-w-6xl flex-col justify-center p-4 sm:p-6"
    >
      <div className="mb-4 flex w-full justify-end">
        <ThemeToggle />
      </div>
      <div className="grid w-full items-stretch gap-6 lg:grid-cols-12 lg:gap-8">
        {/* Brand & Value Panel (desktop left; stacked cleanly above/compact on mobile) */}
        <section
          aria-label="About LendSense"
          className="flex flex-col justify-between space-y-6 rounded-2xl border border-border bg-surface/75 p-6 shadow-[var(--shadow-card)] sm:p-8 lg:col-span-6 lg:p-10"
        >
          <BrandWordmark subtitle="Underwriting Governance Portal" />
          <div className="space-y-2">
            <h1 className="text-3xl font-semibold tracking-tight text-primary sm:text-4xl">
              Credit underwriting built for human accountability
            </h1>
            <p className="text-sm leading-relaxed text-secondary">
              Sign in with your assigned underwriting or administrator account to review borrower
              applications, verify salary documentation, and record policy-backed decisions.
            </p>
          </div>

          <ul className="hidden space-y-4 sm:block">
            {VALUE_STATEMENTS.map((item) => {
              const Icon = item.icon;
              return (
                <li
                  key={item.title}
                  className="flex items-start gap-3 rounded-xl border border-border bg-surface p-3.5 shadow-xs"
                >
                  <span className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--info-bg)] text-[var(--info-fg)]">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <div>
                    <p className="text-sm font-semibold text-primary">{item.title}</p>
                    <p className="mt-0.5 text-xs leading-relaxed text-muted">{item.body}</p>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>

        {/* Sign-in Form Column */}
        <div className="mx-auto w-full max-w-md lg:col-span-6">
          {reason === "expired" && (
            <div className="mb-4">
              <Alert tone="warning">
                Your session has expired or been signed out. Please sign in again.
              </Alert>
            </div>
          )}
          {reason === "password_changed" && (
            <div className="mb-4">
              <Alert tone="success">
                Your password has been updated. Please sign in with your new password.
              </Alert>
            </div>
          )}

          {config.demo_mode && demoHintText && (
            <div className="mb-4">
              <Alert tone="info" title="Demo environment">
                <span className="text-xs">{demoHintText}</span>
              </Alert>
            </div>
          )}

          <Card title="Sign in" description="Use your LendSense staff email and password.">
            <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
              {lockoutSeconds > 0 && (
                <RateLimitCountdown
                  secondsRemaining={lockoutSeconds}
                  message="Too many login attempts or temporary lockout active."
                />
              )}

              {formError && <Alert tone="danger">{formError}</Alert>}

              <Input
                ref={emailInputRef}
                label="Email"
                name="email"
                type="email"
                autoComplete="username"
                autoFocus
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                disabled={submitting}
              />

              <PasswordInput
                label="Password"
                name="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                disabled={submitting}
              />

              <Button
                type="submit"
                size="lg"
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
                  className="text-xs font-medium text-accent hover:underline cursor-pointer"
                >
                  Forgot password?
                </button>
              </div>
            </form>

            {showForgot && (
              <div className="mt-4 space-y-3 border-t border-border pt-4">
                <p className="text-xs font-semibold text-primary">
                  Request a password reset link
                </p>
                {forgotNotice && <Alert tone="success">{forgotNotice}</Alert>}
                {forgotError && <Alert tone="danger">{forgotError}</Alert>}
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
                              : "Unable to submit password reset request."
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
        </div>
      </div>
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
