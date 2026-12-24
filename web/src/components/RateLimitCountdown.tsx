"use client";

import { useEffect } from "react";
import { Clock } from "lucide-react";

export function useRateLimitCountdown(
  remainingSeconds: number,
  onTick: (nextSeconds: number) => void
) {
  useEffect(() => {
    if (remainingSeconds <= 0) return;
    const id = window.setTimeout(() => {
      onTick(Math.max(0, remainingSeconds - 1));
    }, 1000);
    return () => window.clearTimeout(id);
  }, [remainingSeconds, onTick]);
}

export function RateLimitCountdown({
  secondsRemaining,
  message = "Too many requests. Please wait before retrying.",
}: {
  secondsRemaining: number;
  message?: string;
}) {
  if (secondsRemaining <= 0) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-start gap-2.5 rounded-md border border-[var(--warning-border)] bg-[var(--warning-bg)] px-3.5 py-2.5 text-sm text-[var(--warning-fg)]"
    >
      <Clock className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <div>
        <p className="font-medium">{message}</p>
        <p className="mt-0.5 text-xs tabular-nums">
          You can try again in {secondsRemaining} second{secondsRemaining === 1 ? "" : "s"}.
        </p>
      </div>
    </div>
  );
}
