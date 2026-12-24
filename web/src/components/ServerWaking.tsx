"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { AlertCircle, RefreshCw, Server } from "lucide-react";
import { bffRequest, isServerUnavailableError } from "@/lib/client-api";
import { HealthResponseSchema, type HealthResponse } from "@/lib/schemas";
import { Button } from "@/components/ui/Button";

export type ServerPhase = "unknown" | "ready" | "waking" | "failed";

const DEFAULT_MAX_WAIT_MS = 150_000;
const BACKOFF_SCHEDULE_MS = [2_000, 4_000, 6_000, 8_000, 10_000];

interface ServerStatusContextValue {
  phase: ServerPhase;
  health: HealthResponse | null;
  probeHealth: () => Promise<boolean>;
  triggerWaking: () => void;
  markReady: () => void;
}

const ServerStatusContext = createContext<ServerStatusContextValue>({
  phase: "unknown",
  health: null,
  probeHealth: async () => true,
  triggerWaking: () => {},
  markReady: () => {},
});

export function useServerStatus() {
  return useContext(ServerStatusContext);
}

export function ServerWakingPanel({
  phase,
  attempt,
  onRetry,
}: {
  phase: ServerPhase;
  attempt: number;
  onRetry: () => void;
}) {
  if (phase !== "waking" && phase !== "failed") {
    return null;
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="mx-auto mt-4 mb-2 w-full max-w-7xl px-4 sm:px-6"
    >
      {phase === "waking" ? (
        <div className="flex flex-col gap-3 rounded-lg border border-[var(--info-border)] bg-[var(--info-bg)] p-4 text-[var(--info-fg)] sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3">
            <Server
              className="mt-0.5 h-5 w-5 shrink-0 animate-pulse"
              aria-hidden="true"
            />
            <div>
              <p className="text-sm font-semibold">
                The demo server is waking up and may take up to two minutes on the free tier
              </p>
              <p className="mt-0.5 text-xs opacity-90">
                Free-tier API hosts sleep after idle periods. Retrying automatically (attempt{" "}
                {Math.max(1, attempt)})...
              </p>
            </div>
          </div>
          <Button variant="secondary" onClick={onRetry} className="shrink-0">
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Check now
          </Button>
        </div>
      ) : (
        <div className="flex flex-col gap-3 rounded-lg border border-[var(--danger-border)] bg-[var(--danger-bg)] p-4 text-[var(--danger-fg)] sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3">
            <AlertCircle
              className="mt-0.5 h-5 w-5 shrink-0"
              aria-hidden="true"
            />
            <div>
              <p className="text-sm font-semibold">
                The underwriting API could not be reached
              </p>
              <p className="mt-0.5 text-xs opacity-90">
                Automatic warm-up timed out after waiting for the server to start. Verify the API
                service is running and try again.
              </p>
            </div>
          </div>
          <Button variant="primary" onClick={onRetry} className="shrink-0">
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry connection
          </Button>
        </div>
      )}
    </div>
  );
}

export function ServerWakingProvider({
  children,
  maxWaitMs = DEFAULT_MAX_WAIT_MS,
  checkOnMount = false,
  onRecovered,
}: {
  children: ReactNode;
  maxWaitMs?: number;
  checkOnMount?: boolean;
  onRecovered?: () => void;
}) {
  const [phase, setPhase] = useState<ServerPhase>("unknown");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [attempt, setAttempt] = useState(0);

  const wakingStartedAtRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);
  const onRecoveredRef = useRef(onRecovered);

  const clearScheduled = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const runProbeRef = useRef<((attemptIdx: number) => Promise<boolean>) | null>(null);

  const scheduleNext = useCallback(
    (nextAttempt: number) => {
      clearScheduled();
      const started = wakingStartedAtRef.current ?? Date.now();
      const elapsed = Date.now() - started;
      if (elapsed >= maxWaitMs) {
        setPhase("failed");
        return;
      }
      const idx = Math.min(nextAttempt - 1, BACKOFF_SCHEDULE_MS.length - 1);
      const delay = Math.min(
        BACKOFF_SCHEDULE_MS[Math.max(0, idx)] ?? 10_000,
        Math.max(100, maxWaitMs - elapsed)
      );
      timerRef.current = window.setTimeout(() => {
        if (mountedRef.current && runProbeRef.current) {
          void runProbeRef.current(nextAttempt);
        }
      }, delay);
    },
    [clearScheduled, maxWaitMs]
  );

  const runProbe = useCallback(
    async (attemptIdx = 0): Promise<boolean> => {
      clearScheduled();
      try {
        const res = await bffRequest("/api/bff/health", {
          method: "GET",
          schema: HealthResponseSchema,
          contextCode: "health",
        });
        if (!mountedRef.current) return false;
        const wasWaking = wakingStartedAtRef.current !== null;
        wakingStartedAtRef.current = null;
        setHealth(res.data);
        setAttempt(0);
        setPhase("ready");
        if (wasWaking) {
          onRecoveredRef.current?.();
        }
        return true;
      } catch (err: unknown) {
        if (!mountedRef.current) return false;
        if (!isServerUnavailableError(err)) {
          return false;
        }
        if (wakingStartedAtRef.current === null) {
          wakingStartedAtRef.current = Date.now();
        }
        const elapsed = Date.now() - wakingStartedAtRef.current;
        if (elapsed >= maxWaitMs) {
          setPhase("failed");
          return false;
        }
        const nextAttempt = attemptIdx + 1;
        setAttempt(nextAttempt);
        setPhase("waking");
        scheduleNext(nextAttempt);
        return false;
      }
    },
    [clearScheduled, maxWaitMs, scheduleNext]
  );

  const triggerWaking = useCallback(() => {
    setPhase((prev) => {
      if (prev === "waking") return prev;
      wakingStartedAtRef.current = Date.now();
      setAttempt(1);
      scheduleNext(1);
      return "waking";
    });
  }, [scheduleNext]);

  const markReady = useCallback(() => {
    clearScheduled();
    wakingStartedAtRef.current = null;
    setAttempt(0);
    setPhase("ready");
  }, [clearScheduled]);

  const manualRetry = useCallback(() => {
    wakingStartedAtRef.current = Date.now();
    setAttempt(1);
    setPhase("waking");
    void runProbe(1);
  }, [runProbe]);

  useEffect(() => {
    onRecoveredRef.current = onRecovered;
    runProbeRef.current = runProbe;
  }, [onRecovered, runProbe]);

  useEffect(() => {
    mountedRef.current = true;
    let active = true;
    if (checkOnMount) {
      void Promise.resolve().then(() => {
        if (active && mountedRef.current) {
          void runProbe(0);
        }
      });
    }
    return () => {
      active = false;
      mountedRef.current = false;
      clearScheduled();
    };
  }, [checkOnMount, clearScheduled, runProbe]);

  return (
    <ServerStatusContext.Provider
      value={{ phase, health, probeHealth: () => runProbe(0), triggerWaking, markReady }}
    >
      <ServerWakingPanel phase={phase} attempt={attempt} onRetry={manualRetry} />
      {children}
    </ServerStatusContext.Provider>
  );
}
