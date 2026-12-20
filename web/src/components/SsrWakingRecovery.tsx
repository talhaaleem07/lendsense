"use client";

import { useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { ServerWakingProvider, useServerStatus } from "@/components/ServerWaking";
import { Spinner } from "@/components/ui/DataDisplay";

function SsrRecoveryProbe({ onReady }: { onReady: () => void }) {
  const { probeHealth } = useServerStatus();
  const onReadyRef = useRef(onReady);
  const triggeredRef = useRef(false);

  useEffect(() => {
    onReadyRef.current = onReady;
  }, [onReady]);

  useEffect(() => {
    let active = true;
    void probeHealth().then((ok) => {
      if (active && ok && !triggeredRef.current) {
        triggeredRef.current = true;
        onReadyRef.current();
      }
    });
    return () => {
      active = false;
    };
  }, [probeHealth]);

  return null;
}

export function SsrWakingRecovery() {
  const router = useRouter();
  return (
    <div className="min-h-screen bg-slate-50 py-10">
      <ServerWakingProvider checkOnMount={false} onRecovered={() => router.refresh()}>
        <SsrRecoveryProbe onReady={() => router.refresh()} />
        <main id="main-content" className="mx-auto max-w-xl px-4 py-6 text-center">
          <Spinner label="Connecting to the underwriting backend..." />
        </main>
      </ServerWakingProvider>
    </div>
  );
}
