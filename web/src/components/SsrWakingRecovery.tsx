"use client";

import { useRouter } from "next/navigation";
import { ServerWakingProvider } from "@/components/ServerWaking";
import { Spinner } from "@/components/ui/DataDisplay";

export function SsrWakingRecovery() {
  const router = useRouter();
  return (
    <div className="min-h-screen bg-slate-50 py-10">
      <ServerWakingProvider checkOnMount={true} onRecovered={() => router.refresh()}>
        <main id="main-content" className="mx-auto max-w-xl px-4 py-6 text-center">
          <Spinner label="Connecting to the underwriting backend..." />
        </main>
      </ServerWakingProvider>
    </div>
  );
}
