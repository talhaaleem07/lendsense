"use client";

import { useEffect } from "react";
import Link from "next/link";
import { AlertTriangle } from "lucide-react";
import { Button } from "@/components/ui/Button";

export default function AppError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("[lendsense-ui] page_error_boundary");
    void error;
  }, [error]);

  return (
    <main id="main-content" className="mx-auto max-w-xl px-4 py-16">
      <div className="rounded-lg border border-rose-200 bg-white p-6 shadow-xs">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
          <div>
            <h1 className="text-lg font-semibold text-slate-900">Something went wrong</h1>
            <p className="mt-1 text-sm text-slate-600">
              An unexpected error occurred while rendering this view. No sensitive details were
              exposed.
            </p>
            <div className="mt-4 flex flex-wrap gap-3">
              <Button onClick={reset}>Try again</Button>
              <Link
                href="/applications"
                className="inline-flex min-h-10 items-center rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50"
              >
                Back to applications
              </Link>
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
