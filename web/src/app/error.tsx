"use client";

import { useEffect } from "react";
import Link from "next/link";
import { AlertTriangle } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";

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
      <Card>
        <div className="flex items-start gap-3">
          <AlertTriangle
            className="mt-0.5 h-5 w-5 shrink-0 text-[var(--danger-fg)]"
            aria-hidden="true"
          />
          <div>
            <h1 className="text-lg font-semibold text-primary">Something went wrong</h1>
            <p className="mt-1 text-sm text-muted">
              An unexpected error occurred while rendering this view. No sensitive details were
              exposed.
            </p>
            <div className="mt-4 flex flex-wrap gap-3">
              <Button onClick={reset}>Try again</Button>
              <Link
                href="/applications"
                className="inline-flex min-h-10 items-center rounded-md border border-border-strong bg-surface px-4 py-2 text-sm font-medium text-primary hover:bg-subtle"
              >
                Back to applications
              </Link>
            </div>
          </div>
        </div>
      </Card>
    </main>
  );
}
