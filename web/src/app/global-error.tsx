"use client";

import { useEffect } from "react";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("[lendsense-ui] global_error_boundary");
    void error;
  }, [error]);

  return (
    <html lang="en">
      <body className="min-h-screen bg-canvas p-6 text-primary">
        <main id="main-content" className="mx-auto max-w-xl rounded-xl border border-[var(--danger-border)] bg-surface p-6 shadow-[var(--shadow-card)]">
          <h1 className="text-lg font-semibold">Application Error</h1>
          <p className="mt-2 text-sm text-muted">
            The portal encountered an unexpected rendering error. Please reload and try again.
          </p>
          <button
            type="button"
            onClick={reset}
            className="mt-4 rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover cursor-pointer"
          >
            Reload view
          </button>
        </main>
      </body>
    </html>
  );
}
