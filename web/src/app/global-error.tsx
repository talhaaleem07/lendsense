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
      <body className="min-h-screen bg-slate-50 p-6 text-slate-900">
        <main id="main-content" className="mx-auto max-w-xl rounded-lg border border-rose-200 bg-white p-6">
          <h1 className="text-lg font-semibold">Application Error</h1>
          <p className="mt-2 text-sm text-slate-600">
            The portal encountered an unexpected rendering error. Please reload and try again.
          </p>
          <button
            type="button"
            onClick={reset}
            className="mt-4 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
          >
            Reload view
          </button>
        </main>
      </body>
    </html>
  );
}
