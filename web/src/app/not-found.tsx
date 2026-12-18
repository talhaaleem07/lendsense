import Link from "next/link";

export default function NotFound() {
  return (
    <main id="main-content" className="mx-auto max-w-xl px-4 py-16">
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-xs">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">404</p>
        <h1 className="mt-1 text-xl font-bold text-slate-900">Page not found</h1>
        <p className="mt-2 text-sm text-slate-600">
          The requested underwriting page or record does not exist.
        </p>
        <div className="mt-5">
          <Link
            href="/applications"
            className="inline-flex min-h-10 items-center rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
          >
            Return to portal
          </Link>
        </div>
      </div>
    </main>
  );
}
