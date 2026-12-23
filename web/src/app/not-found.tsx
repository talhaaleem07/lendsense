import Link from "next/link";
import { Card } from "@/components/ui/DataDisplay";

export default function NotFound() {
  return (
    <main id="main-content" className="mx-auto max-w-xl px-4 py-16">
      <Card>
        <p className="text-xs font-semibold uppercase tracking-wider text-muted">404</p>
        <h1 className="mt-1 text-xl font-bold text-primary">Page not found</h1>
        <p className="mt-2 text-sm text-muted">
          The requested underwriting page or record does not exist.
        </p>
        <div className="mt-5">
          <Link
            href="/applications"
            className="inline-flex min-h-10 items-center rounded-md bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-hover"
          >
            Return to portal
          </Link>
        </div>
      </Card>
    </main>
  );
}
