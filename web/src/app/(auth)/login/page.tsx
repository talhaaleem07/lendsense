import { Suspense } from "react";
import { LoginView } from "@/components/LoginView";
import { Spinner } from "@/components/ui/DataDisplay";

export const dynamic = "force-dynamic";

export default function LoginPage() {
  return (
    <Suspense
      fallback={
        <main id="main-content" className="mx-auto flex max-w-md justify-center px-4 py-16">
          <Spinner label="Loading sign-in form..." />
        </main>
      }
    >
      <LoginView />
    </Suspense>
  );
}
