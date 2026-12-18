import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";
import { Card } from "@/components/ui/DataDisplay";

export const dynamic = "force-dynamic";

export default async function AdminPage() {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && !isAdminRole(session.officer.role)) {
    redirect("/applications");
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Administration</h1>
        <p className="mt-1 text-sm text-slate-600">
          System administration &amp; audit chain verification controls.
        </p>
      </div>
      <Card
        title="Audit Verification &amp; Admin Tools — Coming in Day 22"
        description="Full audit-chain verification UI and administrative views will be implemented in Day 22."
      >
        <p className="text-sm text-slate-600">
          Per separation-of-duties policy rule R-1.4, administrator accounts cannot view or decide
          applicant underwriting workflows.
        </p>
      </Card>
    </div>
  );
}
