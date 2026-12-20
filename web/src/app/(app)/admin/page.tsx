import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";
import { AdminAuditView } from "@/components/AdminAuditView";

export const dynamic = "force-dynamic";

export default async function AdminPage() {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && !isAdminRole(session.officer.role)) {
    redirect("/applications");
  }

  return <AdminAuditView />;
}
