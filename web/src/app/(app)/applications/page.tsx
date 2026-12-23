import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";
import { ApplicationsListView } from "@/components/ApplicationsListView";

export const dynamic = "force-dynamic";

export default async function ApplicationsPage() {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && isAdminRole(session.officer.role)) {
    redirect("/admin");
  }
  return (
    <ApplicationsListView
      officerRole={session.state === "authenticated" ? session.officer.role : "officer"}
    />
  );
}
