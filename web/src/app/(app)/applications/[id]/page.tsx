import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";

export const dynamic = "force-dynamic";

export default async function ApplicationDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ tab?: string }>;
}) {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && isAdminRole(session.officer.role)) {
    redirect("/admin");
  }

  const [{ id }, query] = await Promise.all([params, searchParams]);
  const officerRole = session.state === "authenticated" ? session.officer.role : "officer";
  const officerId = session.state === "authenticated" ? session.officer.officer_id : "";

  return (
    <ApplicationDetailView
      applicationId={id}
      officerId={officerId}
      officerRole={officerRole}
      initialTab={query.tab ?? "summary"}
    />
  );
}
