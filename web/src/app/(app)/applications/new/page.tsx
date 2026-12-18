import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";
import { NewApplicationView } from "@/components/NewApplicationView";

export const dynamic = "force-dynamic";

export default async function NewApplicationPage() {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && isAdminRole(session.officer.role)) {
    redirect("/admin");
  }
  return <NewApplicationView />;
}
