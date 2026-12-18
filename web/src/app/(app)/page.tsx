import { redirect } from "next/navigation";
import { isAdminRole } from "@/lib/constants";
import { getServerSessionContext } from "@/lib/server-session";

export const dynamic = "force-dynamic";

export default async function AppIndexPage() {
  const session = await getServerSessionContext();
  if (session.state === "authenticated" && isAdminRole(session.officer.role)) {
    redirect("/admin");
  }
  redirect("/applications");
}
