import { ShieldAlert } from "lucide-react";
import { DEMO_BANNER_TEXT } from "@/lib/constants";

export function Banner() {
  return (
    <div
      role="region"
      aria-label="Demonstration disclaimer"
      className="border-b border-amber-300 bg-amber-50 text-amber-950 no-print"
    >
      <div className="mx-auto flex max-w-7xl items-center gap-2.5 px-4 py-2 text-xs font-medium sm:px-6 sm:text-sm">
        <ShieldAlert className="h-4 w-4 shrink-0 text-amber-800" aria-hidden="true" />
        <p>{DEMO_BANNER_TEXT}</p>
      </div>
    </div>
  );
}
