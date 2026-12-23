"use client";

import { ShieldAlert } from "lucide-react";
import { DEMO_BANNER_TEXT, PRODUCTION_BANNER_TEXT } from "@/lib/constants";
import { usePublicConfig } from "@/lib/public-config";
import type { PublicConfig } from "@/lib/schemas";

export function Banner({ configOverride }: { configOverride?: PublicConfig } = {}) {
  const config = usePublicConfig(configOverride);
  const isDemo = config.deployment_mode === "demo";

  return (
    <div
      role="region"
      aria-label={isDemo ? "Demonstration disclaimer" : "Advisory disclaimer"}
      className={
        isDemo
          ? "border-b border-amber-300 bg-amber-50 text-amber-950 no-print"
          : "border-b border-blue-200 bg-blue-50 text-blue-950 no-print"
      }
    >
      <div className="mx-auto flex max-w-7xl items-center gap-2.5 px-4 py-2 text-xs font-medium sm:px-6 sm:text-sm">
        <ShieldAlert
          className={isDemo ? "h-4 w-4 shrink-0 text-amber-800" : "h-4 w-4 shrink-0 text-blue-800"}
          aria-hidden="true"
        />
        <p>{isDemo ? DEMO_BANNER_TEXT : PRODUCTION_BANNER_TEXT}</p>
      </div>
    </div>
  );
}
