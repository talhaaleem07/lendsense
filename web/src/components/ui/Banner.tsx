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
          ? "border-b border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--warning-fg)] no-print theme-surface"
          : "border-b border-[var(--info-border)] bg-[var(--info-bg)] text-[var(--info-fg)] no-print theme-surface"
      }
    >
      <div className="mx-auto flex max-w-7xl items-center gap-2.5 px-4 py-2 text-xs font-medium sm:px-6 sm:text-sm lg:px-8">
        <ShieldAlert
          className="h-4 w-4 shrink-0"
          aria-hidden="true"
        />
        <p>{isDemo ? DEMO_BANNER_TEXT : PRODUCTION_BANNER_TEXT}</p>
      </div>
    </div>
  );
}
