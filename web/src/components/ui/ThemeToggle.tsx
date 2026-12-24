"use client";

import { useSyncExternalStore } from "react";
import { Monitor, Moon, Sun } from "lucide-react";
import { cn } from "@/lib/cn";
import { useTheme, type ThemePreference } from "@/components/ThemeProvider";

const emptySubscribe = () => () => {};

const OPTIONS: Array<{
  value: ThemePreference;
  label: string;
  title: string;
  Icon: typeof Sun;
}> = [
  { value: "light", label: "Light", title: "Use light theme", Icon: Sun },
  { value: "dark", label: "Dark", title: "Use dark theme", Icon: Moon },
  { value: "system", label: "System", title: "Follow system theme", Icon: Monitor },
];

export function ThemeToggle({
  showLabels = false,
  className,
}: {
  showLabels?: boolean;
  className?: string;
}) {
  const { theme, setTheme } = useTheme();
  const mounted = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false
  );

  return (
    <div
      role="group"
      aria-label="Color theme"
      className={cn(
        "inline-flex items-center rounded-lg border border-border bg-subtle p-0.5",
        className
      )}
    >
      {OPTIONS.map(({ value, label, title, Icon }) => {
        const active = mounted && theme === value;
        return (
          <button
            key={value}
            type="button"
            onClick={() => setTheme(value)}
            aria-pressed={active}
            aria-label={`${label} theme`}
            title={title}
            className={cn(
              "inline-flex min-h-8 items-center justify-center gap-1.5 rounded-md px-2 text-xs font-medium transition-colors duration-150 cursor-pointer",
              active
                ? "bg-surface text-primary shadow-xs"
                : "text-muted hover:text-primary"
            )}
          >
            <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            {showLabels && <span>{label}</span>}
          </button>
        );
      })}
    </div>
  );
}
