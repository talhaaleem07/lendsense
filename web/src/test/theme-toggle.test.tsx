import axe from "axe-core";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ThemeProvider, THEME_STORAGE_KEY } from "@/components/ThemeProvider";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

function mockMatchMedia(prefersDark: boolean) {
  let dark = prefersDark;
  const listeners = new Set<(e: MediaQueryListEvent) => void>();

  const mql = {
    get matches() {
      return dark;
    },
    media: "(prefers-color-scheme: dark)",
    onchange: null,
    addEventListener: (_event: string, cb: (e: MediaQueryListEvent) => void) => {
      listeners.add(cb);
    },
    removeEventListener: (_event: string, cb: (e: MediaQueryListEvent) => void) => {
      listeners.delete(cb);
    },
    addListener: (cb: (e: MediaQueryListEvent) => void) => {
      listeners.add(cb);
    },
    removeListener: (cb: (e: MediaQueryListEvent) => void) => {
      listeners.delete(cb);
    },
    dispatchEvent: () => true,
  } as unknown as MediaQueryList;

  vi.stubGlobal("matchMedia", vi.fn(() => mql));

  return {
    setPrefersDark(next: boolean) {
      dark = next;
      const evt = { matches: next, media: mql.media } as MediaQueryListEvent;
      for (const cb of listeners) cb(evt);
    },
  };
}

describe("ThemeProvider & ThemeToggle", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
    document.documentElement.style.colorScheme = "";
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("defaults to system theme, resolves OS preference, and does not write localStorage on mount", () => {
    const media = mockMatchMedia(true);
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem");

    render(
      <ThemeProvider>
        <ThemeToggle />
      </ThemeProvider>
    );

    expect(setItemSpy).not.toHaveBeenCalled();
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(screen.getByRole("button", { name: "System theme" })).toHaveAttribute(
      "aria-pressed",
      "true"
    );

    act(() => {
      media.setPrefersDark(false);
    });
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");

    setItemSpy.mockRestore();
  });

  it("switches light -> dark -> system, persists to localStorage, and updates data-theme", () => {
    mockMatchMedia(false);

    render(
      <ThemeProvider>
        <ThemeToggle showLabels />
      </ThemeProvider>
    );

    const lightBtn = screen.getByRole("button", { name: "Light theme" });
    const darkBtn = screen.getByRole("button", { name: "Dark theme" });
    const systemBtn = screen.getByRole("button", { name: "System theme" });

    fireEvent.click(lightBtn);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(lightBtn).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(darkBtn);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(darkBtn).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(systemBtn);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("system");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(systemBtn).toHaveAttribute("aria-pressed", "true");
  });

  it("restores saved dark theme from localStorage on initial render", () => {
    mockMatchMedia(false);
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");

    render(
      <ThemeProvider>
        <ThemeToggle />
      </ThemeProvider>
    );

    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(screen.getByRole("button", { name: "Dark theme" })).toHaveAttribute(
      "aria-pressed",
      "true"
    );
  });

  it("passes axe-core accessibility checks", async () => {
    mockMatchMedia(false);
    const { container } = render(
      <ThemeProvider>
        <ThemeToggle showLabels />
      </ThemeProvider>
    );

    const results = await axe.run(container, {
      rules: { "color-contrast": { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });
});
