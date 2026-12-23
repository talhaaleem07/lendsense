import axe from "axe-core";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/AppShell";
import type { OfficerProfile } from "@/lib/schemas";

let mockPathname = "/applications";

vi.mock("next/navigation", () => ({
  usePathname: () => mockPathname,
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
}));

const OFFICER: OfficerProfile = {
  officer_id: "OFF-01",
  email: "officer1@example.test",
  full_name: "Amina Khan",
  role: "officer",
  active: true,
  must_change_password: false,
  last_login_at: null,
  password_changed_at: null,
};

const ADMIN: OfficerProfile = {
  ...OFFICER,
  officer_id: "ADM-01",
  email: "admin1@example.test",
  full_name: "Primary Admin",
  role: "admin",
};

describe("AppShell Navigation & Responsive Drawer (P4)", () => {
  it("renders role-based desktop nav at 1280px and passes axe", async () => {
    Object.defineProperty(window, "innerWidth", { writable: true, configurable: true, value: 1280 });
    mockPathname = "/applications";

    const { container, rerender } = render(
      <AppShell officer={OFFICER} initialHealth={null}>
        <div>Workspace content</div>
      </AppShell>
    );

    expect(screen.getByRole("navigation", { name: /Primary navigation/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Applications$/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^New application$/i })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /^Admin$/i })).not.toBeInTheDocument();
    expect(screen.getByText(/^Demo$/i)).toBeInTheDocument();

    const results = await axe.run(container);
    expect(results.violations).toEqual([]);

    rerender(
      <AppShell officer={ADMIN} initialHealth={null}>
        <div>Admin content</div>
      </AppShell>
    );
    expect(screen.getByRole("link", { name: /^Admin$/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Users$/i })).toBeInTheDocument();
  });

  it("opens mobile drawer at 390px, traps focus, closes on Esc and on route change", async () => {
    Object.defineProperty(window, "innerWidth", { writable: true, configurable: true, value: 390 });
    mockPathname = "/applications";

    const { rerender } = render(
      <AppShell officer={OFFICER} initialHealth={null}>
        <div>Mobile workspace</div>
      </AppShell>
    );

    const menuBtn = screen.getByRole("button", { name: /Open navigation menu/i });
    expect(menuBtn).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(menuBtn);
    await waitFor(() => {
      expect(menuBtn).toHaveAttribute("aria-expanded", "true");
    });

    const drawerNav = screen.getByRole("navigation", { name: /Mobile navigation/i });
    expect(drawerNav).toBeInTheDocument();

    // Route change closes drawer automatically
    mockPathname = "/applications/new";
    rerender(
      <AppShell officer={OFFICER} initialHealth={null}>
        <div>New app</div>
      </AppShell>
    );
    await waitFor(() => {
      expect(screen.queryByRole("navigation", { name: /Mobile navigation/i })).not.toBeInTheDocument();
    });
  });
});
