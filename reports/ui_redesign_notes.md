# LendSense UI Redesign Notes (P4)

## Summary of P4 Changes
1. **Design System & Tokens ([ui_redesign_brief.md](ui_redesign_brief.md), `web/src/app/globals.css`, `web/src/app/layout.tsx`):**
   - Configured `Inter` via `next/font/google` (self-hosted at build time, CSP-safe).
   - Added CSS custom properties for light mode and automatic dark mode (`@media (prefers-color-scheme: dark)`, `color-scheme: light dark`, zero flash, no JS toggle) mapped into Tailwind v4 `@theme inline`.
   - Verified WCAG AA contrast ratios (`>= 4.5:1`) for all primary, secondary, muted, accent, and semantic status/zone/role pairs.
2. **UI Primitive Library (`web/src/components/ui/`, [ui_components.md](ui_components.md)):**
   - Added `BrandMark` / `BrandWordmark`, `Button` / `IconButton` (`class-variance-authority` + `tailwind-merge`), `FormField`, `PasswordInput` (show/hide + Caps Lock hint), `Checkbox`, `SegmentedControl`, `RoleBadge`, `ResponsiveTable`, `Stepper`, `Breadcrumbs`, `PageHeader`, `KeyValue`, `Stat`, `Alert`, Radix `ModalDialog`/`ConfirmDialog`, Radix `DropdownMenu`, Radix `Popover`, Radix `Tooltip`, and `aria-live` `ToastProvider`.
3. **App Shell & Navigation (`web/src/components/AppShell.tsx`):**
   - Persistent top bar with `BrandWordmark`, role-based navigation, `/config` environment badge (`Demo` / `Production`), and Radix `DropdownMenu` account menu (`Account & password`, `Sign out`).
   - Mobile (`<768px`) hamburger button (`44px` touch target, `aria-expanded`, `aria-controls`) opening a Radix `Dialog` slide-in drawer with focus trap, Escape/outside-click close, scroll lock, safe-area bottom padding, and automatic close on route change.
4. **Sign-in & Password Pages (`LoginView.tsx`, `ChangePasswordView.tsx`, `TokenPasswordView.tsx`):**
   - Desktop split layout on `/login` with 3 value statements (*Human-in-the-loop*, *Explainable*, *Audited*), single-column on mobile, `autoFocus` and error-focus management, `PasswordInput` Caps Lock hint, `"Forgot password?"` reset flow, and optional env-driven `demo_hint` via `/config` (zero `NEXT_PUBLIC_` vars).
   - Shared `PasswordPolicyChecklist` with live policy checklist and strength meter on `/account/password`, `/accept-invite`, and `/reset-password`.

## Verification & Bundle Snapshot
- **Web gates:** `eslint .` (`0` errors), `tsc --noEmit` (`0` errors), `vitest run` (`13` files, `48` tests passed including `axe-core` and 390px/1280px drawer checks), `next build` succeeded, `npm audit --audit-level=high` (`0 vulnerabilities`).
- **Screenshots (`reports/ui_redesign/`):** Captured on Microsoft Edge against a temporary Postgres schema via `e2e/p4-redesign-shots.spec.ts` (`login-desktop.png`, `shell-desktop.png`, `shell-mobile-drawer.png`).
