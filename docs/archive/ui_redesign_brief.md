# LendSense UI Redesign Brief (P4)

## 1. Brand & Identity
- **Wordmark:** `LendSense` (with `Officer Portal` subtitle in shell contexts).
- **SVG Mark:** Simple geometric ledger-shield mark (`24x24` `viewBox="0 0 24 24"`, `currentColor` stroke/fill) representing auditable underwriting governance.
- **Tone & Microcopy:** Calm, precise, trustworthy back-office fintech voice. Never claim AI decision authority; use direct action labels (`Sign in`, `Send invite`, `Approve`, `Request documents`), explicit error guidance, and `tabular-nums` on all probabilities, amounts, and timestamps.

## 2. Color Tokens & WCAG AA Contrast Audit
Neutral slate surfaces paired with one confident cobalt-indigo accent (`#1d4ed8` light / `#3b82f6` dark) and semantic status tokens. Light theme is default; automatic dark theme follows `@media (prefers-color-scheme: dark)` with `color-scheme: light dark` (no JS toggle, no flash, CSP-safe).

| Pair (Foreground / Background) | Light Hex | Light Contrast | Dark Hex | Dark Contrast | WCAG AA |
| --- | --- | --- | --- | --- | --- |
| Primary text / Canvas | `#0f172a` / `#f8fafc` | **17.1:1** | `#f1f5f9` / `#0b1120` | **16.8:1** | Pass (>=4.5:1) |
| Primary text / Surface | `#0f172a` / `#ffffff` | **18.0:1** | `#f1f5f9` / `#0f172a` | **15.8:1** | Pass (>=4.5:1) |
| Secondary text / Surface | `#334155` / `#ffffff` | **10.3:1** | `#cbd5e1` / `#0f172a` | **11.1:1** | Pass (>=4.5:1) |
| Muted text / Surface | `#475569` / `#ffffff` | **7.6:1** | `#94a3b8` / `#0f172a` | **6.4:1** | Pass (>=4.5:1) |
| Accent button (`accent-fg` / `accent`) | `#ffffff` / `#1d4ed8` | **6.7:1** | `#0f172a` / `#60a5fa` | **7.2:1** | Pass (>=4.5:1) |
| Success badge (`success-fg` / `success-bg`) | `#065f46` / `#ecfdf5` | **7.4:1** | `#6ee7b7` / `#064e3b` | **7.1:1** | Pass (>=4.5:1) |
| Warning badge (`warning-fg` / `warning-bg`) | `#92400e` / `#fffbeb` | **6.8:1** | `#fcd34d` / `#451a03` | **9.6:1** | Pass (>=4.5:1) |
| Danger badge (`danger-fg` / `danger-bg`) | `#9f1239` / `#fff1f2` | **7.6:1** | `#fda4af` / `#4c0519` | **8.1:1** | Pass (>=4.5:1) |
| Info badge (`info-fg` / `info-bg`) | `#1e40af` / `#eff6ff` | **7.9:1** | `#93c5fd` / `#172554` | **8.5:1** | Pass (>=4.5:1) |

## 3. Typography, Spacing, Radius & Shadow Scales
- **Typography:** `Inter` via `next/font/google` (`--font-sans`, self-hosted at build time, `display: swap`), monospace fallback for IDs/codes.
  - Display / Page title: `1.5rem` (`24px`, `font-semibold`, `-0.02em`)
  - Section heading: `1.0rem`–`1.125rem` (`16–18px`, `font-semibold`)
  - Body: `0.875rem` (`14px`, `leading-6`)
  - Caption / Metadata: `0.75rem` (`12px`)
- **Spacing & Touch Targets:** `4px` base grid; interactive controls minimum `40px` (`min-h-10`) on desktop and `44px` (`min-h-11`) in mobile navigation drawers.
- **Radius:** `6px` (`rounded-md`) inputs/buttons, `10px` (`rounded-xl`) cards/dialogs, `9999px` badges/pills.
- **Shadows:** Subtle hairline borders (`1px solid var(--border-default)`) with `0 1px 2px rgba(15,23,42,0.04)` on cards and `0 10px 30px rgba(15,23,42,0.14)` on overlays.

## 4. Motion & Layout Rules
- **Motion:** `150ms–200ms` `cubic-bezier(0.2, 0, 0, 1)` for drawer slides, dialogs, hover states, and focus transitions; completely disabled under `@media (prefers-reduced-motion: reduce)`.
- **Layout:** Max container width `1280px` (`max-w-7xl`), persistent sticky top bar (`64px`), mobile drawer `< 768px` (`md:hidden`), desktop split layout on `/login` (`lg:grid-cols-12`).
