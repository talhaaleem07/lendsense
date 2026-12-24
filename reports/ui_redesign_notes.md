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


---

## P5 Overhaul Notes (List, New-Application Wizard, Detail & Document/Assistant)

1. **Applications List (`web/src/components/ApplicationsListView.tsx`):**
   - `PageHeader` with live total count and `"New application"` CTA; `"My queue"` quick filter (`pending_review` for officers, `awaiting_second_review` for seniors); server-side `q` search, `status`, `zone`, and `sort` (`updated` / `amount`) controls; pagination; `ResponsiveTable` (sticky-header desktop table + mobile cards); `Tooltip` with PKT timestamp over relative time; skeleton loading, empty, no-results (`Clear filters`), and error retry states; automatic polling while any visible row is `scoring`.
2. **New Application 4-Step Wizard (`web/src/components/NewApplicationView.tsx`):**
   - 4-step `Stepper` (`Applicant` -> `Loan` -> `Employment & inputs` -> `Review & create`) with per-step `zod` validation, step heading focus, PKR comma-formatted display with numeric digit storage, memory-only `beforeunload` unsaved-changes guard (no `localStorage`/`sessionStorage`), `/config`-gated fictional sample selector, plain-English `model_inputs` with `Tooltip` showing raw feature keys + live `n of 205` coverage badge, and summary `KeyValue` review.
3. **Application Detail & Document/Assistant (`web/src/components/ApplicationDetailView.tsx`):**
   - Sticky header with applicant name, `application_id`, amount/term, `StatusBadge`, and 5-stage workflow `Stepper` (`Application -> Document -> Assistant -> Review -> Decision`).
   - Restyled `Summary` tab with `"What happens next"` guidance card and `KeyValue` cards (`Applicant & Intake`, `Loan Request`, `Employment`, `Declared vs Verified Income`).
   - `Document & Scoring` tab with `/config`-driven requirements list, keyboard-accessible drag-and-drop PDF dropzone, upload progress bar, full P2a/P5 API error mapping, version history with `"Open document"` streaming links (`/api/bff/applications/{id}/documents/{version}/file`), and a 5-step Assistant progress panel (`Queued`, `Reading document`, `Verifying`, `Scoring`, `Drafting memo`) with retry and quota/cold-start handling.
4. **Screenshots (`reports/ui_redesign/p5-*.png`):**
   - Captured on the real FastAPI + Next.js stack (temporary Postgres `smoke_*` schema, Microsoft Edge) across desktop (`1280x800`) and mobile (`390x844`): `p5-list-desktop.png`, `p5-list-mobile.png`, `p5-wizard-step1-desktop.png`, `p5-wizard-summary-desktop.png`, `p5-detail-summary-desktop.png`, `p5-detail-document-desktop.png`, `p5-detail-document-mobile.png`, `p5-detail-assistant-desktop.png`.


---

## P6 Overhaul Notes (Review, Decision/Four-Eyes, Audit & Admin)

1. **Review Tab & Decision Flow (`ReviewTabPanel.tsx`, `DecisionPanel.tsx`):**
   - Sticky Review summary header (applicant name, requested loan amount, recommendation chip, calibrated risk number + zone chip, coverage chip) and section anchor navigation (`Verification`, `Risk`, `Factors`, `Policy`, `Memo`).
   - Desktop two-column grid (`Findings` left, sticky `DecisionPanel` right) and mobile (`<1024px`) sticky bottom action bar opening `DecisionPanel` inside a Radix `Dialog` bottom sheet (`pb-20 lg:pb-0` so content is never hidden).
   - Verification checklist with status icon + text (`Pass`/`Attention`/`Blocking`/`Unavailable`), declared vs verified income, clickable rule chips opening lazy `RuleDetailDialog`, and quarantine shown strictly as the fixed sentence (`"Document contained instruction-like text and was quarantined."`).
   - Refined Risk SVG zone bar (`13.2%` / `29.0%` from `/policy/rules`), `"The risk number comes only from the credit model, never from an LLM."` caveat, demo caveat in demo mode, and gated `"Not enough inputs to assess"` state (`score_status === "insufficient_inputs"`).
   - Top-5 TreeSHAP bars with `Tooltip` raw feature names and `"Associations in the model, not causes."` note; collapsible `"Rules applied (deterministic)"` and `"Related rules retrieved (supporting evidence)"` policy groups; readable Memo with `AI draft`/`Template` badge, `Copy` button, and collapsible processing notes.
   - `DecisionPanel`: Four-eyes progress `Stepper` (`First decision -> Second review -> Completed`), action selector marking recommended action, live character counter (`0 / 1000`), confirmation `Dialog`, `Toast` with `audit_id`, calm inline refusals (`decision_refused`, `403`, `409`) with focus management, double-submit `submittingRef` guard, and clear read-only explanations.
2. **Audit & Admin (`AuditTabPanel.tsx`, `AdminAuditView.tsx`, `AdminMonitoringPanel.tsx`):**
   - `AuditTabPanel`: Category filter pills (`All`, `Documents`, `Assistant`, `Decisions`, `Security`), event-type icons, `Tooltip` PKT + relative timestamps, sequence `#seq` + short hash prefix, and expandable whitelisted details (`SAFE_PAYLOAD_KEYS`).
   - `/admin`: `Tabs` (`Overview`, lazy `Monitoring` with `Stat` cards and inline SVG latency/PSI bars, `Users` embedding `AdminUsersView`, and read-only `Settings` from `/config` with zero secrets).
3. **Screenshots (`reports/ui_redesign/p6-*.png`):**
   - Captured on the real FastAPI + Next.js stack (temporary Postgres `smoke_*` schema, Microsoft Edge): `p6-review-desktop.png`, `p6-review-mobile.png`, `p6-decision-card.png`, `p6-refusal.png`, `p6-second-review-stepper.png`, `p6-audit-timeline.png`, `p6-admin-overview.png`, `p6-admin-monitoring.png`, `p6-admin-users.png`.
