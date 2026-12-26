# LendSense UI Component Catalogue (`web/src/components/ui/`)

All primitives use CSS custom properties (`globals.css`), `class-variance-authority`, `tailwind-merge` (`@/lib/cn`), and Radix UI primitives for accessible focus trapping, keyboard navigation, and screen-reader semantics.

| Component | File | Purpose & Accessibility |
| --- | --- | --- |
| `BrandMark`, `BrandWordmark` | `BrandMark.tsx` | Geometric shield-ledger SVG mark (`aria-hidden`) + `LendSense` wordmark |
| `Button`, `IconButton` | `Button.tsx` | CVA variants (`primary`, `secondary`, `ghost`, `danger`), sizes (`sm`, `md`, `lg`), `aria-busy` loading state |
| `FormField`, `Input`, `PasswordInput`, `Select`, `Textarea`, `Checkbox`, `SegmentedControl` | `FormControls.tsx` | `aria-invalid`, `aria-describedby` (hint + error + Caps Lock), show/hide password toggle |
| `Badge`, `StatusBadge`, `ZoneBadge`, `RoleBadge` | `DataDisplay.tsx` | Semantic status/zone/role chips pairing text + icon always |
| `Card`, `Table`, `ResponsiveTable` | `DataDisplay.tsx` | Hairline bordered surfaces and desktop-table / mobile-card switcher |
| `Spinner`, `Skeleton`, `EmptyState`, `Stepper`, `Breadcrumbs`, `PageHeader`, `KeyValue`, `Stat` | `DataDisplay.tsx` | Loading indicators, navigation breadcrumbs, structured metadata |
| `Tabs`, `Alert`, `ModalDialog`, `ConfirmDialog`, `DropdownMenu`, `Popover`, `Tooltip`, `ToastProvider` | `Interactive.tsx` | Radix Dialog/DropdownMenu/Popover/Tooltip + `aria-live` toast stack |
| `Banner` | `Banner.tsx` | Mode-aware top banner reading `/api/bff/config` (`Demo` vs `Production` advisory) |
