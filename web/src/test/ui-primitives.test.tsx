import axe from "axe-core";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Shield } from "lucide-react";
import { BrandWordmark } from "@/components/ui/BrandMark";
import { Button, IconButton } from "@/components/ui/Button";
import {
  Badge,
  Breadcrumbs,
  Card,
  EmptyState,
  KeyValue,
  PageHeader,
  ResponsiveTable,
  RoleBadge,
  Skeleton,
  Spinner,
  Stat,
  StatusBadge,
  Stepper,
  ZoneBadge,
} from "@/components/ui/DataDisplay";
import {
  Checkbox,
  Input,
  PasswordInput,
  SegmentedControl,
  Select,
  Textarea,
} from "@/components/ui/FormControls";
import { Alert, ConfirmDialog, Tabs, ToastProvider, Tooltip } from "@/components/ui/Interactive";

describe("UI Primitives Library & Accessibility (P4)", () => {
  it("renders all form, display, and interactive primitives with zero axe violations", async () => {
    const onConfirm = vi.fn();
    const { container } = render(
      <ToastProvider>
        <main>
          <BrandWordmark subtitle="Officer Portal" />
          <Breadcrumbs items={[{ label: "Home", href: "/applications" }, { label: "Review" }]} />
          <PageHeader
            title="Design System Showcase"
            subtitle="All primitives"
            actions={
              <>
                <Button variant="primary" size="md">
                  Primary
                </Button>
                <Button variant="secondary" size="sm" loading loadingLabel="Saving...">
                  Save
                </Button>
                <IconButton label="Security info">
                  <Shield className="h-4 w-4" aria-hidden="true" />
                </IconButton>
              </>
            }
          />

          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="Pending" value={12} hint="Active queue" />
            <dl>
              <KeyValue label="Application ID" value="APP-100" mono />
            </dl>
            <Stepper
              steps={[
                { id: "1", label: "Intake", status: "done" },
                { id: "2", label: "Review", status: "current" },
                { id: "3", label: "Decision", status: "upcoming" },
              ]}
            />
          </div>

          <Card title="Badges & Feedback" description="Status and semantic alerts">
            <div className="flex flex-wrap gap-2">
              <Badge tone="info" icon={<Shield className="h-3.5 w-3.5" aria-hidden="true" />}>
                Info
              </Badge>
              <StatusBadge status="pending_review" />
              <ZoneBadge zone="low" />
              <RoleBadge role="senior_officer" />
            </div>
            <Alert tone="warning" title="Advisory">
              Human officer decides.
            </Alert>
            <Spinner label="Checking..." />
            <Skeleton className="h-4 w-24" />
          </Card>

          <Card title="Form Controls">
            <Input label="Applicant" name="applicant" hint="Full legal name" />
            <PasswordInput label="Password" name="pw" />
            <Select label="Role" name="role">
              <option value="officer">Officer</option>
            </Select>
            <Textarea label="Notes" name="notes" />
            <Checkbox label="Confirm review" />
            <SegmentedControl
              label="Mode"
              value="all"
              options={[
                { value: "all", label: "All" },
                { value: "own", label: "Mine" },
              ]}
              onChange={() => {}}
            />
          </Card>

          <ResponsiveTable
            caption="Sample rows"
            rows={[{ id: "R1", name: "Sample" }]}
            getKey={(r) => r.id}
            renderDesktopHeader={() => (
              <tr>
                <th>ID</th>
                <th>Name</th>
              </tr>
            )}
            renderDesktopRow={(r) => (
              <tr key={r.id}>
                <td>{r.id}</td>
                <td>{r.name}</td>
              </tr>
            )}
            renderMobileCard={(r) => <div>{r.name}</div>}
          />

          <EmptyState title="No items" description="Nothing queued." />

          <Tabs
            activeId="t1"
            onChange={() => {}}
            tabs={[{ id: "t1", label: "Overview", content: <p>Tab content</p> }]}
          />

          <Tooltip content="Helpful tip">
            <Button variant="ghost">Hover me</Button>
          </Tooltip>

          <ConfirmDialog
            open={false}
            onClose={() => {}}
            onConfirm={onConfirm}
            title="Confirm"
            description="Proceed?"
          />
        </main>
      </ToastProvider>
    );

    // PasswordInput show/hide toggle and CapsLock hint
    const pw = screen.getByLabelText(/^Password/i);
    expect(pw).toHaveAttribute("type", "password");
    fireEvent.click(screen.getByRole("button", { name: /Show password/i }));
    expect(pw).toHaveAttribute("type", "text");
    fireEvent.keyDown(pw, { key: "A", modifierCapsLock: true });
    expect(screen.getByText(/Caps Lock is on/i)).toBeInTheDocument();

    const results = await axe.run(container);
    expect(results.violations).toEqual([]);
  });
});
