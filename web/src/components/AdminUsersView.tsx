"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, RefreshCw, UserPlus } from "lucide-react";
import { BffClientError, bffRequest } from "@/lib/client-api";
import {
  AdminUserListResponseSchema,
  AdminUserSummarySchema,
  type AdminUserSummary,
} from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/DataDisplay";
import { Input } from "@/components/ui/FormControls";

export function AdminUsersView() {
  const [users, setUsers] = useState<AdminUserSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [showInvite, setShowInvite] = useState(false);
  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteName, setInviteName] = useState("");
  const [inviteRole, setInviteRole] = useState<"officer" | "senior_officer" | "admin">("officer");
  const [inviting, setInviting] = useState(false);

  const [confirmDeactivateId, setConfirmDeactivateId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await bffRequest("/api/bff/admin/users", {
        method: "GET",
        schema: AdminUserListResponseSchema,
        contextCode: "admin_users_list",
      });
      setUsers(res.data.items);
    } catch (err) {
      if (err instanceof BffClientError) {
        setError(err.message);
      } else {
        setError("Failed to load staff users.");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    bffRequest("/api/bff/admin/users", {
      method: "GET",
      schema: AdminUserListResponseSchema,
      contextCode: "admin_users_list",
    })
      .then((res) => {
        if (!cancelled) {
          setUsers(res.data.items);
          setError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof BffClientError ? err.message : "Failed to load staff users.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleInvite = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setInviting(true);
    try {
      const res = await bffRequest("/api/bff/admin/users", {
        method: "POST",
        body: {
          email: inviteEmail.trim(),
          full_name: inviteName.trim(),
          role: inviteRole,
        },
        schema: AdminUserSummarySchema,
        contextCode: "admin_users_create",
      });
      setUsers((prev) => [...prev, res.data]);
      setInviteEmail("");
      setInviteName("");
      setInviteRole("officer");
      setShowInvite(false);
      setNotice(`Invitation sent to ${res.data.email}.`);
    } catch (err) {
      if (err instanceof BffClientError) {
        setError(err.message);
      } else {
        setError("Failed to invite user.");
      }
    } finally {
      setInviting(false);
    }
  };

  const handleAction = async (
    officerId: string,
    action: "resend-invite" | "deactivate" | "reactivate",
  ) => {
    setError(null);
    setNotice(null);
    setBusyId(officerId);
    try {
      const res = await bffRequest(`/api/bff/admin/users/${encodeURIComponent(officerId)}/${action}`, {
        method: "POST",
        schema: AdminUserSummarySchema,
        contextCode: `admin_user_${action}`,
      });
      setUsers((prev) => prev.map((u) => (u.officer_id === officerId ? res.data : u)));
      setConfirmDeactivateId(null);
      setNotice(`Updated ${res.data.email} (${action}).`);
    } catch (err) {
      if (err instanceof BffClientError) {
        setError(err.message);
      } else {
        setError(`Failed to ${action} user.`);
      }
    } finally {
      setBusyId(null);
    }
  };

  const handleRoleChange = async (
    officerId: string,
    role: "officer" | "senior_officer" | "admin",
  ) => {
    setError(null);
    setNotice(null);
    setBusyId(officerId);
    try {
      const res = await bffRequest(`/api/bff/admin/users/${encodeURIComponent(officerId)}/role`, {
        method: "PATCH",
        body: { role },
        schema: AdminUserSummarySchema,
        contextCode: "admin_user_role",
      });
      setUsers((prev) => prev.map((u) => (u.officer_id === officerId ? res.data : u)));
      setNotice(`Updated role for ${res.data.email} to ${role}.`);
    } catch (err) {
      if (err instanceof BffClientError) {
        setError(err.message);
      } else {
        setError("Failed to update user role.");
      }
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-primary">Staff Users</h1>
          <p className="text-sm text-muted">
            Invite staff accounts, manage roles, and deactivate or reactivate access.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={() => void loadUsers()} disabled={loading}>
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </Button>
          <Button onClick={() => setShowInvite((v) => !v)}>
            <UserPlus className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{showInvite ? "Close invite" : "Invite user"}</span>
          </Button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-2 text-sm text-[var(--danger-fg)]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div
          role="status"
          className="flex items-start gap-2 rounded-md border border-[var(--success-border)] bg-[var(--success-bg)] px-3 py-2 text-sm text-[var(--success-fg)]"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{notice}</span>
        </div>
      )}

      {showInvite && (
        <Card title="Invite Staff Member" description="Sends a single-use 72-hour activation link.">
          <form onSubmit={(e) => void handleInvite(e)} className="grid gap-4 sm:grid-cols-3">
            <Input
              label="Email"
              name="invite_email"
              type="email"
              required
              value={inviteEmail}
              onChange={(e) => setInviteEmail(e.target.value)}
              disabled={inviting}
            />
            <Input
              label="Full name"
              name="invite_full_name"
              type="text"
              required
              value={inviteName}
              onChange={(e) => setInviteName(e.target.value)}
              disabled={inviting}
            />
            <div className="space-y-1">
              <label htmlFor="invite-role" className="block text-sm font-medium text-primary">
                Role
              </label>
              <select
                id="invite-role"
                name="invite_role"
                value={inviteRole}
                onChange={(e) =>
                  setInviteRole(e.target.value as "officer" | "senior_officer" | "admin")
                }
                disabled={inviting}
                className="block w-full min-h-10 rounded-md border border-border-strong bg-surface px-3 py-2 text-sm text-primary"
              >
                <option value="officer">officer</option>
                <option value="senior_officer">senior_officer</option>
                <option value="admin">admin</option>
              </select>
            </div>
            <div className="sm:col-span-3 flex justify-end gap-2">
              <Button
                type="button"
                variant="secondary"
                onClick={() => setShowInvite(false)}
                disabled={inviting}
              >
                Cancel
              </Button>
              <Button type="submit" loading={inviting} loadingLabel="Inviting...">
                Send invite
              </Button>
            </div>
          </form>
        </Card>
      )}

      <Card title={`Directory (${users.length})`}>
        {loading ? (
          <p className="text-sm text-muted">Loading staff directory...</p>
        ) : users.length === 0 ? (
          <p className="text-sm text-muted">No staff users found.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-border text-left text-sm">
              <thead className="bg-subtle text-xs font-semibold uppercase text-muted">
                <tr>
                  <th className="px-3 py-2">Email</th>
                  <th className="px-3 py-2">Name</th>
                  <th className="px-3 py-2">Role</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Last login</th>
                  <th className="px-3 py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {users.map((u) => {
                  const isBusy = busyId === u.officer_id;
                  return (
                    <tr key={u.officer_id} className="transition-colors hover:bg-subtle/50">
                      <td className="px-3 py-2.5 font-medium text-primary">{u.email}</td>
                      <td className="px-3 py-2.5 text-secondary">{u.full_name || "—"}</td>
                      <td className="px-3 py-2.5">
                        <select
                          aria-label={`Role for ${u.email}`}
                          value={u.role}
                          disabled={isBusy}
                          onChange={(e) =>
                            void handleRoleChange(
                              u.officer_id,
                              e.target.value as "officer" | "senior_officer" | "admin",
                            )
                          }
                          className="rounded border border-border-strong bg-surface px-2 py-1 text-xs text-primary"
                        >
                          <option value="officer">officer</option>
                          <option value="senior_officer">senior_officer</option>
                          <option value="admin">admin</option>
                        </select>
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 text-xs font-medium ${
                            u.status === "active"
                              ? "border-[var(--success-border)] bg-[var(--success-bg)] text-[var(--success-fg)]"
                              : u.status === "invited"
                                ? "border-[var(--warning-border)] bg-[var(--warning-bg)] text-[var(--warning-fg)]"
                                : "border-border-strong bg-subtle text-secondary"
                          }`}
                        >
                          {u.status}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 text-xs text-muted tabular-nums">
                        {u.last_login_at ? u.last_login_at.slice(0, 19).replace("T", " ") : "Never"}
                      </td>
                      <td className="px-3 py-2.5 text-right space-x-2">
                        {u.status === "invited" && (
                          <Button
                            variant="secondary"
                            className="min-h-8 px-2.5 py-1 text-xs"
                            disabled={isBusy}
                            onClick={() => void handleAction(u.officer_id, "resend-invite")}
                          >
                            Resend invite
                          </Button>
                        )}
                        {u.status === "disabled" ? (
                          <Button
                            variant="secondary"
                            className="min-h-8 px-2.5 py-1 text-xs"
                            disabled={isBusy}
                            onClick={() => void handleAction(u.officer_id, "reactivate")}
                          >
                            Reactivate
                          </Button>
                        ) : confirmDeactivateId === u.officer_id ? (
                          <span className="inline-flex items-center gap-1">
                            <Button
                              variant="danger"
                              className="min-h-8 px-2.5 py-1 text-xs"
                              disabled={isBusy}
                              onClick={() => void handleAction(u.officer_id, "deactivate")}
                            >
                              Confirm deactivate
                            </Button>
                            <Button
                              variant="secondary"
                              className="min-h-8 px-2 py-1 text-xs"
                              onClick={() => setConfirmDeactivateId(null)}
                            >
                              Cancel
                            </Button>
                          </span>
                        ) : (
                          <Button
                            variant="secondary"
                            className="min-h-8 px-2.5 py-1 text-xs"
                            disabled={isBusy}
                            onClick={() => setConfirmDeactivateId(u.officer_id)}
                          >
                            Deactivate
                          </Button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
