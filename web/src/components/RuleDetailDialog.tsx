"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle, BookOpen } from "lucide-react";
import { bffRequest, BffClientError, isServerUnavailableError } from "@/lib/client-api";
import { ALLOWED_RULE_ID_RE } from "@/lib/constants";
import { PolicyRuleItemSchema, type PolicyRuleItem } from "@/lib/schemas";
import { Button } from "@/components/ui/Button";
import { Badge, Spinner } from "@/components/ui/DataDisplay";
import { Dialog } from "@/components/ui/Interactive";

const ruleMemoryCache = new Map<string, PolicyRuleItem>();

export function clearRuleCache(): void {
  ruleMemoryCache.clear();
}

export function RuleDetailDialog({
  ruleId,
  onClose,
  onRateLimit,
  onServerWaking,
}: {
  ruleId: string | null;
  onClose: () => void;
  onRateLimit?: (seconds: number) => void;
  onServerWaking?: () => void;
}) {
  const [rule, setRule] = useState<PolicyRuleItem | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadRule = useCallback(
    async (targetId: string) => {
      if (!ALLOWED_RULE_ID_RE.test(targetId)) {
        setErrorMsg("Invalid policy rule identifier format.");
        setRule(null);
        return;
      }

      const cached = ruleMemoryCache.get(targetId);
      if (cached) {
        setRule(cached);
        setErrorMsg(null);
        setLoading(false);
        return;
      }

      setLoading(true);
      setErrorMsg(null);
      setRule(null);
      try {
        const res = await bffRequest(`/api/bff/policy/rules/${encodeURIComponent(targetId)}`, {
          method: "GET",
          schema: PolicyRuleItemSchema,
          contextCode: "policy_rule_detail",
          onServerWaking,
        });
        ruleMemoryCache.set(targetId, res.data);
        setRule(res.data);
      } catch (err: unknown) {
        if (err instanceof BffClientError) {
          if (err.status === 429) {
            onRateLimit?.(err.retryAfterSeconds ?? 30);
            setErrorMsg("Rate limit exceeded while loading policy rule.");
          } else if (err.status === 404) {
            setErrorMsg(`Policy rule ${targetId} was not found.`);
          } else if (isServerUnavailableError(err)) {
            onServerWaking?.();
            setErrorMsg("Backend server is waking up. Please retry.");
          } else {
            setErrorMsg(err.message);
          }
        } else {
          setErrorMsg("Unable to load policy rule text.");
        }
      } finally {
        setLoading(false);
      }
    },
    [onRateLimit, onServerWaking]
  );

  useEffect(() => {
    if (!ruleId) return;
    let active = true;
    void Promise.resolve().then(() => {
      if (active) {
        void loadRule(ruleId);
      }
    });
    return () => {
      active = false;
    };
  }, [ruleId, loadRule]);

  return (
    <Dialog
      open={Boolean(ruleId)}
      title={ruleId ? `Policy Rule ${ruleId}` : "Policy Rule"}
      onClose={onClose}
      maxWidthClass="max-w-xl"
    >
      {loading && (
        <div className="py-6">
          <Spinner label={`Loading rule ${ruleId ?? ""}...`} />
        </div>
      )}

      {!loading && errorMsg && (
        <div role="alert" className="space-y-3">
          <div className="flex items-start gap-2 rounded-md border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3.5 py-2.5 text-sm text-[var(--danger-fg)]">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{errorMsg}</span>
          </div>
          {ruleId && (
            <Button variant="secondary" onClick={() => void loadRule(ruleId)}>
              Retry
            </Button>
          )}
        </div>
      )}

      {!loading && !errorMsg && rule && (
        <div className="space-y-4">
          <div className="flex items-start gap-2 text-xs text-muted">
            <BookOpen className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
            <span>
              Section {rule.section_number}: {rule.section_title}
            </span>
          </div>
          <h3 className="text-base font-semibold text-primary">{rule.title}</h3>
          <p className="rounded-md border border-border bg-subtle p-3.5 text-sm leading-relaxed whitespace-pre-wrap text-secondary">
            {rule.body}
          </p>
          {rule.tags.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-medium text-muted">Tags:</span>
              {rule.tags.map((tag) => (
                <Badge key={tag} tone="neutral">
                  {tag}
                </Badge>
              ))}
            </div>
          )}
          <div className="flex justify-end pt-1">
            <Button variant="secondary" onClick={onClose}>
              Close
            </Button>
          </div>
        </div>
      )}
    </Dialog>
  );
}

export default RuleDetailDialog;
