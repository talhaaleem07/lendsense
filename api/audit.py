"""Append-only, SHA-256 hash-chained audit logging and chain verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
from typing import Any, Sequence

from api.errors import scrub_sensitive_text

GENESIS_HASH = hashlib.sha256(b"LENDSENSE_AUDIT_GENESIS_V1").hexdigest()

FORBIDDEN_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "password_hash",
        "current_password",
        "new_password",
        "passphrase",
        "email",
        "raw_email",
        "token",
        "access_token",
        "refresh_token",
        "jwt",
        "jwt_secret",
        "secret",
        "api_key",
        "gemini_api_key",
        "database_url",
        "authorization",
        "raw_text",
        "raw_slip_text",
        "content",
    }
)


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable row from the hash-chained audit_log."""

    seq: int
    ts: str
    actor: str
    action: str
    entity: str
    entity_id: str
    request_id: str
    payload: dict[str, Any]
    prev_hash: str
    hash: str


def canonical_audit_ts(ts: datetime | str) -> str:
    """Format timestamp consistently to microsecond-precision UTC ISO ending in Z."""
    if isinstance(ts, str):
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        parsed = ts
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sanitize_audit_payload(payload: Any) -> Any:
    """Validate and scrub audit payloads so no secret keys, raw text, or tokens enter."""
    if payload is None:
        return {}
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for k, v in payload.items():
            key_str = str(k)
            if key_str.strip().lower() in FORBIDDEN_AUDIT_KEYS:
                raise ValueError(f"Forbidden sensitive key in audit payload: {key_str!r}")
            cleaned[key_str] = sanitize_audit_payload(v)
        return cleaned
    if isinstance(payload, (list, tuple)):
        return [sanitize_audit_payload(item) for item in payload]
    if isinstance(payload, str):
        return scrub_sensitive_text(payload)
    if isinstance(payload, (int, float, bool)):
        return payload
    return scrub_sensitive_text(str(payload))


def hash_client_ip(ip: str, secret: str) -> str:
    """Compute keyed HMAC-SHA256 digest prefix of client IP so raw IPs stay out of audit_log."""
    key = secret.encode("utf-8") if secret else b"lendsense-audit-ip-fallback"
    return hmac.new(key, ip.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def hash_pii_identifier(
    value: str,
    *,
    audit_pii_key: str = "",
    jwt_secret: str = "",
) -> str:
    """Compute keyed HMAC-SHA256 digest prefix of normalized PII (e.g. email) for audit_log."""
    if audit_pii_key.strip():
        key = audit_pii_key.strip().encode("utf-8")
    elif jwt_secret:
        key = hmac.new(
            jwt_secret.encode("utf-8"),
            b"lendsense-audit-pii-v1",
            hashlib.sha256,
        ).digest()
    else:
        key = b"lendsense-audit-pii-fallback"
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def canonical_audit_json(data: dict[str, Any]) -> str:
    """Deterministic compact JSON encoding (sorted keys, no extra whitespace)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_audit_hash(
    prev_hash: str,
    *,
    ts: str,
    actor: str,
    action: str,
    entity: str,
    entity_id: str,
    request_id: str,
    payload: dict[str, Any],
) -> str:
    """Compute SHA-256 over prev_hash plus canonical JSON of the entry fields."""
    entry_fields = {
        "ts": canonical_audit_ts(ts),
        "actor": actor,
        "action": action,
        "entity": entity,
        "entity_id": entity_id,
        "request_id": request_id,
        "payload": payload,
    }
    digest_input = f"{prev_hash}:{canonical_audit_json(entry_fields)}".encode("utf-8")
    return hashlib.sha256(digest_input).hexdigest()


def verify_audit_chain(entries: Sequence[AuditEntry]) -> tuple[bool, int | None, str]:
    """Recompute the entire hash chain and report OK or the first broken seq and reason."""
    if not entries:
        return True, None, "OK (0 audit entries)"

    expected_prev = GENESIS_HASH
    prev_seq = 0
    for idx, entry in enumerate(entries):
        if entry.seq <= prev_seq:
            return False, entry.seq, f"Non-increasing seq at position {idx}: {entry.seq} after {prev_seq}"
        if idx == 0 and entry.seq != 1:
            return False, entry.seq, f"Expected first audit seq=1, got {entry.seq}"
        if idx > 0 and entry.seq != prev_seq + 1:
            return False, entry.seq, f"Gap detected before seq={entry.seq} (expected {prev_seq + 1})"
        if entry.prev_hash != expected_prev:
            return (
                False,
                entry.seq,
                f"prev_hash mismatch at seq={entry.seq}: expected {expected_prev[:12]}..., got {entry.prev_hash[:12]}...",
            )
        recomputed = compute_audit_hash(
            expected_prev,
            ts=entry.ts,
            actor=entry.actor,
            action=entry.action,
            entity=entry.entity,
            entity_id=entry.entity_id,
            request_id=entry.request_id,
            payload=entry.payload,
        )
        if entry.hash != recomputed:
            return (
                False,
                entry.seq,
                f"hash mismatch at seq={entry.seq}: entry was modified",
            )
        expected_prev = entry.hash
        prev_seq = entry.seq

    return True, None, f"OK ({len(entries)} audit entries verified)"
