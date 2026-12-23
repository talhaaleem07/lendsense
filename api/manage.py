"""Management CLI for LendSense Day 20 Postgres schema, officers, and audit chain."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import getpass
import os
import sys
from typing import Any
import uuid

from dotenv import load_dotenv

from api.audit import hash_pii_identifier, verify_audit_chain
from api.config import DEFAULT_ENV_PATH, PROJECT_ROOT
from api.db import SchemaPostgresSaver, create_app_pool, create_checkpoint_pool
from api.migrations_runner import run_migrations, validate_schema_name
from api.monitoring import (
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    compute_drift_report,
    load_drift_reference,
)
from api.repository import OfficerRecord, PostgresRepository, utc_now_iso
from api.security import (
    VALID_ROLES,
    PasswordPolicyConfig,
    hash_password,
    normalize_and_validate_email,
    validate_password_policy,
)
from src.policy_store import load_database_url

_TRUE_VALUES = {"1", "true", "yes", "on"}


def _policy_from_env() -> PasswordPolicyConfig:
    return PasswordPolicyConfig(
        min_length=int(os.getenv("PASSWORD_MIN_LENGTH", "8")),
        max_length=int(os.getenv("PASSWORD_MAX_LENGTH", "12")),
        require_uppercase=os.getenv("PASSWORD_REQUIRE_UPPERCASE", "true").strip().lower() in _TRUE_VALUES,
        require_special=os.getenv("PASSWORD_REQUIRE_SPECIAL", "true").strip().lower() in _TRUE_VALUES,
        denylist_enabled=os.getenv("PASSWORD_DENYLIST_ENABLED", "true").strip().lower() in _TRUE_VALUES,
    )


def _cli_email_hmac(email: str) -> str:
    return hash_pii_identifier(
        email,
        audit_pii_key=os.getenv("AUDIT_PII_KEY", ""),
        jwt_secret=os.getenv("JWT_SECRET", ""),
    )


def _prompt_password_twice(
    prompt_label: str = "Password",
    *,
    policy: PasswordPolicyConfig | None = None,
) -> str:
    pw1 = getpass.getpass(f"{prompt_label}: ")
    validate_password_policy(pw1, policy=policy)
    pw2 = getpass.getpass(f"Confirm {prompt_label}: ")
    if pw1 != pw2:
        raise ValueError("Passwords do not match.")
    return pw1


def create_officer_account(
    repo: PostgresRepository,
    *,
    email: str,
    password: str,
    role: str,
    full_name: str = "",
    officer_id: str | None = None,
    actor: str = "cli",
    policy: PasswordPolicyConfig | None = None,
    must_change_password: bool = False,
) -> OfficerRecord:
    """Create an officer account with scrypt password hashing and an audit log entry."""
    clean_email = normalize_and_validate_email(email)
    clean_name = " ".join(full_name.strip().split())
    if role not in VALID_ROLES:
        raise ValueError(f"Role must be one of {VALID_ROLES}, got {role!r}")
    pw_hash = hash_password(password, policy=policy)
    oid = officer_id or f"OFF-{uuid.uuid4().hex[:8].upper()}"
    now_iso = utc_now_iso()
    rec = OfficerRecord(
        id=oid,
        email=clean_email,
        full_name=clean_name,
        password_hash=pw_hash,
        role=role,
        active=True,
        must_change_password=must_change_password,
        password_changed_at=now_iso,
        failed_login_count=0,
        locked_until=None,
        created_at=now_iso,
        last_login_at=None,
    )
    created = repo.create_officer(rec)
    repo.append_audit_event(
        actor=actor,
        action="officer_created",
        entity="officer",
        entity_id=created.id,
        request_id=f"cli-{uuid.uuid4().hex[:8]}",
        payload={"email_hmac": _cli_email_hmac(created.email), "role": created.role},
    )
    return created


def purge_demo_records(
    repo: PostgresRepository,
    *,
    demo_mode: bool,
    yes_i_am_sure: bool,
    db_url: str,
    schema: str,
    actor: str = "cli",
) -> list[str]:
    """Delete demo applications, documents, scores, decisions, and checkpoints safely."""
    if not demo_mode:
        raise RuntimeError("Refusing purge-demo-data when DEMO_MODE is not true.")
    if not yes_i_am_sure:
        raise RuntimeError("Refusing purge-demo-data without --yes-i-am-sure.")

    repo.append_audit_event(
        actor=actor,
        action="demo_data_purged",
        entity="system",
        entity_id=schema,
        request_id=f"cli-{uuid.uuid4().hex[:8]}",
        payload={"schema": schema},
    )
    deleted_app_ids = repo.purge_demo_data()
    if deleted_app_ids:
        cp_pool = create_checkpoint_pool(db_url=db_url, schema=schema, min_size=1, max_size=2)
        cp_pool.open(wait=True, timeout=15.0)
        try:
            saver = SchemaPostgresSaver(cp_pool, schema=schema)
            for app_id in deleted_app_ids:
                saver.delete_thread(app_id)
        finally:
            cp_pool.close()
    return deleted_app_ids


def purge_expired_records(
    repo: PostgresRepository,
    *,
    retention_days: int,
    schema: str,
    actor: str = "cli",
) -> int:
    """Purge document bytes older than retention_days while keeping metadata and audit chain."""
    if retention_days <= 0:
        raise RuntimeError("Retention days must be > 0 to purge expired document bytes.")
    now_dt = datetime.now(timezone.utc)
    cutoff = now_dt - timedelta(days=retention_days)
    purged_items = repo.purge_expired_documents(older_than=cutoff, now=now_dt)
    purged = len(purged_items)
    repo.append_audit_event(
        actor=actor,
        action="documents_retention_purged",
        entity="system",
        entity_id="retention_cli",
        request_id=f"cli-{uuid.uuid4().hex[:8]}",
        payload={
            "schema": schema,
            "purged_count": purged,
            "retention_days": retention_days,
            "cutoff_at": cutoff.isoformat(),
        },
        ts=now_dt,
    )
    return purged


def _open_repo_for_schema(schema: str, db_url: str) -> tuple[Any, PostgresRepository]:
    pool = create_app_pool(db_url=db_url, min_size=1, max_size=4)
    pool.open(wait=True, timeout=15.0)
    return pool, PostgresRepository(pool=pool, schema=schema, owns_pool=False)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(DEFAULT_ENV_PATH, override=False)

    parser = argparse.ArgumentParser(description="LendSense Day 20 database and officer CLI.")
    parser.add_argument(
        "--schema",
        default=os.getenv("DB_SCHEMA", "app"),
        help="Target Postgres schema (default: env DB_SCHEMA or 'app').",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate", help="Apply SQL migrations and initialize PostgresSaver tables.")

    p_create = sub.add_parser("create-officer", help="Create an officer account (prompts password).")
    p_create.add_argument("--email", required=True)
    p_create.add_argument("--full-name", default="", dest="full_name")
    p_create.add_argument("--role", required=True, choices=VALID_ROLES)
    p_create.add_argument("--id", default=None, help="Optional explicit officer ID (e.g. OFF-01).")

    sub.add_parser("list-officers", help="List officer accounts without password hashes.")

    p_set_email = sub.add_parser("set-officer-email", help="Assign normalized email to an existing officer ID.")
    p_set_email.add_argument("--officer-id", required=True, dest="officer_id")
    p_set_email.add_argument("--email", required=True)

    p_deact = sub.add_parser("deactivate-officer", help="Deactivate an officer account.")
    p_deact.add_argument("--email", required=True)

    p_reset = sub.add_parser("reset-password", help="Reset an officer password (prompts password).")
    p_reset.add_argument("--email", required=True)

    sub.add_parser("verify-audit", help="Recompute and verify the entire audit_log hash chain.")

    p_purge = sub.add_parser("purge-demo-data", help="Purge demo applications/docs/scores/decisions/checkpoints.")
    p_purge.add_argument("--yes-i-am-sure", action="store_true", help="Explicit confirmation flag.")

    p_purge_exp = sub.add_parser("purge-expired", help="Purge document bytes older than DOCUMENT_RETENTION_DAYS.")
    p_purge_exp.add_argument("--days", type=int, default=None, help="Override DOCUMENT_RETENTION_DAYS (> 0).")

    sub.add_parser("drift-report", help="Print PSI drift report for stored drift_observations (no PII).")

    args = parser.parse_args(argv)
    schema = validate_schema_name(args.schema)
    db_url = load_database_url(env_path=DEFAULT_ENV_PATH)

    if args.command == "migrate":
        summary = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=True)
        pool, repo = _open_repo_for_schema(schema, db_url)
        try:
            if summary["applied_now"]:
                repo.append_audit_event(
                    actor="system",
                    action="migration_applied",
                    entity="migration",
                    entity_id=schema,
                    request_id=f"cli-{uuid.uuid4().hex[:8]}",
                    payload={"schema": schema, "applied": summary["applied_now"]},
                )
        finally:
            pool.close()
        print(f"Schema: {summary['schema']}")
        print(f"Applied now: {summary['applied_now']}")
        print(f"Already applied: {summary['already_applied']}")
        print(f"Tables: {summary['tables']}")
        return 0

    pool, repo = _open_repo_for_schema(schema, db_url)
    try:
        if args.command == "create-officer":
            policy = _policy_from_env()
            pw = _prompt_password_twice("New officer password", policy=policy)
            created = create_officer_account(
                repo,
                email=args.email,
                full_name=args.full_name,
                password=pw,
                role=args.role,
                officer_id=args.id,
                policy=policy,
            )
            print(f"Created officer id={created.id} email={created.email} role={created.role}")
            return 0

        if args.command == "list-officers":
            officers = repo.list_officers()
            if not officers:
                print("No officers found.")
                return 0
            for o in officers:
                print(
                    f"{o.id} | email={o.email} | full_name={o.full_name} | role={o.role} | active={o.active} "
                    f"| failed={o.failed_login_count} | locked_until={o.locked_until} "
                    f"| last_login={o.last_login_at}"
                )
            return 0

        if args.command == "set-officer-email":
            updated = repo.set_officer_email(args.officer_id, args.email)
            repo.append_audit_event(
                actor="cli",
                action="officer_email_set",
                entity="officer",
                entity_id=updated.id,
                request_id=f"cli-{uuid.uuid4().hex[:8]}",
                payload={"email_hmac": _cli_email_hmac(updated.email)},
            )
            print(f"Updated officer id={updated.id} email={updated.email}")
            return 0

        if args.command == "deactivate-officer":
            updated = repo.deactivate_officer(args.email)
            repo.append_audit_event(
                actor="cli",
                action="officer_deactivated",
                entity="officer",
                entity_id=updated.id,
                request_id=f"cli-{uuid.uuid4().hex[:8]}",
                payload={"email_hmac": _cli_email_hmac(updated.email)},
            )
            print(f"Deactivated officer id={updated.id} email={updated.email}")
            return 0

        if args.command == "reset-password":
            policy = _policy_from_env()
            pw = _prompt_password_twice("Replacement password", policy=policy)
            pw_hash = hash_password(pw, policy=policy)
            updated = repo.update_officer_password(args.email, pw_hash)
            repo.append_audit_event(
                actor="cli",
                action="officer_password_reset",
                entity="officer",
                entity_id=updated.id,
                request_id=f"cli-{uuid.uuid4().hex[:8]}",
                payload={"email_hmac": _cli_email_hmac(updated.email)},
            )
            print(f"Password reset and lockout cleared for id={updated.id} email={updated.email}")
            return 0

        if args.command == "verify-audit":
            entries = repo.list_audit_events()
            ok, broken_seq, msg = verify_audit_chain(entries)
            if ok:
                print(msg)
                return 0
            print(f"BROKEN at seq={broken_seq}: {msg}", file=sys.stderr)
            return 1

        if args.command == "drift-report":
            obs_rows = repo.list_drift_observations()
            observations = [
                {
                    "calibrated_probability": o.calibrated_probability,
                    "zone": o.zone,
                    "inputs": o.inputs,
                }
                for o in obs_rows
            ]
            raw_md = os.getenv("MODEL_DIR", "").strip()
            model_dir = (PROJECT_ROOT / raw_md).resolve() if raw_md else None
            min_samples = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
            report = compute_drift_report(
                reference=load_drift_reference(model_dir, PROJECT_ROOT),
                observations=observations,
                min_samples=min_samples,
                warn_threshold=PSI_WARN_THRESHOLD,
                alert_threshold=PSI_ALERT_THRESHOLD,
            )
            print(f"Drift status: {report['status']} (samples={report['sample_size']}, min={report['min_samples']})")
            print(f"Policy: {report['policy_rule_id']} warn>={report['warn_threshold']} alert>={report['alert_threshold']}")
            print(f"Note: {report['demo_caveat']}")
            if report.get("score_drift"):
                sd = report["score_drift"]
                print(f"  {'calibrated_probability':28s} PSI={sd['psi']:7.4f} status={sd['status']} n={sd['sample_size']}")
            for f in report.get("features") or []:
                print(f"  {f['name']:28s} PSI={f['psi']:7.4f} status={f['status']} n={f['sample_size']} missing={f['missing_count']}")
            return 0

        if args.command == "purge-demo-data":
            demo_mode = os.getenv("DEMO_MODE", "true").strip().lower() in _TRUE_VALUES
            deleted_ids = purge_demo_records(
                repo,
                demo_mode=demo_mode,
                yes_i_am_sure=bool(args.yes_i_am_sure),
                db_url=db_url,
                schema=schema,
            )
            print(f"Purged {len(deleted_ids)} demo application(s) and checkpoints in schema {schema!r}.")
            return 0

        if args.command == "purge-expired":
            raw_days = args.days if args.days is not None else int(os.getenv("DOCUMENT_RETENTION_DAYS", "0").strip() or "0")
            purged_count = purge_expired_records(
                repo,
                retention_days=raw_days,
                schema=schema,
            )
            print(f"Purged bytes for {purged_count} expired document(s) in schema {schema!r}.")
            return 0

        return 1
    finally:
        pool.close()


if __name__ == "__main__":
    raise SystemExit(main())
