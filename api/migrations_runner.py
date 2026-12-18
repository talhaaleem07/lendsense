"""Lightweight checksum-verified Postgres SQL migration and checkpointer setup runner."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from api.db import SchemaPostgresSaver, validate_schema_name
from src.policy_store import load_database_url, redact_db_secrets

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class MigrationChecksumError(RuntimeError):
    """Raised when an already-applied migration SQL file changed on disk."""


def list_migration_files(migrations_dir: Path = MIGRATIONS_DIR) -> list[Path]:
    """Return ordered *.sql migration files."""
    if not migrations_dir.exists():
        return []
    return sorted(p for p in migrations_dir.iterdir() if p.is_file() and p.suffix == ".sql")


def migration_checksum(sql_bytes: bytes) -> str:
    """Compute SHA-256 checksum of normalized SQL text (LF line endings)."""
    normalized = sql_bytes.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def run_migrations(
    *,
    db_url: str | None = None,
    schema: str = "app",
    migrations_dir: Path = MIGRATIONS_DIR,
    setup_checkpointer: bool = True,
) -> dict[str, Any]:
    """Apply pending SQL migrations to `schema`, verify checksums, and setup PostgresSaver."""
    target_schema = validate_schema_name(schema)
    conninfo = db_url if db_url is not None else load_database_url()
    files = list_migration_files(migrations_dir)

    applied_now: list[str] = []
    already_applied: list[str] = []

    try:
        with psycopg.connect(conninfo, connect_timeout=15) as conn:
            with conn.transaction():
                conn.execute(f"CREATE SCHEMA IF NOT EXISTS {target_schema}")
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {target_schema}.schema_migrations (
                        version TEXT PRIMARY KEY,
                        checksum TEXT NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )

            existing_rows = conn.execute(
                f"SELECT version, checksum FROM {target_schema}.schema_migrations ORDER BY version"
            ).fetchall()
            existing = {row[0]: row[1] for row in existing_rows}

            for sql_file in files:
                version = sql_file.name
                raw_bytes = sql_file.read_bytes()
                checksum = migration_checksum(raw_bytes)
                if version in existing:
                    if existing[version] != checksum:
                        raise MigrationChecksumError(
                            f"Migration {version!r} checksum mismatch against {target_schema}.schema_migrations."
                        )
                    already_applied.append(version)
                    continue

                rendered_sql = raw_bytes.decode("utf-8").replace("{SCHEMA}", target_schema)
                with conn.transaction():
                    conn.execute(rendered_sql)
                    conn.execute(
                        f"INSERT INTO {target_schema}.schema_migrations (version, checksum) VALUES (%s, %s)",
                        (version, checksum),
                    )
                applied_now.append(version)

            table_rows = conn.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = %s
                ORDER BY tablename
                """,
                (target_schema,),
            ).fetchall()
            tables = [r[0] for r in table_rows]

        if setup_checkpointer:
            with psycopg.connect(
                conninfo,
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
                connect_timeout=15,
            ) as cp_conn:
                saver = SchemaPostgresSaver(cp_conn, schema=target_schema)
                saver.setup()
            with psycopg.connect(conninfo, connect_timeout=15) as conn:
                table_rows = conn.execute(
                    """
                    SELECT tablename
                    FROM pg_tables
                    WHERE schemaname = %s
                    ORDER BY tablename
                    """,
                    (target_schema,),
                ).fetchall()
                tables = [r[0] for r in table_rows]

        return {
            "schema": target_schema,
            "applied_now": applied_now,
            "already_applied": already_applied,
            "tables": tables,
        }
    except MigrationChecksumError:
        raise
    except Exception as exc:
        safe_msg = redact_db_secrets(str(exc), conninfo)
        raise RuntimeError(f"Migration failed ({type(exc).__name__}): {safe_msg}") from None


def drop_temp_schema(schema: str, *, db_url: str | None = None) -> None:
    """Drop a temporary test_*/smoke_* schema safely (forbids dropping 'app' or 'public')."""
    target_schema = validate_schema_name(schema)
    if not (target_schema.startswith("test_") or target_schema.startswith("smoke_")):
        raise ValueError(
            f"Refusing to drop non-temporary schema {target_schema!r}; only test_* and smoke_* allowed."
        )
    conninfo = db_url if db_url is not None else load_database_url()
    with psycopg.connect(conninfo, connect_timeout=15) as conn:
        with conn.transaction():
            conn.execute(f"DROP SCHEMA IF EXISTS {target_schema} CASCADE")
