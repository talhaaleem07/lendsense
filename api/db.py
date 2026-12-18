"""Neon Postgres psycopg_pool management, checkpointer pool, and PooledPolicyStore."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from pathlib import Path
import re
import threading
from typing import Any, Callable, Iterator, TypeVar
import weakref

from langgraph.checkpoint.postgres import PostgresSaver
from pgvector.psycopg import register_vector
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.policy_store import (
    DEFAULT_TABLE_NAME,
    DatabaseConnectionError,
    PostgresPolicyStore,
    load_database_url,
    redact_db_secrets,
)

T = TypeVar("T")

_CLOSED_ERROR_MARKERS: tuple[str, ...] = (
    "operationalerror",
    "interfaceerror",
    "closed",
    "eof",
    "broken",
    "reset",
    "terminated",
    "ssl",
    "pooltimeout",
    "consuming input failed",
    "server closed the connection",
)


def configure_pgvector_connection(conn: Any) -> None:
    """Register pgvector codecs once when a physical connection is opened."""
    register_vector(conn)


def is_connection_closed_error(exc: BaseException) -> bool:
    """Return True if an exception represents a closed, broken, or timed-out DB connection."""
    if isinstance(
        exc,
        (
            psycopg.OperationalError,
            psycopg.InterfaceError,
            ConnectionError,
            BrokenPipeError,
            EOFError,
        ),
    ):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _CLOSED_ERROR_MARKERS)


def create_neon_pool(
    db_url: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 4,
    max_idle: float = 180.0,
    max_lifetime: float = 1800.0,
    timeout: float = 15.0,
    check: Callable[[Any], None] | None = None,
    env_path: Path | None = None,
) -> ConnectionPool:
    """Construct a psycopg_pool ConnectionPool configured for Neon Postgres + pgvector.

    Never logs or includes the connection string in exceptions.
    """
    conninfo = db_url if db_url is not None else load_database_url(env_path=env_path)
    try:
        return ConnectionPool(
            conninfo=conninfo,
            min_size=min_size,
            max_size=max_size,
            open=False,
            configure=configure_pgvector_connection,
            check=check,
            max_idle=max_idle,
            max_lifetime=max_lifetime,
            timeout=timeout,
            kwargs={
                "connect_timeout": 15,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
        )
    except Exception as exc:
        safe_msg = redact_db_secrets(str(exc), conninfo)
        raise DatabaseConnectionError(
            f"Failed to initialize Postgres connection pool ({type(exc).__name__}): {safe_msg}"
        ) from None


def create_app_pool(
    db_url: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 6,
    max_idle: float = 180.0,
    max_lifetime: float = 1800.0,
    timeout: float = 15.0,
    check: Callable[[Any], None] | None = ConnectionPool.check_connection,
    env_path: Path | None = None,
) -> ConnectionPool:
    """Construct a psycopg_pool ConnectionPool for PostgresRepository transactions."""
    conninfo = db_url if db_url is not None else load_database_url(env_path=env_path)
    try:
        return ConnectionPool(
            conninfo=conninfo,
            min_size=min_size,
            max_size=max_size,
            open=False,
            check=check,
            max_idle=max_idle,
            max_lifetime=max_lifetime,
            timeout=timeout,
            kwargs={
                "connect_timeout": 15,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
        )
    except Exception as exc:
        safe_msg = redact_db_secrets(str(exc), conninfo)
        raise DatabaseConnectionError(
            f"Failed to initialize application Postgres pool ({type(exc).__name__}): {safe_msg}"
        ) from None


_SCHEMA_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_CHECKPOINT_TABLE_RE = re.compile(
    r"(?<![.\w])(checkpoint_migrations|checkpoints|checkpoint_blobs|checkpoint_writes)(?![\w])"
)


def validate_schema_name(schema: str) -> str:
    """Validate target Postgres schema name and strictly forbid 'public'."""
    cleaned = schema.strip()
    if not _SCHEMA_NAME_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Postgres schema identifier: {schema!r}")
    if cleaned.lower() == "public":
        raise ValueError("Refusing to run application migrations in the 'public' schema.")
    if cleaned.lower().startswith("pg_"):
        raise ValueError(f"Refusing reserved Postgres system schema: {schema!r}")
    return cleaned


def qualify_checkpoint_sql(query: Any, schema: str) -> Any:
    """Schema-qualify LangGraph PostgresSaver tables so PgBouncer search_path never leaks."""
    target = validate_schema_name(schema)
    if isinstance(query, str):
        return _CHECKPOINT_TABLE_RE.sub(rf"{target}.\1", query)
    return query


class _SchemaQualifiedCursor:
    """Cursor proxy that prefixes LangGraph checkpoint tables with an explicit schema."""

    def __init__(self, cur: Any, schema: str) -> None:
        self._cur = cur
        self._schema = validate_schema_name(schema)

    def execute(self, query: Any, *args: Any, **kwargs: Any) -> Any:
        return self._cur.execute(qualify_checkpoint_sql(query, self._schema), *args, **kwargs)

    def executemany(self, query: Any, *args: Any, **kwargs: Any) -> Any:
        return self._cur.executemany(qualify_checkpoint_sql(query, self._schema), *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cur, name)


class SchemaPostgresSaver(PostgresSaver):
    """PostgresSaver isolated to an explicit schema via query qualification (PgBouncer-safe)."""

    def __init__(self, conn: Any, *, schema: str = "app", **kwargs: Any) -> None:
        super().__init__(conn, **kwargs)
        self.schema = validate_schema_name(schema)

    @contextmanager
    def _cursor(self, *, pipeline: bool = False) -> Iterator[Any]:
        with super()._cursor(pipeline=pipeline) as cur:
            yield _SchemaQualifiedCursor(cur, self.schema)


def create_checkpoint_pool(
    db_url: str | None = None,
    *,
    schema: str = "app",
    min_size: int = 1,
    max_size: int = 4,
    max_idle: float = 180.0,
    max_lifetime: float = 1800.0,
    timeout: float = 15.0,
    check: Callable[[Any], None] | None = ConnectionPool.check_connection,
    env_path: Path | None = None,
) -> ConnectionPool:
    """Construct a dedicated autocommit + dict_row pool for SchemaPostgresSaver."""
    validate_schema_name(schema)
    conninfo = db_url if db_url is not None else load_database_url(env_path=env_path)

    try:
        return ConnectionPool(
            conninfo=conninfo,
            min_size=min_size,
            max_size=max_size,
            open=False,
            check=check,
            max_idle=max_idle,
            max_lifetime=max_lifetime,
            timeout=timeout,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "connect_timeout": 15,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
        )
    except Exception as exc:
        safe_msg = redact_db_secrets(str(exc), conninfo)
        raise DatabaseConnectionError(
            f"Failed to initialize Postgres checkpointer pool ({type(exc).__name__}): {safe_msg}"
        ) from None


class PooledPolicyStore(PostgresPolicyStore):
    """PostgresPolicyStore subclass acquiring connections from a shared pool.

    Overrides only connection acquisition and adds one transparent retry when an
    idle Neon connection was closed before reuse.
    """

    def __init__(
        self,
        *,
        pool: Any,
        table_name: str = DEFAULT_TABLE_NAME,
    ) -> None:
        super().__init__(db_url="", table_name=table_name, env_path=None)
        self._pool = pool
        self._tls = threading.local()
        self._registered_conns: weakref.WeakSet[Any] = weakref.WeakSet()

    @contextmanager
    def _connect(self, *, register_vec: bool = True) -> Iterator[Any]:
        """Borrow a connection from the pool, register pgvector if needed, and flag stale errors."""
        self._tls.last_closed_error = False
        try:
            with self._pool.connection() as conn:
                if getattr(conn, "closed", False) or getattr(conn, "broken", False):
                    self._tls.last_closed_error = True
                    with suppress(Exception):
                        conn.close()
                    raise psycopg.OperationalError("Pooled connection was already closed.")

                if register_vec and isinstance(conn, psycopg.Connection):
                    if conn not in self._registered_conns:
                        register_vector(conn)
                        self._registered_conns.add(conn)

                try:
                    yield conn
                except Exception as exc:
                    if is_connection_closed_error(exc):
                        self._tls.last_closed_error = True
                        with suppress(Exception):
                            conn.close()
                    raise
        except Exception as exc:
            if is_connection_closed_error(exc):
                self._tls.last_closed_error = True
            raise

    def _run_with_retry(self, fn: Callable[[], T]) -> T:
        """Execute a store operation with one automatic retry on a closed-connection error."""
        self._tls.last_closed_error = False
        try:
            return fn()
        except Exception as exc:
            was_closed = bool(getattr(self._tls, "last_closed_error", False))
            if was_closed or is_connection_closed_error(exc):
                self._tls.last_closed_error = False
                return fn()
            raise

    def get_existing_hashes(self) -> dict[str, tuple[str, str]]:
        return self._run_with_retry(super().get_existing_hashes)

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        tag_filter: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return self._run_with_retry(
            lambda: super(PooledPolicyStore, self).search(
                query_vector, k=k, tag_filter=tag_filter
            )
        )

    def get_stats(self) -> dict[str, Any]:
        return self._run_with_retry(super().get_stats)
