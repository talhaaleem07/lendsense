"""Neon Postgres psycopg_pool management and pooled PolicyVectorStore subclass."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from pathlib import Path
import threading
from typing import Any, Callable, Iterator, TypeVar
import weakref

from pgvector.psycopg import register_vector
import psycopg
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
