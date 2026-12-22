"""Global pytest configuration and offline network guard (Day 23).

Blocks any outbound socket connection to a non-loopback host during default
offline test runs (`RUN_DB_TESTS != "1"` and `RUN_LIVE_TESTS != "1"`).
Loopback (`127.0.0.1`, `::1`, `localhost`) remains allowed for TestClient,
local IPC, and localhost subprocess tests.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Any

import pytest

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"})


def _is_loopback_host(host: Any) -> bool:
    if host is None:
        return False
    text = str(host).strip().lower()
    if not text:
        return False
    if text in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _network_tests_enabled() -> bool:
    return (
        os.environ.get("RUN_DB_TESTS", "").strip() == "1"
        or os.environ.get("RUN_LIVE_TESTS", "").strip() == "1"
    )


@pytest.fixture(autouse=True, scope="session")
def block_non_loopback_network() -> Any:
    """Fail fast if any offline test attempts a non-loopback socket connection."""
    if _network_tests_enabled():
        yield
        return

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def _check_address(sock_family: int, address: Any) -> None:
        if _network_tests_enabled():
            return
        if sock_family not in (socket.AF_INET, socket.AF_INET6):
            return
        if isinstance(address, tuple) and len(address) >= 1:
            host = address[0]
            if _is_loopback_host(host):
                return
            raise RuntimeError(
                f"network access is blocked in tests (attempted connection to {host!r}; "
                "set RUN_DB_TESTS=1 or RUN_LIVE_TESTS=1 to opt in)"
            )

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        _check_address(self.family, address)
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        _check_address(self.family, address)
        return orig_connect_ex(self, address)

    def guarded_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
        if not _network_tests_enabled():
            host = address[0] if isinstance(address, tuple) and len(address) >= 1 else address
            if not _is_loopback_host(host):
                raise RuntimeError(
                    f"network access is blocked in tests (attempted connection to {host!r}; "
                    "set RUN_DB_TESTS=1 or RUN_LIVE_TESTS=1 to opt in)"
                )
        return orig_create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]
