"""Bounded in-process sliding-window rate limiter and proxy-aware client IP helper."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import ipaddress
import math
import threading
import time
from typing import Callable

from fastapi import Request


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a single sliding-window rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding-window limiter with LRU key bound and injectable clock."""

    def __init__(
        self,
        *,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_keys = max(1, int(max_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._windows: OrderedDict[str, deque[float]] = OrderedDict()

    def check_and_hit(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: float = 60.0,
    ) -> RateLimitDecision:
        """Record a hit if below `limit` within `window_seconds`; otherwise return retry-after."""
        if limit <= 0:
            return RateLimitDecision(
                allowed=False,
                limit=limit,
                remaining=0,
                retry_after_seconds=max(1, math.ceil(window_seconds)),
            )

        now = float(self._clock())
        cutoff = now - float(window_seconds)

        with self._lock:
            dq = self._windows.get(key)
            if dq is None:
                dq = deque()
                self._windows[key] = dq
            else:
                self._windows.move_to_end(key)

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                oldest = dq[0]
                retry_after = max(1, math.ceil((oldest + float(window_seconds)) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            dq.append(now)
            while len(self._windows) > self._max_keys:
                self._windows.popitem(last=False)

            remaining = max(0, limit - len(dq))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                retry_after_seconds=0,
            )

    def tracked_key_count(self) -> int:
        with self._lock:
            return len(self._windows)


def _is_valid_ip(candidate: str) -> bool:
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def extract_client_ip(
    request: Request,
    *,
    trust_proxy: bool = False,
    gateway_verified: bool = False,
) -> str:
    """Resolve client IP for rate limiting.

    - When ``gateway_verified`` is True (request carried a valid ``X-Gateway-Key`` from
      the trusted BFF), ``X-Client-IP`` is used if valid so visitors do not share one
      egress IP bucket. Callers without the valid key can never choose ``X-Client-IP``.
    - Otherwise, when ``trust_proxy`` is False (default), X-Forwarded-For is ignored.
    - When ``trust_proxy`` is True, the right-most valid IP in X-Forwarded-For is used.
    """
    if gateway_verified:
        forwarded_client = request.headers.get("x-client-ip", "").strip()
        if forwarded_client and _is_valid_ip(forwarded_client):
            return forwarded_client

    socket_ip = request.client.host if request.client and request.client.host else "unknown"
    if not trust_proxy:
        return socket_ip

    xff = request.headers.get("x-forwarded-for", "").strip()
    if not xff:
        return socket_ip

    hops = [part.strip() for part in xff.split(",") if part.strip()]
    for candidate in reversed(hops):
        if _is_valid_ip(candidate):
            return candidate
    return socket_ip
