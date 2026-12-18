"""Password hashing (scrypt), HS256 JWT tokens, revocation cache, and policy RBAC."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import os
import threading
import time
from typing import Any, Callable, Iterable
import uuid

import jwt
from jwt import InvalidTokenError

from api.errors import APIError

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_KEYLEN = 32
SCRYPT_SALT_LEN = 16
SCRYPT_MAXMEM = 32 * 1024 * 1024
MIN_PASSWORD_LEN = 12
MAX_PASSWORD_LEN = 128

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "lendsense-api"
JWT_AUDIENCE = "lendsense-officers"
JWT_LEEWAY_SECONDS = 10
VALID_ROLES: tuple[str, ...] = ("officer", "senior_officer", "admin")


class UnauthorizedError(APIError):
    """401 error carrying Bearer challenge details."""

    status_code = 401
    code = "unauthorized"

    def __init__(self, message: str = "Authentication required.", *, reason: str = "unauthorized") -> None:
        super().__init__(message, status_code=401, code="unauthorized")
        self.reason = reason


class ForbiddenError(APIError):
    """403 error for role or privilege violations."""

    status_code = 403
    code = "forbidden"


def validate_password_policy(password: str) -> str:
    """Validate password length and control-character constraints."""
    if not isinstance(password, str) or "\x00" in password:
        raise ValueError("Invalid password format.")
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    if len(password) > MAX_PASSWORD_LEN:
        raise ValueError(f"Password must not exceed {MAX_PASSWORD_LEN} characters.")
    return password


def hash_password(password: str) -> str:
    """Hash password with hashlib.scrypt (N=2^14, r=8, p=1, 16-byte random salt)."""
    validate_password_policy(password)
    salt = os.urandom(SCRYPT_SALT_LEN)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_KEYLEN,
        maxmem=SCRYPT_MAXMEM,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against self-describing scrypt hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    if "\x00" in password or len(password) > MAX_PASSWORD_LEN:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected_dk = base64.urlsafe_b64decode(parts[5].encode("ascii"))
    except Exception:
        return False
    if n_val <= 1 or r_val <= 0 or p_val <= 0 or not salt or not expected_dk:
        return False
    try:
        computed = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected_dk),
            maxmem=SCRYPT_MAXMEM,
        )
    except ValueError:
        return False
    return hmac.compare_digest(computed, expected_dk)


_DUMMY_SCRYPT_HASH = hash_password("lendsense-dummy-timing-equalizer-2026")


def dummy_password_verify(password: str) -> bool:
    """Run constant-cost scrypt verification for unknown usernames to prevent timing leaks."""
    verify_password(password if len(password) <= MAX_PASSWORD_LEN else "x" * 16, _DUMMY_SCRYPT_HASH)
    return False


@dataclass(frozen=True)
class TokenClaims:
    """Validated claims extracted from a verified HS256 JWT."""

    sub: str
    role: str
    jti: str
    iat: int
    exp: int


def create_access_token(
    *,
    subject: str,
    role: str,
    secret: str,
    ttl_minutes: int = 30,
    clock: Callable[[], float] = time.time,
) -> tuple[str, str, int, datetime]:
    """Sign an HS256 JWT access token with strict issuer, audience, jti, and exp."""
    if len(secret) < 32:
        raise ValueError("JWT_SECRET must be at least 32 characters.")
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported officer role: {role!r}")
    now_ts = int(clock())
    ttl_seconds = max(1, int(ttl_minutes) * 60)
    exp_ts = now_ts + ttl_seconds
    jti = str(uuid.uuid4())
    payload = {
        "sub": subject,
        "role": role,
        "jti": jti,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": now_ts,
        "exp": exp_ts,
    }
    token = jwt.encode(payload, secret, algorithm=JWT_ALGORITHM)
    expires_at = datetime.fromtimestamp(exp_ts, tz=timezone.utc)
    return token, jti, ttl_seconds, expires_at


def decode_access_token(
    token: str,
    *,
    secret: str,
    clock: Callable[[], float] = time.time,
) -> TokenClaims:
    """Verify HS256 JWT strictly (rejecting alg='none', wrong algs, iss, aud, or expired tokens)."""
    if len(secret) < 32:
        raise UnauthorizedError("Invalid authentication configuration.", reason="invalid_config")
    try:
        header = jwt.get_unverified_header(token)
    except InvalidTokenError:
        raise UnauthorizedError("Invalid authentication token.", reason="malformed_token") from None

    alg = header.get("alg")
    if alg != JWT_ALGORITHM:
        raise UnauthorizedError("Invalid authentication token.", reason="invalid_algorithm")

    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
            options={
                "verify_signature": True,
                "verify_exp": False,
                "verify_iat": False,
                "verify_iss": True,
                "verify_aud": True,
                "require": ["sub", "role", "jti", "iat", "exp", "iss", "aud"],
            },
        )
    except InvalidTokenError:
        raise UnauthorizedError("Invalid authentication token.", reason="invalid_token") from None

    try:
        exp_ts = int(claims["exp"])
        iat_ts = int(claims["iat"])
    except (TypeError, ValueError):
        raise UnauthorizedError("Invalid authentication token.", reason="invalid_claims") from None

    now_ts = float(clock())
    if now_ts > float(exp_ts) + JWT_LEEWAY_SECONDS:
        raise UnauthorizedError("Authentication token expired.", reason="token_expired")
    if float(iat_ts) > now_ts + JWT_LEEWAY_SECONDS:
        raise UnauthorizedError("Invalid authentication token.", reason="token_not_yet_valid")

    sub = str(claims.get("sub") or "").strip()
    jti = str(claims.get("jti") or "").strip()
    role = str(claims.get("role") or "").strip()
    if not sub or not jti or role not in VALID_ROLES:
        raise UnauthorizedError("Invalid authentication token.", reason="invalid_claims")

    return TokenClaims(sub=sub, role=role, jti=jti, iat=iat_ts, exp=exp_ts)


class RevocationCache:
    """Bounded in-memory cache of revoked JWT IDs avoiding repeated DB hits for recent logouts."""

    def __init__(self, max_entries: int = 10_000, *, clock: Callable[[], float] = time.time) -> None:
        self._max_entries = max(1, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, float] = OrderedDict()

    def mark_revoked(self, jti: str, expires_at_ts: float) -> None:
        with self._lock:
            self._entries[jti] = float(expires_at_ts)
            self._entries.move_to_end(jti)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def is_cached_revoked(self, jti: str) -> bool:
        now_ts = float(self._clock())
        with self._lock:
            exp_ts = self._entries.get(jti)
            if exp_ts is None:
                return False
            if now_ts > exp_ts + JWT_LEEWAY_SECONDS:
                self._entries.pop(jti, None)
                return False
            self._entries.move_to_end(jti)
            return True


@dataclass(frozen=True)
class AuthenticatedOfficer:
    """Authenticated caller identity extracted from a validated JWT and DB officer record."""

    officer_id: str
    username: str
    role: str
    jti: str
    exp: int


def require_officer_roles(officer: AuthenticatedOfficer, allowed_roles: Iterable[str]) -> AuthenticatedOfficer:
    """Enforce endpoint-level role membership."""
    allowed = tuple(allowed_roles)
    if officer.role not in allowed:
        raise ForbiddenError(f"Role {officer.role!r} is not permitted for this operation.")
    return officer


def authorize_decision_submission(
    officer: AuthenticatedOfficer,
    *,
    app_status: str,
    action: str,
    score_payload: dict[str, Any],
) -> None:
    """Enforce conservative policy-derived RBAC for underwriting decisions (Sections 8 & 10).

    Rules relied upon:
    - R-1.4 / R-8.1: Admin accounts manage officers/audit verification and never decide loans.
    - R-8.3 / R-10.2: Second/final review on high-value declines (> PKR 1.5M), material income
      misstatement (R-4.6), or prompt-injection quarantine (R-4.8) requires senior_officer.
    - R-10.1: Only senior_officer may approve exceptions to R-3.1 (tenure) or R-3.5 (DBR <= 50%).
    - R-8.2: Standard officers may submit first decisions (and R-5.1/R-5.2 zone overrides).
    """
    if officer.role == "admin":
        raise ForbiddenError(
            "Admin accounts cannot submit underwriting decisions (R-1.4)."
        )
    if officer.role not in ("officer", "senior_officer"):
        raise ForbiddenError("Insufficient role to submit underwriting decision.")

    if officer.role == "senior_officer":
        return

    # officer role restrictions (conservative policy enforcement)
    if app_status == "awaiting_second_review":
        raise ForbiddenError(
            "Final sign-off on four-eyes or escalated cases requires senior_officer role (R-8.3, R-10.2)."
        )

    flags = {str(f.get("flag", "")) for f in (score_payload.get("flags") or [])}
    rule_ids = {str(r) for r in (score_payload.get("applicable_rule_ids") or [])}
    recommendation = str(score_payload.get("recommendation") or "")
    requires_second = bool(score_payload.get("requires_second_review", False))

    if recommendation == "escalate_senior_review" and not requires_second:
        raise ForbiddenError(
            "Escalated applications require senior_officer review (R-10.2)."
        )

    if action == "approve":
        if "injection_present" in flags or recommendation == "escalate_senior_review":
            raise ForbiddenError(
                "Approving quarantined or escalated applications requires senior_officer role (R-10.2)."
            )
        if {"R-3.1", "R-3.5"} & rule_ids:
            raise ForbiddenError(
                "Granting an exception to tenure (R-3.1) or DBR (R-3.5) requires senior_officer role (R-10.1)."
            )
