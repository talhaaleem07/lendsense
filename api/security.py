"""Password hashing (scrypt), HS256 JWT tokens, revocation cache, and policy RBAC."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from typing import Any, Callable, Iterable
import unicodedata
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
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 12
PASSWORD_REQUIRE_UPPERCASE = True
PASSWORD_REQUIRE_SPECIAL = True
PASSWORD_DENYLIST_ENABLED = True
LOGIN_MAX_PASSWORD_LEN = 128
# Backward-compatible aliases (use PasswordPolicyConfig for runtime enforcement)
MIN_PASSWORD_LEN = PASSWORD_MIN_LENGTH
MAX_PASSWORD_LEN = LOGIN_MAX_PASSWORD_LEN

# All printable ASCII punctuation characters defined in one place
PASSWORD_SPECIAL_CHARS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_PASSWORD_SPECIAL_SET = frozenset(PASSWORD_SPECIAL_CHARS)
_EMAIL_MAX_LENGTH = 254
_EMAIL_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)

# Built-in denylist of ~200 common passwords (stored lowercase; checked case-insensitively)
COMMON_PASSWORD_DENYLIST: frozenset[str] = frozenset(
    {
        "123456", "1234567", "12345678", "123456789", "1234567890", "0123456789",
        "11111111", "22222222", "33333333", "44444444", "55555555", "66666666",
        "77777777", "88888888", "99999999", "00000000", "12341234", "12344321",
        "87654321", "987654321", "password", "password1", "password12", "password123",
        "password!", "password1!", "password@1", "password#1", "p@ssword", "p@ssw0rd",
        "p@ssword1", "p@ssw0rd1", "passw0rd", "passw0rd!", "pass1234", "pass1234!",
        "qwerty", "qwertyui", "qwerty123", "qwerty123!", "qwerty!1", "qwert123",
        "1q2w3e4r", "1q2w3e4r5t", "1qaz2wsx", "1qaz@wsx", "zaq12wsx", "asdfghjk",
        "asdf1234", "zxcvbnm1", "admin123", "admin123!", "admin@123", "admin!123",
        "admin#123", "administrator", "root1234", "toor1234", "welcome1", "welcome1!",
        "welcome@1", "welcome12", "welcome123", "letmein1", "letmein!", "changeme",
        "changeme1", "changeme!", "default1", "trustno1", "monkey12", "dragon12",
        "baseball", "football", "iloveyou", "sunshine", "princess", "superman",
        "batman12", "master12", "michael1", "jordan23", "charlie1", "jessica1",
        "jennifer", "ashley12", "daniel12", "matthew1", "andrew12", "robert12",
        "thomas12", "anthony1", "william1", "joshua12", "george12", "joseph12",
        "summer12", "summer2024", "summer2025", "summer2026", "winter12", "winter2025",
        "winter2026", "spring12", "autumn12", "january1", "february", "november",
        "december", "pakistan", "pakistan1", "karachi1", "lahore12", "islamabad",
        "lendsense", "lendsense1", "lendsense!", "officer1", "officer1!", "senior1!",
        "underwriter", "finance1", "banking1", "credit12", "loan1234", "test1234",
        "test1234!", "test@123", "testing1", "testing!", "demo1234", "demo1234!",
        "demo@123", "sample12", "guest123", "user1234", "user@123", "login123",
        "signin12", "secret12", "secret!1", "private1", "access12", "security",
        "system12", "server12", "oracle12", "postgres", "database", "company1",
        "office12", "business", "manager1", "director", "platinum", "diamond1",
        "emerald1", "sapphire", "freedom1", "victory1", "success1", "phoenix1",
        "thunder1", "rainbow1", "starwars", "avengers", "metallica", "nirvana1",
        "chelsea1", "arsenal1", "liverpool", "barcelona", "madrid12", "cricket1",
        "abcd1234", "abc12345", "abcdef12", "abcdefgh", "a1b2c3d4", "aa123456",
        "pass@123", "pass!123", "pwd12345", "temp1234", "temp1234!", "temp@123",
        "newpass1", "newpass!", "reset123", "reset!12", "init1234", "setup123",
        "qwerty@1", "hello123", "hello!12", "world123", "happy123", "lucky123",
        "golden12", "silver12", "coffee12", "google12", "github12", "vercel12",
    }
)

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


class PasswordPolicyViolation(ValueError):
    """Password policy violation carrying a machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PasswordPolicyConfig:
    """Configurable password creation/change policy."""

    min_length: int = PASSWORD_MIN_LENGTH
    max_length: int = PASSWORD_MAX_LENGTH
    require_uppercase: bool = PASSWORD_REQUIRE_UPPERCASE
    require_special: bool = PASSWORD_REQUIRE_SPECIAL
    denylist_enabled: bool = PASSWORD_DENYLIST_ENABLED
    special_chars: str = PASSWORD_SPECIAL_CHARS


def normalize_and_validate_email(raw: Any) -> str:
    """Normalize (NFKC, trim, lowercase) and validate an officer email address."""
    if not isinstance(raw, str):
        raise ValueError("Email must be a string.")
    if _EMAIL_CONTROL_RE.search(raw):
        raise ValueError("Email must not contain control characters.")
    normalized = unicodedata.normalize("NFKC", raw).strip().lower()
    if not normalized:
        raise ValueError("Email is required.")
    if len(normalized) > _EMAIL_MAX_LENGTH:
        raise ValueError(f"Email must not exceed {_EMAIL_MAX_LENGTH} characters.")
    if any(ch.isspace() for ch in normalized):
        raise ValueError("Email must not contain whitespace.")
    if normalized.count("@") != 1:
        raise ValueError("Invalid email address format.")
    local_part, domain_part = normalized.split("@", 1)
    if not local_part or len(local_part) > 64 or ".." in local_part or ".." in domain_part:
        raise ValueError("Invalid email address format.")
    if not _EMAIL_RE.fullmatch(normalized):
        raise ValueError("Invalid email address format.")
    return normalized


def validate_password_policy(
    password: str,
    *,
    policy: PasswordPolicyConfig | None = None,
) -> str:
    """Validate password creation/change rules without echoing the password."""
    cfg = policy or PasswordPolicyConfig()
    if not isinstance(password, str) or "\x00" in password or any(ord(ch) < 32 or ord(ch) == 127 for ch in password):
        raise PasswordPolicyViolation("invalid_format", "Invalid password format.")
    if len(password) < cfg.min_length:
        raise PasswordPolicyViolation(
            "too_short",
            f"Password must be at least {cfg.min_length} characters long.",
        )
    if len(password) > cfg.max_length:
        raise PasswordPolicyViolation(
            "too_long",
            f"Password must not exceed {cfg.max_length} characters.",
        )
    if cfg.require_uppercase and not any("A" <= ch <= "Z" for ch in password):
        raise PasswordPolicyViolation(
            "missing_uppercase",
            "Password must include at least one uppercase letter (A-Z).",
        )
    special_set = frozenset(cfg.special_chars) if cfg.special_chars != PASSWORD_SPECIAL_CHARS else _PASSWORD_SPECIAL_SET
    if cfg.require_special and not any(ch in special_set for ch in password):
        raise PasswordPolicyViolation(
            "missing_special",
            "Password must include at least one special character.",
        )
    if cfg.denylist_enabled and password.lower() in COMMON_PASSWORD_DENYLIST:
        raise PasswordPolicyViolation(
            "common_password",
            "Password is too common; choose a less predictable password.",
        )
    return password


def _hash_password_raw(password: str) -> str:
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


def hash_password(password: str, *, policy: PasswordPolicyConfig | None = None) -> str:
    """Hash password with hashlib.scrypt (N=2^14, r=8, p=1, 16-byte random salt)."""
    validate_password_policy(password, policy=policy)
    return _hash_password_raw(password)


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against self-describing scrypt hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    if "\x00" in password or len(password) > LOGIN_MAX_PASSWORD_LEN:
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


_DUMMY_SCRYPT_HASH = _hash_password_raw("lendsense-dummy-timing-equalizer-2026")


def dummy_password_verify(password: str) -> bool:
    """Run constant-cost scrypt verification for unknown emails to prevent timing leaks."""
    verify_password(password if len(password) <= LOGIN_MAX_PASSWORD_LEN else "x" * 16, _DUMMY_SCRYPT_HASH)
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
    email: str
    full_name: str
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


def hash_user_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest of an invite/reset token (never store raw tokens)."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_user_token() -> tuple[str, str]:
    """Generate a 32-byte urlsafe single-use token and its SHA-256 hex digest."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_user_token(raw)


def constant_time_token_hash_match(a: str, b: str) -> bool:
    """Compare two token SHA-256 hex digests in constant time."""
    return hmac.compare_digest(a.encode("ascii"), b.encode("ascii"))
