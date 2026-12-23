"""Consistent ErrorResponse handlers, security headers, Request-ID middleware, and JSON logs."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
import re
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.llm import redact_secrets
from src.policy_store import redact_db_secrets

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_JWT_TOKEN_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}")
_BEARER_HEADER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_request_id_ctx: ContextVar[str] = ContextVar("lendsense_request_id", default="-")
API_LOGGER_NAME = "lendsense.api"

_NO_STORE_PREFIXES = ("/auth/", "/admin/")


def get_current_request_id() -> str:
    """Return the active request ID from contextvars."""
    return _request_id_ctx.get()


def sanitize_request_id(candidate: str | None) -> str:
    """Accept a safe client X-Request-ID or generate a fresh UUID4."""
    if candidate:
        trimmed = candidate.strip()
        if _REQUEST_ID_RE.fullmatch(trimmed):
            return trimmed
    return str(uuid.uuid4())


def scrub_sensitive_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, Postgres URLs, JWT secrets, and Bearer tokens from diagnostic strings."""
    env_secrets = [
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("DATABASE_URL", ""),
        os.getenv("JWT_SECRET", ""),
        os.getenv("API_GATEWAY_KEY", ""),
        os.getenv("ARTIFACTS_GITHUB_TOKEN", ""),
        os.getenv("DOCUMENT_ENCRYPTION_KEY", ""),
        os.getenv("DOCUMENT_ENCRYPTION_KEYRING", ""),
        os.getenv("AUDIT_PII_KEY", ""),
        os.getenv("SMTP_PASSWORD", ""),
        os.getenv("SMTP_USERNAME", ""),
        *[s for s in extra_secrets if s],
    ]
    cleaned = redact_db_secrets(
        text,
        db_url=os.getenv("DATABASE_URL") or None,
        extra_secrets=[s for s in env_secrets if s],
    )
    cleaned = redact_secrets(cleaned, [s for s in env_secrets if s])
    cleaned = re.sub(r"([?&]token=)[A-Za-z0-9_-]{16,}", r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _BEARER_HEADER_RE.sub("Bearer [REDACTED_TOKEN]", cleaned)
    cleaned = _JWT_TOKEN_RE.sub("[REDACTED_JWT]", cleaned)
    return cleaned


class JsonLogFormatter(logging.Formatter):
    """Structured JSON line formatter that excludes bodies/headers and scrubs secrets."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", get_current_request_id()),
            "message": scrub_sensitive_text(record.getMessage()),
        }
        for key in (
            "method",
            "path",
            "route_template",
            "role",
            "cold_start",
            "status",
            "latency_ms",
            "event",
            "reason",
        ):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload, ensure_ascii=False)


def configure_api_logging(level: str = "INFO") -> logging.Logger:
    """Configure JSON structured logging for the API without adding duplicate handlers."""
    logger = logging.getLogger(API_LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    has_json_handler = any(
        isinstance(getattr(h, "formatter", None), JsonLogFormatter) for h in logger.handlers
    )
    if not has_json_handler:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class APIError(Exception):
    """Base application exception mapped directly to ErrorResponse."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.message = message
        self.details = details
        self.headers = dict(headers or {})


class NotFoundError(APIError):
    status_code = 404
    code = "not_found"


class InvalidStateError(APIError):
    status_code = 409
    code = "invalid_state"


class ConflictError(APIError):
    status_code = 409
    code = "conflict"


class PayloadTooLargeError(APIError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(APIError):
    status_code = 415
    code = "unsupported_media_type"


class ValidationAPIError(APIError):
    status_code = 422
    code = "validation_error"


class DemoDocumentRejectedError(APIError):
    status_code = 422
    code = "demo_document_rejected"


class DocumentEncryptedError(APIError):
    status_code = 422
    code = "document_encrypted"


class DocumentActiveContentError(APIError):
    status_code = 422
    code = "document_active_content"


class DocumentNoTextError(APIError):
    status_code = 422
    code = "document_no_text"


class DocumentTooManyPagesError(APIError):
    status_code = 422
    code = "document_too_many_pages"


class DocumentQuotaExceededError(APIError):
    status_code = 422
    code = "document_quota_exceeded"


class DocumentScanRejectedError(APIError):
    status_code = 422
    code = "document_scan_rejected"


class DecisionRefusedError(APIError):
    status_code = 422
    code = "decision_refused"


class RateLimitError(APIError):
    """429 rate-limit / lockout response carrying Retry-After."""

    status_code = 429
    code = "rate_limited"

    def __init__(
        self,
        message: str = "Rate limit exceeded. Try again later.",
        *,
        retry_after: int = 60,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=429,
            code="rate_limited",
            details=details,
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )


class GatewayRequiredError(APIError):
    status_code = 403
    code = "gateway_required"


class DailyQuotaReachedError(APIError):
    status_code = 429
    code = "daily_quota_reached"

    def __init__(
        self,
        message: str = "The demo's daily assistant quota is used up; try again tomorrow (UTC).",
        *,
        retry_after: int = 3600,
    ) -> None:
        super().__init__(
            message,
            status_code=429,
            code="daily_quota_reached",
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )


class ServiceUnavailableError(APIError):
    status_code = 503
    code = "service_unavailable"


class ScoringTimeoutError(APIError):
    status_code = 504
    code = "timeout"


def _resolve_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        return str(req_id)
    ctx_id = get_current_request_id()
    if ctx_id and ctx_id != "-":
        return ctx_id
    return sanitize_request_id(request.headers.get("x-request-id"))


def build_error_payload(
    *,
    code: str,
    message: str,
    request_id: str,
    details: Any = None,
) -> dict[str, Any]:
    """Construct the canonical ErrorResponse JSON dictionary."""
    error_obj: dict[str, Any] = {
        "code": code,
        "message": scrub_sensitive_text(message),
        "request_id": request_id,
    }
    if details is not None:
        error_obj["details"] = details
    return {"error": error_obj}


def _needs_no_store(path: str) -> bool:
    if path.startswith(_NO_STORE_PREFIXES):
        return True
    if path.startswith("/applications/") and path.endswith("/review"):
        return True
    return False


def _security_headers_for_path(path: str) -> list[tuple[bytes, bytes]]:
    headers: list[tuple[bytes, bytes]] = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
    ]
    if _needs_no_store(path):
        headers.append((b"cache-control", b"no-store"))
    return headers


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: Any = None,
    extra_headers: dict[str, str] | None = None,
    path: str = "",
) -> JSONResponse:
    headers: dict[str, str] = {
        "X-Request-ID": request_id,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
    }
    if _needs_no_store(path):
        headers["Cache-Control"] = "no-store"
    if status_code == 401:
        headers.setdefault("WWW-Authenticate", "Bearer")
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content=build_error_payload(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        ),
        headers=headers,
    )


class RequestIDLoggingMiddleware:
    """ASGI middleware setting X-Request-ID, gateway enforcement, security headers, and JSON logs."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        logger: logging.Logger | None = None,
        require_gateway_key: bool = False,
        api_gateway_key: str = "",
        process_started_at: float | None = None,
    ) -> None:
        self.app = app
        self.logger = logger or logging.getLogger(API_LOGGER_NAME)
        self.require_gateway_key = bool(require_gateway_key)
        self.api_gateway_key = api_gateway_key
        self.process_started_at = (
            process_started_at if process_started_at is not None else time.monotonic()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        import hmac as _hmac

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        raw_headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        client_req_id = raw_headers.get(b"x-request-id", b"").decode("latin-1") or None
        req_id = sanitize_request_id(client_req_id)

        state = scope.setdefault("state", {})
        state["request_id"] = req_id

        provided_gw_key = raw_headers.get(b"x-gateway-key", b"").decode("latin-1").strip()
        gw_verified = bool(
            self.api_gateway_key
            and provided_gw_key
            and _hmac.compare_digest(provided_gw_key, self.api_gateway_key)
        )
        state["gateway_verified"] = gw_verified

        token = _request_id_ctx.set(req_id)
        t0 = time.monotonic()
        cold_start = (t0 - self.process_started_at) < 60.0
        status_holder = {"status": 500}

        if self.require_gateway_key and not (method == "GET" and path == "/health") and not gw_verified:
            reason_code = "missing_gateway_key" if not provided_gw_key else "invalid_gateway_key"
            resp = _error_response(
                status_code=403,
                code="gateway_required",
                message="Direct API access requires a valid gateway key.",
                request_id=req_id,
                path=path,
            )
            status_holder["status"] = 403
            await resp(scope, receive, send)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.logger.warning(
                "gateway_rejected",
                extra={
                    "request_id": req_id,
                    "method": method,
                    "path": path,
                    "route_template": "gateway_guard",
                    "role": "anonymous",
                    "cold_start": cold_start,
                    "status": 403,
                    "latency_ms": latency_ms,
                    "event": "gateway_rejected",
                    "reason": reason_code,
                },
            )
            _request_id_ctx.reset(token)
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = int(message["status"])
                sec_headers = _security_headers_for_path(path)
                skip_names = {b"x-request-id"} | {k for k, _ in sec_headers}
                headers = [
                    (k, v)
                    for (k, v) in (message.get("headers") or [])
                    if k.lower() not in skip_names
                ]
                headers.append((b"x-request-id", req_id.encode("ascii")))
                headers.extend(sec_headers)
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            status_holder["status"] = 500
            raise
        finally:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            route_obj = scope.get("route")
            route_template = str(getattr(route_obj, "path", None) or "unmatched")
            role = str(state.get("officer_role") or "anonymous")
            app_obj = scope.get("app")
            app_state = getattr(app_obj, "state", None)
            svc = getattr(app_state, "services", None) if app_state is not None else None
            if svc is not None and getattr(svc, "latency_metrics", None) is not None:
                svc.latency_metrics.record(
                    route=route_template,
                    status=status_holder["status"],
                    latency_ms=latency_ms,
                    cold_start=cold_start,
                )
            self.logger.info(
                "http_request",
                extra={
                    "request_id": req_id,
                    "method": method,
                    "path": route_template,
                    "route_template": route_template,
                    "role": role,
                    "cold_start": cold_start,
                    "status": status_holder["status"],
                    "latency_ms": latency_ms,
                },
            )
            _request_id_ctx.reset(token)


def register_exception_handlers(app: FastAPI) -> None:
    """Register canonical ErrorResponse handlers on the FastAPI application."""

    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        req_id = _resolve_request_id(request)
        return _error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=req_id,
            details=exc.details,
            extra_headers=exc.headers,
            path=request.url.path,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = _resolve_request_id(request)
        flattened: list[dict[str, str]] = []
        for err in exc.errors():
            loc_parts = [str(part) for part in err.get("loc", ())]
            flattened.append(
                {
                    "field": ".".join(loc_parts),
                    "type": str(err.get("type", "validation_error")),
                    "message": scrub_sensitive_text(str(err.get("msg", "Invalid value."))),
                }
            )
        return _error_response(
            status_code=422,
            code="validation_error",
            message="Request validation failed.",
            request_id=req_id,
            details=flattened,
            path=request.url.path,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        req_id = _resolve_request_id(request)
        code_map = {
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            413: "payload_too_large",
            415: "unsupported_media_type",
            422: "validation_error",
            429: "rate_limited",
            503: "service_unavailable",
            504: "timeout",
        }
        code = code_map.get(exc.status_code, "http_error")
        msg = str(exc.detail) if exc.detail else "Request failed."
        return _error_response(
            status_code=exc.status_code,
            code=code,
            message=msg,
            request_id=req_id,
            extra_headers=dict(getattr(exc, "headers", None) or {}),
            path=request.url.path,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = _resolve_request_id(request)
        logger = logging.getLogger(API_LOGGER_NAME)
        logger.error(
            "unhandled_exception",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status": 500,
                "event": type(exc).__name__,
            },
        )
        return _error_response(
            status_code=500,
            code="internal_error",
            message="An unexpected internal error occurred.",
            request_id=req_id,
            path=request.url.path,
        )
