"""Consistent ErrorResponse handlers, Request-ID ASGI middleware, and JSON logging."""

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
_request_id_ctx: ContextVar[str] = ContextVar("lendsense_request_id", default="-")
API_LOGGER_NAME = "lendsense.api"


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


def scrub_sensitive_text(text: str) -> str:
    """Redact API keys and Postgres credentials from any diagnostic string."""
    env_secrets = [
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("DATABASE_URL", ""),
    ]
    cleaned = redact_db_secrets(
        text,
        db_url=os.getenv("DATABASE_URL") or None,
        extra_secrets=[s for s in env_secrets if s],
    )
    return redact_secrets(cleaned, [s for s in env_secrets if s])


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
        for key in ("method", "path", "status", "latency_ms", "event"):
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
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.message = message
        self.details = details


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


class DecisionRefusedError(APIError):
    status_code = 422
    code = "decision_refused"


class RateLimitError(APIError):
    """Reserved for Day 20 rate limiting."""

    status_code = 429
    code = "rate_limited"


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


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: Any = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=build_error_payload(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        ),
        headers={"X-Request-ID": request_id},
    )


class RequestIDLoggingMiddleware:
    """ASGI middleware setting X-Request-ID and emitting structured request logs."""

    def __init__(self, app: ASGIApp, *, logger: logging.Logger | None = None) -> None:
        self.app = app
        self.logger = logger or logging.getLogger(API_LOGGER_NAME)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = dict(scope.get("headers") or [])
        client_req_id = raw_headers.get(b"x-request-id", b"").decode("latin-1") or None
        req_id = sanitize_request_id(client_req_id)

        state = scope.setdefault("state", {})
        state["request_id"] = req_id

        token = _request_id_ctx.set(req_id)
        t0 = time.monotonic()
        status_holder = {"status": 500}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = int(message["status"])
                headers = list(message.get("headers") or [])
                headers = [
                    (k, v) for (k, v) in headers if k.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", req_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            # Let exception handler or ASGI error boundary produce response; never log bodies/secrets.
            status_holder["status"] = 500
            raise
        finally:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.logger.info(
                "http_request",
                extra={
                    "request_id": req_id,
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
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
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        req_id = _resolve_request_id(request)
        code_map = {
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
        )
