"""Pluggable EmailSender implementations (console & stdlib STARTTLS SMTP) for P3 onboarding/recovery."""

from __future__ import annotations

from email.message import EmailMessage
import logging
import re
import smtplib
import ssl
from typing import Protocol
from urllib.parse import urlencode

_TOKEN_QUERY_RE = re.compile(r"([?&]token=)[^&\s]+")


def mask_token_in_link(link: str) -> str:
    """Mask the token query parameter in an invite/reset URL before logging."""
    return _TOKEN_QUERY_RE.sub(r"\1[REDACTED]", link)


def build_action_link(web_base_url: str, path: str, token: str) -> str:
    """Build an invite or reset URL strictly from configured WEB_BASE_URL (never request headers)."""
    base = web_base_url.rstrip("/")
    rel = path if path.startswith("/") else f"/{path}"
    return f"{base}{rel}?{urlencode({'token': token})}"


class EmailSender(Protocol):
    """Protocol for sending staff invite and password-reset emails."""

    def send_invite(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_hours: int,
    ) -> None: ...

    def send_password_reset(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_minutes: int,
    ) -> None: ...


class ConsoleEmailSender:
    """Log email dispatch; masks token in production and optionally shows in dev/demo."""

    def __init__(
        self,
        *,
        logger_name: str = "lendsense.api",
        unmask_in_dev: bool = False,
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._unmask_in_dev = unmask_in_dev

    def _emit(self, *, purpose: str, link: str, ttl_label: str) -> None:
        logged_link = link if self._unmask_in_dev else mask_token_in_link(link)
        self._logger.info(
            "email_dispatched purpose=%s link=%s ttl=%s",
            purpose,
            logged_link,
            ttl_label,
        )

    def send_invite(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_hours: int,
    ) -> None:
        del to_email, full_name
        self._emit(purpose="invite", link=link, ttl_label=f"{expires_hours}h")

    def send_password_reset(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_minutes: int,
    ) -> None:
        del to_email, full_name
        self._emit(purpose="reset", link=link, ttl_label=f"{expires_minutes}m")


class SmtpEmailSender:
    """Stdlib smtplib + STARTTLS sender (no third-party email packages)."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        username: str = "",
        password: str = "",
        from_addr: str = "no-reply@lendsense.example.test",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.from_addr = from_addr
        self.timeout_seconds = timeout_seconds

    def _send_message(self, *, to_email: str, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["From"] = self.from_addr
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)

        context = ssl.create_default_context()
        with smtplib.SMTP(self.host, self.port, timeout=self.timeout_seconds) as smtp:
            smtp.ehlo()
            smtp.starttls(context=context)
            smtp.ehlo()
            if self.username:
                smtp.login(self.username, self.password)
            smtp.send_message(msg)

    def send_invite(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_hours: int,
    ) -> None:
        body = (
            f"Hello {full_name or 'colleague'},\n\n"
            f"You have been invited to LendSense. Use this single-use link to set your password "
            f"(expires in {expires_hours} hours):\n\n{link}\n\n"
            "If you did not expect this invitation, please contact your administrator."
        )
        self._send_message(to_email=to_email, subject="LendSense Staff Invitation", body=body)

    def send_password_reset(
        self,
        *,
        to_email: str,
        full_name: str,
        link: str,
        expires_minutes: int,
    ) -> None:
        body = (
            f"Hello {full_name or 'colleague'},\n\n"
            f"A password reset was requested for your LendSense account. Use this single-use link "
            f"(expires in {expires_minutes} minutes):\n\n{link}\n\n"
            "If you did not request a reset, you can ignore this email."
        )
        self._send_message(to_email=to_email, subject="LendSense Password Reset", body=body)
