"""Ephemeral temporary slip file materialization, startup cleanup, and document scanner."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
from typing import Iterator, Protocol
import uuid


@contextmanager
def temp_slip_file(content: bytes, upload_dir: Path) -> Iterator[Path]:
    """Write PDF bytes to a temp UUID file under `upload_dir` and ALWAYS delete on exit."""
    target_dir = Path(upload_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    temp_path = (target_dir / f"{uuid.uuid4()}.pdf").resolve()
    temp_path.write_bytes(content)
    try:
        yield temp_path
    finally:
        temp_path.unlink(missing_ok=True)


def sweep_stale_temp_pdfs(upload_dir: Path) -> int:
    """Remove any leftover temporary *.pdf files in `upload_dir` at startup."""
    target_dir = Path(upload_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return 0
    removed = 0
    for item in target_dir.iterdir():
        if item.is_file() and item.suffix.lower() == ".pdf":
            try:
                item.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


@dataclass(frozen=True)
class ScanResult:
    """Outcome of a DocumentScanner check."""

    clean: bool
    reason: str = ""


class DocumentScanner(Protocol):
    """Interface for pre-storage malware/document scanning."""

    def scan(self, content: bytes, *, upload_dir: Path) -> ScanResult:
        """Scan document bytes; return clean=True if safe to store."""
        ...


class NullDocumentScanner:
    """Default no-op scanner when ANTIVIRUS_COMMAND is not configured."""

    def scan(self, content: bytes, *, upload_dir: Path) -> ScanResult:
        _ = (content, upload_dir)
        return ScanResult(clean=True)


class CommandDocumentScanner:
    """Optional external-command scanner (e.g. clamscan) using an ephemeral temp file."""

    def __init__(self, command: str, *, timeout_seconds: float = 15.0) -> None:
        parts = shlex.split(command.strip())
        if not parts:
            raise ValueError("ANTIVIRUS_COMMAND must not be empty.")
        self._cmd = parts
        self._timeout = timeout_seconds

    def scan(self, content: bytes, *, upload_dir: Path) -> ScanResult:
        with temp_slip_file(content, upload_dir) as temp_path:
            try:
                proc = subprocess.run(
                    [*self._cmd, str(temp_path)],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return ScanResult(clean=False, reason=f"scanner_error:{type(exc).__name__}")
        if proc.returncode == 0:
            return ScanResult(clean=True)
        return ScanResult(clean=False, reason=f"scanner_rejected:exit_{proc.returncode}")
