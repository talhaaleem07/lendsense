"""Ephemeral temporary slip file materialization and startup cleanup."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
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
