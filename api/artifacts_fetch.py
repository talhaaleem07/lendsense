"""Private GitHub Release artifact fetcher for ephemeral container deployments (Day 24).

Downloads the five required inference artifacts (plus optional ``drift_reference.json``)
into ``MODEL_DIR`` / ``ARTIFACTS_DIR`` using the committed ``artifacts/manifest.json`` as
the sole source of truth for expected file names, sizes, and SHA-256 digests.

Security invariants:
  - ``Authorization: Bearer <token>`` is sent ONLY to ``api.github.com`` and is NEVER
    forwarded to redirect targets on other hosts (e.g. ``objects.githubusercontent.com``).
  - Downloaded files are verified by size and SHA-256 before moving into place; any
    mismatch deletes the file immediately.
  - Tokens and full URLs are never logged or included in exception messages.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

REQUIRED_ARTIFACT_KEYS: tuple[str, ...] = (
    "xgb_final",
    "final_model_meta",
    "calibrator_isotonic",
    "policy_thresholds",
    "categories",
)
OPTIONAL_ARTIFACT_KEYS: tuple[str, ...] = ("drift_reference",)
DEFAULT_ARTIFACTS_MAX_BYTES = 50 * 1024 * 1024
_GITHUB_API_HOST = "api.github.com"
_GITHUB_API_BASE = "https://api.github.com"


class ArtifactFetchError(RuntimeError):
    """Raised when private release artifact download or verification fails."""


@dataclass(frozen=True)
class ArtifactFetchResult:
    """Summary of an artifact fetch/verification pass."""

    target_dir: Path
    downloaded: tuple[str, ...]
    skipped_valid: tuple[str, ...]
    missing_optional: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _is_valid_artifact(path: Path, expected_size: int, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size != expected_size:
            return False
        return _sha256_file(path) == expected_sha256.lower()
    except OSError:
        return False


def _sanitize_error(msg: str, token: str) -> str:
    if token:
        return msg.replace(token, "[REDACTED]")
    return msg


def _request_with_retries(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    token: str,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.request(method, url, headers=headers, follow_redirects=False)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                sleep_fn(0.5 * attempt)
                continue
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < max_attempts:
                sleep_fn(0.5 * attempt)
                continue
    raise ArtifactFetchError(
        f"GitHub artifact request failed after {max_attempts} attempts ({type(last_exc).__name__})."
    )


def ensure_artifacts_from_github_release(
    *,
    manifest_path: Path,
    target_dir: Path,
    github_repo: str,
    release_tag: str,
    github_token: str,
    max_total_bytes: int = DEFAULT_ARTIFACTS_MAX_BYTES,
    transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ArtifactFetchResult:
    """Verify existing files against committed manifest.json; fetch missing/invalid ones."""
    if not manifest_path.is_file():
        raise ArtifactFetchError(f"Committed manifest not found: {manifest_path.name}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts_map = manifest.get("artifacts")
        if not isinstance(artifacts_map, dict):
            raise ArtifactFetchError("Invalid manifest.json: missing 'artifacts' object.")
    except ArtifactFetchError:
        raise
    except Exception as exc:
        raise ArtifactFetchError(f"Failed to parse manifest.json ({type(exc).__name__}).") from None

    target_dir.mkdir(parents=True, exist_ok=True)

    wanted_keys: list[str] = list(REQUIRED_ARTIFACT_KEYS)
    for opt_key in OPTIONAL_ARTIFACT_KEYS:
        if opt_key in artifacts_map:
            wanted_keys.append(opt_key)

    to_download: list[tuple[str, str, int, str, bool]] = []
    skipped_valid: list[str] = []
    total_expected_bytes = 0

    for key in wanted_keys:
        entry = artifacts_map.get(key)
        is_optional = key in OPTIONAL_ARTIFACT_KEYS
        if not isinstance(entry, dict):
            if is_optional:
                continue
            raise ArtifactFetchError(f"Manifest missing required artifact entry {key!r}.")

        fname = str(entry.get("filename") or "").strip()
        if not fname or "/" in fname or "\\" in fname or ".." in fname:
            raise ArtifactFetchError(f"Invalid filename in manifest for {key!r}.")

        expected_size = int(entry.get("size_bytes") or 0)
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if expected_size <= 0 or len(expected_sha) != 64:
            raise ArtifactFetchError(f"Invalid size or sha256 in manifest for {key!r}.")

        total_expected_bytes += expected_size
        dest = (target_dir / fname).resolve()
        if dest.parent != target_dir.resolve():
            raise ArtifactFetchError(f"Unsafe destination path for {fname!r}.")

        if _is_valid_artifact(dest, expected_size, expected_sha):
            skipped_valid.append(fname)
        else:
            if dest.exists():
                dest.unlink(missing_ok=True)
            to_download.append((key, fname, expected_size, expected_sha, is_optional))

    if total_expected_bytes > max_total_bytes:
        raise ArtifactFetchError(
            f"Manifest total size ({total_expected_bytes} B) exceeds limit ({max_total_bytes} B)."
        )

    if not to_download:
        return ArtifactFetchResult(
            target_dir=target_dir,
            downloaded=(),
            skipped_valid=tuple(skipped_valid),
            missing_optional=(),
        )

    repo_clean = github_repo.strip().strip("/")
    tag_clean = release_tag.strip()
    token_clean = github_token.strip()
    if not repo_clean or "/" not in repo_clean:
        raise ArtifactFetchError("ARTIFACTS_GITHUB_REPO must be set as 'owner/name'.")
    if not tag_clean:
        raise ArtifactFetchError("ARTIFACTS_RELEASE_TAG must be set.")
    if not token_clean:
        raise ArtifactFetchError("ARTIFACTS_GITHUB_TOKEN is required to fetch private release artifacts.")

    api_headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token_clean}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "lendsense-api-artifact-fetch",
    }

    downloaded: list[str] = []
    missing_optional: list[str] = []
    bytes_downloaded = 0

    client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(15.0, connect=10.0)}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        release_url = f"{_GITHUB_API_BASE}/repos/{repo_clean}/releases/tags/{tag_clean}"
        rel_resp = _request_with_retries(
            client, "GET", release_url, headers=api_headers, token=token_clean, sleep_fn=sleep_fn
        )
        if rel_resp.status_code in (401, 403, 404):
            raise ArtifactFetchError(
                _sanitize_error(
                    f"GitHub release lookup failed with HTTP {rel_resp.status_code} for tag {tag_clean!r}.",
                    token_clean,
                )
            )
        if rel_resp.status_code != 200:
            raise ArtifactFetchError(
                f"GitHub release lookup failed with HTTP {rel_resp.status_code}."
            )

        release_data = rel_resp.json()
        assets_by_name: dict[str, dict[str, Any]] = {
            str(a.get("name")): a
            for a in (release_data.get("assets") or [])
            if isinstance(a, dict) and a.get("name")
        }

        for _key, fname, expected_size, expected_sha, is_optional in to_download:
            asset = assets_by_name.get(fname)
            if asset is None or asset.get("id") is None:
                if is_optional:
                    missing_optional.append(fname)
                    continue
                raise ArtifactFetchError(
                    f"Required asset {fname!r} not found in release {tag_clean!r}."
                )

            asset_size = int(asset.get("size") or expected_size)
            if asset_size > max_total_bytes or bytes_downloaded + asset_size > max_total_bytes:
                raise ArtifactFetchError(
                    f"Artifact {fname!r} exceeds ARTIFACTS_MAX_BYTES ({max_total_bytes} B)."
                )

            asset_id = int(asset["id"])
            asset_url = f"{_GITHUB_API_BASE}/repos/{repo_clean}/releases/assets/{asset_id}"
            dl_headers = {
                "Accept": "application/octet-stream",
                "Authorization": f"Bearer {token_clean}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "lendsense-api-artifact-fetch",
            }
            resp = _request_with_retries(
                client, "GET", asset_url, headers=dl_headers, token=token_clean, sleep_fn=sleep_fn
            )

            # Follow GitHub's 302 redirect manually WITHOUT Authorization on non-api.github.com hosts.
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location") or ""
                parsed = urlparse(loc)
                if parsed.scheme != "https" or not parsed.netloc:
                    raise ArtifactFetchError(f"Invalid redirect target for asset {fname!r}.")
                redir_headers = {"User-Agent": "lendsense-api-artifact-fetch"}
                if parsed.netloc.lower() == _GITHUB_API_HOST:
                    redir_headers["Authorization"] = f"Bearer {token_clean}"
                    redir_headers["Accept"] = "application/octet-stream"
                resp = _request_with_retries(
                    client, "GET", loc, headers=redir_headers, token=token_clean, sleep_fn=sleep_fn
                )

            if resp.status_code != 200:
                raise ArtifactFetchError(
                    _sanitize_error(
                        f"Failed to download asset {fname!r} (HTTP {resp.status_code}).",
                        token_clean,
                    )
                )

            content_len = resp.headers.get("content-length")
            if content_len and int(content_len) > max_total_bytes:
                raise ArtifactFetchError(f"Asset {fname!r} exceeds ARTIFACTS_MAX_BYTES.")

            payload = resp.content
            if len(payload) > max_total_bytes or bytes_downloaded + len(payload) > max_total_bytes:
                raise ArtifactFetchError(
                    f"Downloaded size exceeds ARTIFACTS_MAX_BYTES ({max_total_bytes} B)."
                )

            dest = (target_dir / fname).resolve()
            tmp_dest = target_dir / f".{fname}.{os.getpid()}.tmp"
            try:
                tmp_dest.write_bytes(payload)
                if tmp_dest.stat().st_size != expected_size:
                    raise ArtifactFetchError(
                        f"Size mismatch for {fname!r}: expected {expected_size} B, got {tmp_dest.stat().st_size} B."
                    )
                actual_sha = _sha256_file(tmp_dest)
                if actual_sha != expected_sha:
                    raise ArtifactFetchError(f"SHA-256 mismatch for downloaded asset {fname!r}.")
                tmp_dest.replace(dest)
            except Exception:
                tmp_dest.unlink(missing_ok=True)
                dest.unlink(missing_ok=True)
                raise

            bytes_downloaded += len(payload)
            downloaded.append(fname)

    return ArtifactFetchResult(
        target_dir=target_dir,
        downloaded=tuple(downloaded),
        skipped_valid=tuple(skipped_valid),
        missing_optional=tuple(missing_optional),
    )
