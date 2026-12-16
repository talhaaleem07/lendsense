"""Provider abstraction, rate limiting, disk cache, and Gemini client for LendSense."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Iterable, Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "models" / "llm_cache"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class LLMError(RuntimeError):
    """Base error for LLM client failures."""


class GeminiAuthError(LLMError):
    """Raised when GEMINI_API_KEY is missing or rejected by the API."""


class DailyQuotaExhaustedError(LLMError):
    """Raised when the provider daily quota is exhausted."""


class TransientAPIError(LLMError):
    """Raised when transient 429/5xx errors persist after backoff retries."""


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response returned by all LLMClient implementations."""

    text: str
    model_name: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached: bool = False
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Provider-agnostic text/JSON generation interface."""

    model_name: str
    api_calls: int
    cache_hits: int

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_version: str = "v1",
    ) -> LLMResponse:
        """Generate a response for the given prompts and optional structured schema."""
        ...


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Scrub any API keys or provider key prefixes from strings before logging."""
    key_prefix = "AI" + "za"
    scrubbed = re.sub(rf"{key_prefix}[0-9A-Za-z_\-]{{10,}}", "[REDACTED_KEY]", text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            scrubbed = scrubbed.replace(secret, "[REDACTED_KEY]")
    return scrubbed


class RateLimiter:
    """Simple client-side spacing rate limiter enforcing <= rpm requests per minute."""

    def __init__(
        self,
        rpm: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}")
        self.rpm = float(rpm)
        self.min_interval = 60.0 / self.rpm
        self._clock = clock
        self._sleep = sleep_fn
        self._last_call_ts: float | None = None

    def wait_if_needed(self) -> float:
        """Sleep if needed so consecutive calls are spaced by >= min_interval."""
        now = self._clock()
        waited = 0.0
        if self._last_call_ts is not None:
            elapsed = now - self._last_call_ts
            remaining = self.min_interval - elapsed
            if remaining > 0:
                self._sleep(remaining)
                waited = remaining
        self._last_call_ts = self._clock()
        return waited


class DiskLLMCache:
    """Deterministic on-disk JSON cache keyed by request content hashes."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def build_key(
        *,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        schema_version: str,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> str:
        payload = json.dumps(
            {
                "model_name": model_name,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_version": schema_version,
                "temperature": temperature,
                "seed": seed,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return LLMResponse(
            text=data["text"],
            model_name=data["model_name"],
            latency_ms=float(data.get("latency_ms", 0.0)),
            input_tokens=data.get("input_tokens"),
            output_tokens=data.get("output_tokens"),
            total_tokens=data.get("total_tokens"),
            cached=True,
            raw_metadata=data.get("raw_metadata", {}),
        )

    def put(self, key: str, response: LLMResponse, schema_version: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        payload = {
            "text": response.text,
            "model_name": response.model_name,
            "latency_ms": response.latency_ms,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "total_tokens": response.total_tokens,
            "schema_version": schema_version,
            "raw_metadata": response.raw_metadata,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _parse_flash_rank(model_name: str) -> tuple[int, int, int, int]:
    """Rank available text Flash models dynamically without hardcoding retired names."""
    lower = model_name.lower()
    is_not_lite = 0 if "lite" in lower else 1
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?-flash", lower)
    if match:
        major = int(match.group(1))
        minor = int(match.group(2) or 0)
        # Prefer highest-version Flash-Lite (fast, low-cost free-tier option) before standard Flash.
        return (is_not_lite, -major, -minor, 0)
    return (2, 0, 0, len(lower))


def select_gemini_flash_model(client: genai.Client) -> str:
    """Discover and pick a currently available Flash-class model supporting generateContent."""
    candidates: list[str] = []
    excluded_tokens = ("image", "preview", "omni", "tts", "audio", "live", "exp", "robotics")
    for model in client.models.list():
        name = getattr(model, "name", "") or ""
        actions = getattr(model, "supported_actions", None) or []
        lower = name.lower()
        if "generateContent" not in actions:
            continue
        if "flash" not in lower:
            continue
        if any(tok in lower for tok in excluded_tokens):
            continue
        candidates.append(name)

    if not candidates:
        raise LLMError("No Flash-class generateContent model returned by client.models.list().")

    candidates.sort(key=_parse_flash_rank)
    chosen = candidates[0]
    if chosen.startswith("models/"):
        chosen = chosen[len("models/") :]
    return chosen


def load_gemini_api_key(env_path: Path | None = DEFAULT_ENV_PATH) -> str:
    """Load GEMINI_API_KEY from .env or environment without ever exposing its value."""
    if env_path is not None and env_path.exists():
        load_dotenv(env_path, override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise GeminiAuthError(
            "GEMINI_API_KEY is missing. Set it in .env or the environment before running."
        )
    return key


def _is_daily_quota_error(err_text: str) -> bool:
    lower = err_text.lower()
    markers = (
        "perday",
        "per_day",
        "requestsperday",
        "generaterequestsperday",
        "daily limit",
        "quota limit: 0",
        "limit: 0",
    )
    return any(marker in lower for marker in markers)


class GeminiClient:
    """Google Gen AI SDK implementation with caching, rate limiting, and backoff."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        rpm: float = 8.0,
        temperature: float = 0.0,
        seed: int = 42,
        max_api_retries: int = 4,
        base_backoff_s: float = 2.0,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        env_path: Path | None = DEFAULT_ENV_PATH,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = load_gemini_api_key(env_path=env_path)
        self._sdk = genai.Client(api_key=self._api_key)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.max_api_retries = int(max_api_retries)
        self.base_backoff_s = float(base_backoff_s)
        self._sleep = sleep_fn
        self._clock = clock
        self._rate_limiter = RateLimiter(rpm=rpm, clock=clock, sleep_fn=sleep_fn)
        self._cache = DiskLLMCache(cache_dir) if cache_dir is not None else None
        self._rng = random.Random(seed)

        env_model = (model_name or os.getenv("GEMINI_MODEL", "")).strip()
        if env_model:
            self.model_name = env_model.removeprefix("models/")
            self.model_selection_source = "GEMINI_MODEL"
        else:
            self.model_name = select_gemini_flash_model(self._sdk)
            self.model_selection_source = "client.models.list()"
            print(f"Selected Gemini Flash model ({self.model_selection_source}): {self.model_name}")

        self.api_calls = 0
        self.cache_hits = 0
        self.total_api_latency_ms = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_tokens = 0

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_version: str = "v1",
    ) -> LLMResponse:
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.build_key(
                model_name=self.model_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_version=schema_version,
                temperature=self.temperature,
                seed=self.seed,
            )
            cached_resp = self._cache.get(cache_key)
            if cached_resp is not None:
                self.cache_hits += 1
                return cached_resp

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.temperature,
            "seed": self.seed,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            if isinstance(response_schema, dict):
                config_kwargs["response_json_schema"] = response_schema
            elif isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
                config_kwargs["response_json_schema"] = response_schema.model_json_schema()
            else:
                config_kwargs["response_schema"] = response_schema

        config = genai_types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(self.max_api_retries + 1):
            self._rate_limiter.wait_if_needed()
            t0 = self._clock()
            try:
                raw_resp = self._sdk.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                latency_ms = (self._clock() - t0) * 1000.0
                usage = getattr(raw_resp, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", None) if usage else None
                out_tok = getattr(usage, "candidates_token_count", None) if usage else None
                tot_tok = getattr(usage, "total_token_count", None) if usage else None

                self.api_calls += 1
                self.total_api_latency_ms += latency_ms
                if isinstance(in_tok, int):
                    self.total_input_tokens += in_tok
                if isinstance(out_tok, int):
                    self.total_output_tokens += out_tok
                if isinstance(tot_tok, int):
                    self.total_tokens += tot_tok

                response = LLMResponse(
                    text=raw_resp.text or "",
                    model_name=self.model_name,
                    latency_ms=round(latency_ms, 2),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    cached=False,
                    raw_metadata={"finish_reason": str(getattr(raw_resp.candidates[0], "finish_reason", "")) if getattr(raw_resp, "candidates", None) else ""},
                )
                if self._cache is not None and cache_key is not None:
                    self._cache.put(cache_key, response, schema_version=schema_version)
                return response

            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                safe_msg = redact_secrets(str(exc), [self._api_key])
                if code in (401, 403) or "api_key" in safe_msg.lower() or "permission_denied" in safe_msg.lower():
                    raise GeminiAuthError(f"Gemini authentication failed (HTTP {code}): {safe_msg}") from None
                if code == 429 and _is_daily_quota_error(safe_msg):
                    raise DailyQuotaExhaustedError(
                        f"Gemini daily quota exhausted (HTTP 429): {safe_msg}"
                    ) from None
                if code in (429, 500, 502, 503, 504):
                    last_err = TransientAPIError(f"Gemini transient HTTP {code}: {safe_msg}")
                    if attempt < self.max_api_retries:
                        delay = min(60.0, self.base_backoff_s * (2**attempt)) + self._rng.uniform(0.1, 1.0)
                        self._sleep(delay)
                        continue
                    if code == 429:
                        raise DailyQuotaExhaustedError(
                            f"Gemini rate/quota limit persisted after retries: {safe_msg}"
                        ) from None
                    raise last_err from None
                raise TransientAPIError(f"Gemini API error (HTTP {code}): {safe_msg}") from None

            except Exception as exc:  # pragma: no cover - defensive fallback
                safe_msg = redact_secrets(str(exc), [self._api_key])
                last_err = TransientAPIError(f"Unexpected Gemini client error: {safe_msg}")
                if attempt < self.max_api_retries:
                    delay = min(60.0, self.base_backoff_s * (2**attempt)) + self._rng.uniform(0.1, 1.0)
                    self._sleep(delay)
                    continue
                raise last_err from None

        raise last_err or TransientAPIError("Gemini request failed.")


class FakeLLMClient:
    """Deterministic fake LLM client for offline pytest tests (supports caching)."""

    def __init__(
        self,
        responses: list[str | Exception] | None = None,
        *,
        responder: Callable[[str, str, int], str | Exception] | None = None,
        model_name: str = "fake-gemini-test",
        cache_dir: Path | None = None,
        rpm: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._responses = list(responses or [])
        self._responder = responder
        self.model_name = model_name
        self._cache = DiskLLMCache(cache_dir) if cache_dir is not None else None
        self._rate_limiter = (
            RateLimiter(rpm=rpm, clock=clock, sleep_fn=sleep_fn) if rpm is not None else None
        )
        self.api_calls = 0
        self.cache_hits = 0
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_version: str = "v1",
    ) -> LLMResponse:
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.build_key(
                model_name=self.model_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_version=schema_version,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                return cached

        if self._rate_limiter is not None:
            self._rate_limiter.wait_if_needed()

        call_idx = self.api_calls
        self.api_calls += 1
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_version": schema_version,
            }
        )

        if self._responder is not None:
            outcome = self._responder(system_prompt, user_prompt, call_idx)
        elif self._responses:
            outcome = self._responses[min(call_idx, len(self._responses) - 1)]
        else:
            raise RuntimeError("FakeLLMClient has no responses configured.")

        if isinstance(outcome, Exception):
            raise outcome

        response = LLMResponse(
            text=str(outcome),
            model_name=self.model_name,
            latency_ms=1.0,
            input_tokens=100,
            output_tokens=40,
            total_tokens=140,
            cached=False,
        )
        if self._cache is not None and cache_key is not None:
            self._cache.put(cache_key, response, schema_version=schema_version)
        return response
