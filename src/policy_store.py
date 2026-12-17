"""Gemini embedding client and Neon Postgres + pgvector policy store."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Iterable, Protocol
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import numpy as np
from pgvector import Vector
from pgvector.psycopg import register_vector
import psycopg

from src.llm import (
    DEFAULT_CACHE_DIR,
    DEFAULT_ENV_PATH,
    DailyQuotaExhaustedError,
    GeminiAuthError,
    LLMError,
    RateLimiter,
    TransientAPIError,
    load_gemini_api_key,
    redact_secrets,
)
from src.policy_docs import (
    DEFAULT_POLICY_MD_PATH,
    DEFAULT_POLICY_PDF_PATH,
    DEFAULT_THRESHOLDS_PATH,
    parse_rules,
    validate_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TABLE_NAME = "policy_rules"
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_EMBED_BATCH_SIZE = 20

_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_URL_SECRET_RE = re.compile(r"postgres(?:ql)?://[^\s'\"<>]+", re.IGNORECASE)


class DatabaseConfigError(RuntimeError):
    """Raised when DATABASE_URL is missing or invalid."""


class DatabaseConnectionError(RuntimeError):
    """Raised on database errors with all connection URLs and credentials redacted."""


def validate_table_name(table_name: str) -> str:
    """Validate SQL table identifier to prevent injection."""
    if not _TABLE_NAME_RE.fullmatch(table_name):
        raise ValueError(f"Invalid SQL table identifier: {table_name!r}")
    return table_name


def load_database_url(env_path: Path | None = DEFAULT_ENV_PATH) -> str:
    """Load DATABASE_URL from .env or environment without exposing its contents."""
    if env_path is not None and env_path.exists():
        load_dotenv(env_path, override=False)
    db_url = os.getenv("DATABASE_URL", "").strip()
    if not db_url:
        raise DatabaseConfigError(
            "DATABASE_URL is missing. Set it in .env or the environment before running."
        )
    return db_url


def redact_db_secrets(text: str, db_url: str | None = None, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub Postgres URLs, hosts, users, passwords, and API keys from any text."""
    scrubbed = redact_secrets(text, extra_secrets)
    scrubbed = _URL_SECRET_RE.sub("[REDACTED_DATABASE_URL]", scrubbed)
    if db_url:
        scrubbed = scrubbed.replace(db_url, "[REDACTED_DATABASE_URL]")
        parsed = urlparse(db_url)
        for token in (parsed.hostname, parsed.username, parsed.password, parsed.path.lstrip("/")):
            if token and len(token) >= 3:
                scrubbed = scrubbed.replace(token, "[REDACTED]")
    return scrubbed


def l2_normalize(vector: Iterable[float]) -> list[float]:
    """Return an L2-normalized list of floats."""
    vals = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in vals))
    if norm <= 0.0:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return [x / norm for x in vals]


def format_rule_for_embedding(rule: dict[str, Any]) -> str:
    """Format a parsed policy rule with section context for embedding."""
    return (
        f"Section {rule['section_number']} {rule['section_title']}. "
        f"{rule['rule_id']} {rule['title']}. {rule['body']}"
    )


class EmbeddingClient(Protocol):
    """Protocol for embedding clients supporting document and query retrieval embeddings."""

    model_name: str
    output_dim: int
    api_calls: int
    cache_hits: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with RETRIEVAL_DOCUMENT semantics."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query with RETRIEVAL_QUERY semantics."""
        ...


class DiskEmbeddingCache:
    """Disk cache under models/llm_cache/ keyed by (model, task_type, dim, text)."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def build_key(
        *,
        model_name: str,
        task_type: str,
        output_dim: int,
        text: str,
    ) -> str:
        payload = json.dumps(
            {
                "kind": "embedding",
                "model_name": model_name,
                "task_type": task_type,
                "output_dim": output_dim,
                "text": text,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return f"emb_{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"

    def get(self, key: str) -> list[float] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return [float(x) for x in data["vector"]]

    def put(self, key: str, model_name: str, task_type: str, vector: list[float]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        payload = {
            "model_name": model_name,
            "task_type": task_type,
            "output_dim": len(vector),
            "vector": vector,
        }
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _parse_embedding_rank(model_name: str) -> tuple[int, int, str]:
    lower = model_name.lower()
    m = re.search(r"gemini-embedding-(\d+)", lower)
    if m:
        return (0, -int(m.group(1)), lower)
    if "gemini" in lower:
        return (1, 0, lower)
    return (2, 0, lower)


def select_gemini_embedding_model(client: genai.Client) -> str:
    """List models via SDK and choose an available Gemini embedContent model dynamically."""
    candidates: list[str] = []
    for model in client.models.list():
        name = getattr(model, "name", "") or ""
        actions = getattr(model, "supported_actions", None) or []
        lower = name.lower()
        if "embedContent" not in actions:
            continue
        if "embedding" not in lower or "gemini" not in lower:
            continue
        candidates.append(name)

    if not candidates:
        raise LLMError("No Gemini embedding model supporting embedContent returned by models.list().")

    candidates.sort(key=_parse_embedding_rank)
    chosen = candidates[0]
    return chosen.removeprefix("models/")


class GeminiEmbeddingClient:
    """Gemini embedding client with task types, 768-dim support, L2-norm, cache, and backoff."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        output_dim: int = DEFAULT_EMBEDDING_DIM,
        rpm: float = 8.0,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        max_api_retries: int = 4,
        base_backoff_s: float = 2.0,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        env_path: Path | None = DEFAULT_ENV_PATH,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = load_gemini_api_key(env_path=env_path)
        self._sdk = genai.Client(api_key=self._api_key)
        self.output_dim = int(output_dim)
        self.batch_size = max(1, int(batch_size))
        self.max_api_retries = int(max_api_retries)
        self.base_backoff_s = float(base_backoff_s)
        self._sleep = sleep_fn
        self._rate_limiter = RateLimiter(rpm=rpm, clock=clock, sleep_fn=sleep_fn)
        self._cache = DiskEmbeddingCache(cache_dir) if cache_dir is not None else None
        self._rng = random.Random(42)

        env_model = (model_name or os.getenv("GEMINI_EMBEDDING_MODEL", "")).strip()
        if env_model:
            self.model_name = env_model.removeprefix("models/")
            self.model_selection_source = "GEMINI_EMBEDDING_MODEL"
        else:
            self.model_name = select_gemini_embedding_model(self._sdk)
            self.model_selection_source = "client.models.list()"
            print(
                f"Selected Gemini embedding model ({self.model_selection_source}): "
                f"{self.model_name} (target_dim={self.output_dim})"
            )

        self.api_calls = 0
        self.cache_hits = 0

    def _call_embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        cfg = genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.output_dim,
        )
        batch_contents = [
            genai_types.Content(parts=[genai_types.Part(text=t)]) for t in texts
        ]
        last_err: Exception | None = None
        for attempt in range(self.max_api_retries + 1):
            self._rate_limiter.wait_if_needed()
            try:
                resp = self._sdk.models.embed_content(
                    model=self.model_name,
                    contents=batch_contents,
                    config=cfg,
                )
                self.api_calls += 1
                vectors = [l2_normalize(emb.values) for emb in resp.embeddings]
                if len(vectors) != len(texts):
                    raise TransientAPIError(
                        f"Expected {len(texts)} embeddings, received {len(vectors)}."
                    )
                self.output_dim = len(vectors[0])
                return vectors
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                safe_msg = redact_secrets(str(exc), [self._api_key])
                if code in (401, 403) or "api_key" in safe_msg.lower():
                    raise GeminiAuthError(f"Gemini embedding auth error (HTTP {code}): {safe_msg}") from None
                if code == 400 and "output_dimensionality" in safe_msg.lower():
                    # Fallback if model rejects reduced dimensionality
                    cfg = genai_types.EmbedContentConfig(task_type=task_type)
                    continue
                if code == 429 and any(
                    tok in safe_msg.lower() for tok in ("perday", "per_day", "daily", "limit: 0")
                ):
                    raise DailyQuotaExhaustedError(
                        f"Gemini embedding daily quota exhausted: {safe_msg}"
                    ) from None
                if code in (429, 500, 502, 503, 504):
                    last_err = TransientAPIError(f"Embedding HTTP {code}: {safe_msg}")
                    if attempt < self.max_api_retries:
                        delay = min(60.0, self.base_backoff_s * (2**attempt)) + self._rng.uniform(0.1, 1.0)
                        self._sleep(delay)
                        continue
                    if code == 429:
                        raise DailyQuotaExhaustedError(
                            f"Gemini embedding quota persisted: {safe_msg}"
                        ) from None
                    raise last_err from None
                raise TransientAPIError(f"Embedding API error (HTTP {code}): {safe_msg}") from None
        raise last_err or TransientAPIError("Embedding call failed.")

    def _embed_with_cache(self, texts: list[str], task_type: str) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []
        cache_keys: list[str | None] = [None] * len(texts)

        for idx, txt in enumerate(texts):
            if self._cache is not None:
                key = self._cache.build_key(
                    model_name=self.model_name,
                    task_type=task_type,
                    output_dim=self.output_dim,
                    text=txt,
                )
                cache_keys[idx] = key
                hit = self._cache.get(key)
                if hit is not None:
                    self.cache_hits += 1
                    results[idx] = l2_normalize(hit)
                    continue
            uncached_indices.append(idx)
            uncached_texts.append(txt)

        for start in range(0, len(uncached_texts), self.batch_size):
            batch_texts = uncached_texts[start : start + self.batch_size]
            batch_indices = uncached_indices[start : start + self.batch_size]
            vectors = self._call_embed_batch(batch_texts, task_type=task_type)
            for orig_idx, vec in zip(batch_indices, vectors):
                results[orig_idx] = vec
                key = cache_keys[orig_idx]
                if self._cache is not None and key is not None:
                    self._cache.put(key, self.model_name, task_type, vec)

        return [vec for vec in results if vec is not None]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_with_cache(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> list[float]:
        return self._embed_with_cache([query], task_type="RETRIEVAL_QUERY")[0]


class FakeEmbeddingClient:
    """Deterministic bag-of-characters/words fake embedder for offline tests."""

    def __init__(self, model_name: str = "fake-embedding-test", output_dim: int = 768) -> None:
        self.model_name = model_name
        self.output_dim = int(output_dim)
        self.api_calls = 0
        self.cache_hits = 0
        self.embedded_docs: list[str] = []
        self.embedded_queries: list[str] = []

    def _deterministic_vec(self, text: str) -> list[float]:
        vec = np.zeros(self.output_dim, dtype=np.float64)
        tokens = re.findall(r"[a-z0-9_.-]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.output_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec.tolist()
        return (vec / norm).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.api_calls += 1
        self.embedded_docs.extend(texts)
        return [self._deterministic_vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        self.api_calls += 1
        self.embedded_queries.append(query)
        return self._deterministic_vec(query)


class PolicyVectorStore(Protocol):
    """Abstract store interface so ingest and search can be unit-tested in memory."""

    def get_existing_hashes(self) -> dict[str, tuple[str, str]]:
        """Return {rule_id: (content_hash, embedding_model)} currently stored."""
        ...

    def upsert_rules(self, rows: list[dict[str, Any]]) -> None:
        """Upsert embedded rule rows."""
        ...

    def delete_rules(self, rule_ids: list[str]) -> int:
        """Delete removed rule IDs and return deleted count."""
        ...

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        tag_filter: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k rules ranked by cosine similarity."""
        ...


class InMemoryPolicyStore:
    """In-memory vector store mirroring PostgresPolicyStore semantics for pytest."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def get_existing_hashes(self) -> dict[str, tuple[str, str]]:
        return {
            rid: (row["content_hash"], row["embedding_model"])
            for rid, row in self.rows.items()
        }

    def upsert_rules(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.rows[row["rule_id"]] = dict(row)

    def delete_rules(self, rule_ids: list[str]) -> int:
        deleted = 0
        for rid in rule_ids:
            if rid in self.rows:
                del self.rows[rid]
                deleted += 1
        return deleted

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        tag_filter: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        q = np.asarray(query_vector, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        scored: list[tuple[float, dict[str, Any]]] = []
        filter_set = set(tag_filter or [])

        for row in self.rows.values():
            if filter_set and not (filter_set & set(row["tags"])):
                continue
            v = np.asarray(row["embedding"], dtype=np.float64)
            denom = q_norm * float(np.linalg.norm(v))
            sim = float(np.dot(q, v) / denom) if denom > 0 else 0.0
            scored.append((sim, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        out: list[dict[str, Any]] = []
        for sim, row in scored[:k]:
            out.append(
                {
                    "rule_id": row["rule_id"],
                    "section_number": row["section_number"],
                    "section_title": row["section_title"],
                    "title": row["title"],
                    "body": row["body"],
                    "tags": list(row["tags"]),
                    "policy_version": row["policy_version"],
                    "embedding_model": row["embedding_model"],
                    "similarity": round(sim, 6),
                }
            )
        return out


class PostgresPolicyStore:
    """Short-lived Neon Postgres + pgvector storage backend."""

    def __init__(
        self,
        *,
        db_url: str | None = None,
        table_name: str = DEFAULT_TABLE_NAME,
        env_path: Path | None = DEFAULT_ENV_PATH,
    ) -> None:
        self._db_url = db_url if db_url is not None else load_database_url(env_path=env_path)
        self.table_name = validate_table_name(table_name)

    def _connect(self, *, register_vec: bool = True) -> psycopg.Connection[Any]:
        try:
            conn = psycopg.connect(self._db_url, connect_timeout=15)
            if register_vec:
                register_vector(conn)
            return conn
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Failed to connect to Postgres database ({type(exc).__name__}): {safe_msg}"
            ) from None

    def init_schema(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        """Create pgvector extension, policy table, HNSW cosine index, and section index."""
        dim = int(embedding_dim)
        if dim <= 0:
            raise ValueError(f"Invalid embedding dimension: {dim}")
        t = self.table_name
        try:
            with self._connect(register_vec=False) as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {t} (
                            rule_id TEXT PRIMARY KEY,
                            policy_version TEXT NOT NULL,
                            section_number INT NOT NULL,
                            section_title TEXT NOT NULL,
                            title TEXT NOT NULL,
                            body TEXT NOT NULL,
                            tags TEXT[] NOT NULL,
                            embedding vector({dim}) NOT NULL,
                            embedding_model TEXT NOT NULL,
                            content_hash TEXT NOT NULL,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {t}_embedding_hnsw_idx
                        ON {t} USING hnsw (embedding vector_cosine_ops)
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {t}_section_idx
                        ON {t} (section_number)
                        """
                    )
                conn.commit()
        except DatabaseConnectionError:
            raise
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Schema initialization failed ({type(exc).__name__}): {safe_msg}"
            ) from None

    def drop_table(self) -> None:
        """Drop the target table (intended exclusively for temporary test tables)."""
        if self.table_name == DEFAULT_TABLE_NAME:
            raise RuntimeError("Refusing to drop production policy_rules table.")
        try:
            with self._connect(register_vec=False) as conn:
                with conn.cursor() as cur:
                    cur.execute(f"DROP TABLE IF EXISTS {self.table_name}")
                conn.commit()
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Drop table failed ({type(exc).__name__}): {safe_msg}"
            ) from None

    def get_existing_hashes(self) -> dict[str, tuple[str, str]]:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT rule_id, content_hash, embedding_model FROM {self.table_name}"
                    )
                    return {row[0]: (row[1], row[2]) for row in cur.fetchall()}
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Failed reading existing hashes ({type(exc).__name__}): {safe_msg}"
            ) from None

    def upsert_rules(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        sql = f"""
            INSERT INTO {self.table_name} (
                rule_id, policy_version, section_number, section_title,
                title, body, tags, embedding, embedding_model, content_hash, updated_at
            ) VALUES (
                %(rule_id)s, %(policy_version)s, %(section_number)s, %(section_title)s,
                %(title)s, %(body)s, %(tags)s, %(embedding)s, %(embedding_model)s, %(content_hash)s, now()
            )
            ON CONFLICT (rule_id) DO UPDATE SET
                policy_version = EXCLUDED.policy_version,
                section_number = EXCLUDED.section_number,
                section_title = EXCLUDED.section_title,
                title = EXCLUDED.title,
                body = EXCLUDED.body,
                tags = EXCLUDED.tags,
                embedding = EXCLUDED.embedding,
                embedding_model = EXCLUDED.embedding_model,
                content_hash = EXCLUDED.content_hash,
                updated_at = now()
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for row in rows:
                        params = dict(row)
                        params["embedding"] = Vector(row["embedding"])
                        cur.execute(sql, params)
                conn.commit()
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Upsert failed ({type(exc).__name__}): {safe_msg}"
            ) from None

    def delete_rules(self, rule_ids: list[str]) -> int:
        if not rule_ids:
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {self.table_name} WHERE rule_id = ANY(%s)",
                        (rule_ids,),
                    )
                    deleted = cur.rowcount
                conn.commit()
            return int(deleted)
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Delete failed ({type(exc).__name__}): {safe_msg}"
            ) from None

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        tag_filter: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        vec = Vector(query_vector)
        where_clause = ""
        params: list[Any] = [vec]
        if tag_filter:
            where_clause = "WHERE tags && %s::text[]"
            params.append(list(tag_filter))
        params.extend([vec, int(k)])

        sql = f"""
            SELECT
                rule_id,
                section_number,
                section_title,
                title,
                body,
                tags,
                policy_version,
                embedding_model,
                1.0 - (embedding <=> %s) AS similarity
            FROM {self.table_name}
            {where_clause}
            ORDER BY embedding <=> %s
            LIMIT %s
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Search failed ({type(exc).__name__}): {safe_msg}"
            ) from None

        return [
            {
                "rule_id": r[0],
                "section_number": int(r[1]),
                "section_title": r[2],
                "title": r[3],
                "body": r[4],
                "tags": list(r[5]),
                "policy_version": r[6],
                "embedding_model": r[7],
                "similarity": round(float(r[8]), 6),
            }
            for r in rows
        ]

    def get_stats(self) -> dict[str, Any]:
        """Collect table count, model/dimension metadata, indexes, and per-section counts."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT COUNT(*) FROM {self.table_name}")
                    row_count = int(cur.fetchone()[0])

                    cur.execute(
                        f"""
                        SELECT embedding_model, vector_dims(embedding), COUNT(*)
                        FROM {self.table_name}
                        GROUP BY embedding_model, vector_dims(embedding)
                        """
                    )
                    models_info = [
                        {"embedding_model": r[0], "dimension": int(r[1]), "rows": int(r[2])}
                        for r in cur.fetchall()
                    ]

                    cur.execute(
                        """
                        SELECT indexname, indexdef
                        FROM pg_indexes
                        WHERE tablename = %s
                        ORDER BY indexname
                        """,
                        (self.table_name,),
                    )
                    indexes = [{"name": r[0], "definition": r[1]} for r in cur.fetchall()]

                    cur.execute(
                        f"""
                        SELECT section_number, section_title, COUNT(*)
                        FROM {self.table_name}
                        GROUP BY section_number, section_title
                        ORDER BY section_number
                        """
                    )
                    per_section = [
                        {"section_number": int(r[0]), "section_title": r[1], "count": int(r[2])}
                        for r in cur.fetchall()
                    ]
            return {
                "table_name": self.table_name,
                "row_count": row_count,
                "models": models_info,
                "indexes": indexes,
                "per_section": per_section,
            }
        except Exception as exc:
            safe_msg = redact_db_secrets(str(exc), self._db_url)
            raise DatabaseConnectionError(
                f"Stats query failed ({type(exc).__name__}): {safe_msg}"
            ) from None


def ingest_policy_to_store(
    *,
    store: PolicyVectorStore,
    rules: list[dict[str, Any]],
    embedder: EmbeddingClient,
) -> dict[str, int]:
    """Incrementally upsert changed/new rules and delete removed rule IDs."""
    existing = store.get_existing_hashes()
    current_ids = {r["rule_id"] for r in rules}
    to_delete = sorted(rid for rid in existing if rid not in current_ids)

    to_embed: list[dict[str, Any]] = []
    unchanged_count = 0
    for rule in rules:
        rid = rule["rule_id"]
        prev = existing.get(rid)
        if prev is not None and prev == (rule["content_hash"], embedder.model_name):
            unchanged_count += 1
        else:
            to_embed.append(rule)

    upserted_rows: list[dict[str, Any]] = []
    if to_embed:
        texts = [format_rule_for_embedding(r) for r in to_embed]
        vectors = embedder.embed_documents(texts)
        for rule, vec in zip(to_embed, vectors):
            row = dict(rule)
            row["embedding"] = vec
            row["embedding_model"] = embedder.model_name
            upserted_rows.append(row)
        store.upsert_rules(upserted_rows)

    deleted_count = store.delete_rules(to_delete) if to_delete else 0
    return {
        "total_rules": len(rules),
        "unchanged": unchanged_count,
        "re_embedded": len(upserted_rows),
        "deleted": deleted_count,
    }


def search_rules(
    query: str,
    k: int = 5,
    tag_filter: list[str] | None = None,
    *,
    store: PolicyVectorStore | None = None,
    embedder: EmbeddingClient | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
) -> list[dict[str, Any]]:
    """Embed a retrieval query and return top-k matching policy rules."""
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    active_embedder = embedder or GeminiEmbeddingClient(cache_dir=DEFAULT_CACHE_DIR)
    active_store = store or PostgresPolicyStore(table_name=table_name)
    query_vec = active_embedder.embed_query(query.strip())
    return active_store.search(query_vec, k=k, tag_filter=tag_filter)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage LendSense pgvector policy store.")
    parser.add_argument("--init", action="store_true", help="Initialize pgvector extension, table, and indexes.")
    parser.add_argument("--ingest", action="store_true", help="Validate policy and sync rule embeddings.")
    parser.add_argument("--search", type=str, default=None, help="Run semantic search for a query.")
    parser.add_argument("--k", type=int, default=5, help="Number of results for --search.")
    parser.add_argument("--stats", action="store_true", help="Print policy table and index statistics.")
    parser.add_argument("--rpm", type=float, default=8.0, help="Rate limit for Gemini embedding calls.")
    parser.add_argument("--table", type=str, default=DEFAULT_TABLE_NAME, help="Target table name.")
    args = parser.parse_args(argv)

    if not any([args.init, args.ingest, args.search is not None, args.stats]):
        parser.error("Provide at least one of --init, --ingest, --search, or --stats.")

    store = PostgresPolicyStore(table_name=args.table)

    if args.init:
        embedder = GeminiEmbeddingClient(rpm=args.rpm, cache_dir=DEFAULT_CACHE_DIR)
        store.init_schema(embedding_dim=embedder.output_dim)
        print(
            f"Initialized table '{store.table_name}' with vector({embedder.output_dim}), "
            f"HNSW cosine index, and section index."
        )

    if args.ingest:
        md_text = DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8")
        rules = parse_rules(md_text)
        problems = validate_policy(
            rules,
            thresholds_path=DEFAULT_THRESHOLDS_PATH,
            policy_text=md_text,
            pdf_path=DEFAULT_POLICY_PDF_PATH,
        )
        if problems:
            print("Refusing to ingest invalid policy:")
            for p in problems:
                print(f"  - {p}")
            return 1

        embedder = GeminiEmbeddingClient(rpm=args.rpm, cache_dir=DEFAULT_CACHE_DIR)
        summary = ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
        print(
            f"Ingest complete: total={summary['total_rules']}, "
            f"unchanged={summary['unchanged']}, "
            f"re_embedded={summary['re_embedded']}, "
            f"deleted={summary['deleted']} "
            f"(api_calls={embedder.api_calls}, cache_hits={embedder.cache_hits})"
        )

    if args.search is not None:
        results = search_rules(args.search, k=args.k, store=store)
        print(f"Top-{len(results)} matches for {args.search!r}:")
        for idx, row in enumerate(results, start=1):
            snippet = row["body"][:120]
            print(
                f"  {idx}. {row['rule_id']} | {row['title']} | "
                f"sim={row['similarity']:.4f} | tags={row['tags']} | {snippet}..."
            )

    if args.stats:
        stats = store.get_stats()
        print(f"Table: {stats['table_name']} | Rows: {stats['row_count']}")
        print(f"Models: {stats['models']}")
        print("Indexes:")
        for idx_info in stats["indexes"]:
            print(f"  - {idx_info['name']}: {idx_info['definition']}")
        print("Per-Section Counts:")
        for sec in stats["per_section"]:
            print(f"  Sec {sec['section_number']:>2} ({sec['section_title']}): {sec['count']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
