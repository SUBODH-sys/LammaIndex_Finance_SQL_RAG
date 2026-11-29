"""
llm.py -> everything about talking to the LLMs: the two-tier cache, the semantic-intent guard,
the CachedGroq wrapper and the factories (make_llm / make_llms).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import PrivateAttr

from llama_index.core.llms import ChatMessage, ChatResponse, CompletionResponse, MessageRole
from llama_index.llms.groq import Groq

from config import DEFAULT_CACHE_PATH, SQL_MODEL, TEXT_MODEL

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logger = logging.getLogger(__name__)
if os.getenv("DEBUG_CACHE") == "1":
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())


# --------------------------------------------------------------------------------------
# Prompt helpers
# --------------------------------------------------------------------------------------
_QUESTION_LINE_RE = re.compile(r"^Question:[ \t]*(.+)$", re.M)


def _prompt_text(messages) -> str:
    """Real prompt text (with real newlines), not its JSON dump."""
    return "\n".join(str(m.content) for m in messages)


def _extract_semantic_text(prompt: str) -> Optional[str]:
    """The user's question, or None if the prompt has no 'Question:' line."""
    for cand in reversed(_QUESTION_LINE_RE.findall(prompt)):
        cand = cand.strip()
        if cand and cand.lower() != "question here":      # skip the format example in the template
            return cand
    return None


def _schema_fingerprint(prompt: str) -> str:
    """Hash of everything in the prompt except the question."""
    masked = _QUESTION_LINE_RE.sub("Question: <VAR>", prompt)
    return hashlib.sha256(masked.encode()).hexdigest()


# --------------------------------------------------------------------------------------
# Semantic guard: embeddings treat "2022" vs "2023", "highest" vs "lowest", "Apple" vs "Microsoft"
# as near-identical, so two questions must also agree on numbers, direction words and entities.
# --------------------------------------------------------------------------------------
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_CANON = {
    **dict.fromkeys(["highest", "top", "max", "maximum", "most", "best", "largest", "biggest",
                     "desc", "descending"], "HI"),
    **dict.fromkeys(["lowest", "bottom", "min", "minimum", "least", "worst", "smallest",
                     "asc", "ascending"], "LO"),
    **dict.fromkeys(["increase", "increased", "growth", "grew", "rise", "rose", "gain"], "UP"),
    **dict.fromkeys(["decrease", "decreased", "decline", "declined", "fall", "fell", "drop", "loss"], "DOWN"),
    **dict.fromkeys(["above", "over", "after", "greater", "more"], "GT"),
    **dict.fromkeys(["below", "under", "before", "less", "fewer"], "LT"),
}
_STARTERS = {"what", "which", "who", "how", "show", "list", "give", "plot", "chart", "graph", "compare",
             "find", "tell", "display", "is", "are", "was", "were", "do", "does", "did", "can", "please",
             "total", "average", "create", "draw", "visualize", "visualise"}


def _intent_signature(q: str) -> tuple:
    """Numbers, direction words and proper nouns must match for two questions to share SQL."""
    q = q.replace("'s", "").replace("’s", "")
    words = [w.rstrip(".-") for w in re.findall(r"[A-Za-z][A-Za-z0-9&.\-]*", q)]
    nums = frozenset(n.replace(",", "") for n in _NUM_RE.findall(q))
    flags = frozenset(_CANON[w.lower()] for w in words if w.lower() in _CANON)
    ents = frozenset(w.lower() for i, w in enumerate(words)
                     if w[:1].isupper() and not (i == 0 and w.lower() in _STARTERS))
    return nums, flags, ents


_SCHEMA_TERMS: set = set()
_GENERIC = {"id", "name", "date", "year", "total", "per", "col", "tbl", "usd", "pct", "the", "and"}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def register_schema_terms(columns_by_table: Dict[str, List[str]]) -> None:
    """Remember the words used in table/column names (called once when the assistant is built)."""
    for t, cols in columns_by_table.items():
        for ident in [t, *cols]:
            for w in ident.lower().split("_"):
                if len(w) > 2 and not w.isdigit() and w not in _GENERIC:
                    _SCHEMA_TERMS.add(_stem(w))


def _schema_terms_in(q: str) -> frozenset:
    return frozenset(s for s in (_stem(w) for w in re.findall(r"[a-z]+", q.lower())) if s in _SCHEMA_TERMS)


def _same_intent(a: str, b: str) -> bool:
    if _intent_signature(a) != _intent_signature(b):
        return False
    ta, tb = _schema_terms_in(a), _schema_terms_in(b)
    return not (ta and tb and ta != tb)


# --------------------------------------------------------------------------------------
# LLMCache
# --------------------------------------------------------------------------------------
class LLMCache:
    """
    Two-tier persistent cache for LLM responses (SQLite):
      1. Exact SHA-256 lookup.
      2. Semantic cosine-similarity lookup over extracted questions within the same scope.
    """

    _embedder: Any = None
    _embedder_failed: bool = False
    _embedder_lock = threading.Lock()

    def __init__(
        self,
        path: Path = DEFAULT_CACHE_PATH,
        ttl_seconds: Optional[int] = None,
        similarity_threshold: float = 0.80,
        embed_model_name: str = "all-MiniLM-L6-v2",
    ):
        self.path = str(path)
        self.ttl = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.embed_model_name = embed_model_name
        self.hits = 0
        self.semantic_hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._stat_lock = threading.Lock()

        self._exec("PRAGMA journal_mode=WAL")
        self._exec(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                key TEXT PRIMARY KEY,
                scope_hash TEXT,
                semantic_text TEXT,
                embedding BLOB,
                response TEXT,
                created REAL
            )
            """
        )
        existing_cols = {r[1] for r in self._exec("PRAGMA table_info(llm_cache)")}
        for col, col_type in (("scope_hash", "TEXT"), ("semantic_text", "TEXT"), ("embedding", "BLOB")):
            if col not in existing_cols:
                self._exec(f"ALTER TABLE llm_cache ADD COLUMN {col} {col_type}")
        self._exec("CREATE INDEX IF NOT EXISTS ix_llm_cache_scope ON llm_cache(scope_hash)")

    def _get_embedder(self):
        if SentenceTransformer is None or LLMCache._embedder_failed:
            return None
        if LLMCache._embedder is None:
            with LLMCache._embedder_lock:
                if LLMCache._embedder is None and not LLMCache._embedder_failed:
                    try:
                        LLMCache._embedder = SentenceTransformer(self.embed_model_name)
                        logger.info("Loaded semantic cache embedder: %s", self.embed_model_name)
                    except Exception as exc:  # noqa: BLE001
                        LLMCache._embedder_failed = True
                        logger.warning("Semantic embedder unavailable (%s); using exact cache only.", exc)
        return LLMCache._embedder

    def _encode(self, text: str) -> Optional[np.ndarray]:
        embedder = self._get_embedder()
        if embedder is None or not text:
            return None
        vec = embedder.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def _exec(self, sql: str, params: tuple = ()):
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30)
            try:
                rows = conn.execute(sql, params).fetchall()
                conn.commit()
                return rows
            finally:
                conn.close()

    @staticmethod
    def make_key(model: str, temperature: float, payload: Any) -> str:
        raw = json.dumps({"m": model, "t": temperature, "p": payload}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    @staticmethod
    def make_scope(model: str, temperature: float, settings: Any, prompt: str) -> str:
        raw = json.dumps(
            {"m": model, "t": temperature, "s": settings, "ctx": _schema_fingerprint(prompt)},
            sort_keys=True, default=str,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(
        self,
        key: str,
        scope_hash: Optional[str] = None,
        semantic_text: Optional[str] = None,
    ) -> Optional[tuple[str, str]]:
        now = time.time()

        # 1. Exact match check
        rows = self._exec("SELECT response, created FROM llm_cache WHERE key = ?", (key,))
        if rows and (self.ttl is None or now - rows[0][1] < self.ttl):
            with self._stat_lock:
                self.hits += 1
            logger.info("CACHE EXACT HIT | q=%r", (semantic_text or "")[:80])
            return rows[0][0], key

        # 2. Semantic match check within same scope
        if scope_hash and semantic_text:
            query_vec = self._encode(semantic_text)
            if query_vec is not None:
                candidates = self._exec(
                    "SELECT key, semantic_text, embedding, response, created FROM llm_cache "
                    "WHERE scope_hash = ? AND embedding IS NOT NULL",
                    (scope_hash,),
                )
                best_score = -1.0
                best_cached_q = ""
                best_row = None
                for cand_key, cand_q, blob, resp, created in candidates:
                    if self.ttl is not None and now - created >= self.ttl:
                        continue
                    if not _same_intent(semantic_text, cand_q or ""):
                        continue
                    cand_vec = np.frombuffer(blob, dtype=np.float32)
                    if cand_vec.shape != query_vec.shape:
                        continue
                    score = float(np.dot(query_vec, cand_vec))
                    if score > best_score:
                        best_score = score
                        best_cached_q = cand_q or ""
                        best_row = (resp, cand_key)

                logger.info(
                    "CACHE SEMANTIC CHECK | best=%.4f (thresh=%.2f) | cur=%r vs cached=%r | pool=%d",
                    best_score,
                    self.similarity_threshold,
                    semantic_text[:70],
                    best_cached_q[:70],
                    len(candidates),
                )
                if best_row is not None and best_score >= self.similarity_threshold:
                    with self._stat_lock:
                        self.hits += 1
                        self.semantic_hits += 1
                    return best_row

        with self._stat_lock:
            self.misses += 1
        return None

    def delete(self, key: str) -> None:
        self._exec("DELETE FROM llm_cache WHERE key = ?", (key,))

    def set(
        self,
        key: str,
        response: str,
        scope_hash: Optional[str] = None,
        semantic_text: Optional[str] = None,
    ) -> None:
        vec = self._encode(semantic_text) if semantic_text else None
        blob = vec.tobytes() if vec is not None else None
        self._exec(
            "INSERT OR REPLACE INTO llm_cache (key, scope_hash, semantic_text, embedding, response, created) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (key, scope_hash, semantic_text, blob, response, time.time()),
        )

    def size(self) -> int:
        return self._exec("SELECT COUNT(*) FROM llm_cache")[0][0]

    def clear(self) -> None:
        self._exec("DELETE FROM llm_cache")
        self.hits = self.semantic_hits = self.misses = 0

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": self.size(),
            "hits": self.hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 2) if total else 0.0,
        }


# --------------------------------------------------------------------------------------
# Output cleanup
# --------------------------------------------------------------------------------------
THINK_REGEX = re.compile(r"<think>.*?</think>", re.S | re.I)


def clean_llm_text(text: Optional[str]) -> str:
    """Remove <think>...</think> blocks some reasoning models put in the answer."""
    return THINK_REGEX.sub("", text or "").strip()


def _require_answer(text: Optional[str]) -> str:
    out = clean_llm_text(text)
    if not out or out.lstrip().lower().startswith("<think>"):
        raise RuntimeError(
            "The model returned no final answer (a reasoning model probably used all max_tokens for "
            "thinking). Increase max_tokens in make_llm() and try again."
        )
    return out


# --------------------------------------------------------------------------------------
# CachedGroq + factories
# --------------------------------------------------------------------------------------
class CachedGroq(Groq):
    """Groq LLM whose chat()/complete() use exact + semantic LLMCache."""

    _llm_cache: Optional[LLMCache] = PrivateAttr(default=None)
    _semantic: bool = PrivateAttr(default=False)
    _local: Any = PrivateAttr(default_factory=threading.local)

    def __init__(self, *args, llm_cache: Optional[LLMCache] = None, semantic: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._llm_cache = llm_cache
        self._semantic = semantic

    def _keys(self, payload, prompt: str):
        settings = [self.max_tokens, self.additional_kwargs]
        exact_key = LLMCache.make_key(self.model, self.temperature, [settings, payload])
        if not self._semantic:
            return exact_key, None, None                  # exact-only (answers, rewrites, chart specs)
        semantic_text = _extract_semantic_text(prompt)
        if semantic_text is None:
            return exact_key, None, None
        scope_hash = LLMCache.make_scope(self.model, self.temperature, settings, prompt)
        return exact_key, scope_hash, semantic_text

    def evict_last(self) -> None:
        key = getattr(self._local, "last_key", None)
        if self._llm_cache is not None and key:
            self._llm_cache.delete(key)
            self._local.last_key = None

    def chat(self, messages, **kwargs) -> ChatResponse:
        cache = self._llm_cache
        if cache is None:
            return super().chat(messages, **kwargs)
        payload = [[m.role.value, str(m.content)] for m in messages]
        key, scope_hash, semantic_text = self._keys(payload, _prompt_text(messages))
        hit = cache.get(key, scope_hash=scope_hash, semantic_text=semantic_text)
        if hit is not None:
            text, matched_key = hit
            self._local.last_key = matched_key
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=text),
                raw={"cached": True, "semantic": matched_key != key},
            )
        self._local.last_key = key
        resp = super().chat(messages, **kwargs)
        text = _require_answer(resp.message.content)
        cache.set(key, text, scope_hash=scope_hash, semantic_text=semantic_text)
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text), raw=resp.raw)

    def complete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
        cache = self._llm_cache
        if cache is None:
            return super().complete(prompt, formatted=formatted, **kwargs)
        payload = ["complete", prompt]
        key, scope_hash, semantic_text = self._keys(payload, prompt)
        hit = cache.get(key, scope_hash=scope_hash, semantic_text=semantic_text)
        if hit is not None:
            text, matched_key = hit
            self._local.last_key = matched_key
            return CompletionResponse(text=text, raw={"cached": True, "semantic": matched_key != key})
        self._local.last_key = key
        resp = super().complete(prompt, formatted=formatted, **kwargs)
        text = _require_answer(resp.text)
        cache.set(key, text, scope_hash=scope_hash, semantic_text=semantic_text)
        return CompletionResponse(text=text, raw=resp.raw)


def make_llm(api_key, model, cache=None, temperature=0.0, max_tokens=2000, semantic=False) -> CachedGroq:
    """
    Create one cached Groq LLM. Nothing global is touched (no Settings.llm, no os.environ), so several
    Streamlit sessions with different API keys can run side by side safely.
    """
    if not api_key:
        raise ValueError("Groq API key missing.")
    extra: Dict[str, Any] = {}
    if model.startswith("openai/gpt-oss"):
        extra["additional_kwargs"] = {"reasoning_effort": "low"}   # faster, far fewer hidden-thinking tokens
    return CachedGroq(model=model, api_key=api_key, temperature=temperature,
                      max_tokens=max_tokens, llm_cache=cache, semantic=semantic, **extra)


def make_llms(api_key, cache=None):
    """Return (sql_llm, text_llm): gpt-oss-120b for SQL, gpt-oss-20b for English. Both share one cache."""
    return make_llm(api_key, SQL_MODEL, cache, semantic=True), make_llm(api_key, TEXT_MODEL, cache)