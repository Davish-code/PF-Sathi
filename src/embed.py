from concurrent.futures import ThreadPoolExecutor
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from src.config import (
    API_TIMEOUT_SEC,
    DEMO_CACHE_PATH,
    EMBED_DIM,
    MAX_WORKERS,
    PARAM2_API_KEY,
    PARAM2_API_URL,
    PARAM2_MODEL,
    QUERY_INSTRUCTION,
)
from src import store

_RUNTIME_API_KEY: str = ""
DOC_CACHE_PREFIX = "doc::"


def set_runtime_api_key(api_key: str) -> None:
    """Allow judges/admins to override PARAM2_API_KEY at runtime from the UI sidebar."""
    global _RUNTIME_API_KEY
    _RUNTIME_API_KEY = (api_key or "").strip()


def get_active_api_key() -> str:
    return _RUNTIME_API_KEY or PARAM2_API_KEY


class Param2EmbedError(RuntimeError):
    """Raised when the Param 2 Embedding API fails and no cache fallback is available."""


def _post_process(raw_vectors: List[List[float]], target_dim: int = EMBED_DIM) -> np.ndarray:
    """Slice to target Matryoshka dimension and L2-normalize to float32 unit vectors."""
    arr = np.asarray(raw_vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] > target_dim:
        arr = arr[:, :target_dim]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def _load_demo_cache() -> Dict[str, List[float]]:
    if not DEMO_CACHE_PATH.exists():
        return {}
    try:
        with open(DEMO_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_to_demo_cache(entries: Dict[str, np.ndarray], overwrite: bool = False) -> None:
    """Persist pre-computed query/doc vectors so all demos work after API cutoff."""
    cache = {} if overwrite else _load_demo_cache()
    for text, vec in entries.items():
        cache[text.strip()] = np.asarray(vec, dtype=np.float32).tolist()
    with open(DEMO_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def _call_param2_single(
    text: str,
    instruction: Optional[str] = None,
    max_retries: int = 4,
) -> Tuple[List[float], float]:
    """Send a single-string POST request to Param 2 /v1/embeddings with optional native instruction."""
    api_key = get_active_api_key()
    if not api_key:
        raise Param2EmbedError(
            "PARAM2_API_KEY is missing. Set it in your .env file or paste a key in the sidebar."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": PARAM2_MODEL,
        "input": text,
    }
    if instruction:
        payload["instruction"] = instruction

    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                PARAM2_API_URL,
                headers=headers,
                json=payload,
                timeout=API_TIMEOUT_SEC,
            )
        except requests.RequestException as exc:
            last_err = f"Network error calling Param 2 API: {exc}"
            if attempt < max_retries:
                time.sleep(1.0 * attempt)
                continue
            raise Param2EmbedError(last_err) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = f"Param 2 API returned HTTP {resp.status_code}: {resp.text[:220]}"
            if attempt < max_retries:
                time.sleep(1.0 * attempt)
                continue
            raise Param2EmbedError(last_err)

        if resp.status_code != 200:
            raise Param2EmbedError(
                f"Param 2 API returned HTTP {resp.status_code}: {resp.text[:220]}"
            )

        data = resp.json()
        items = data.get("data", [])
        if not items or "embedding" not in items[0]:
            raise Param2EmbedError(f"Unexpected response structure: {str(data)[:220]}")

        return items[0]["embedding"], latency_ms

    raise Param2EmbedError(last_err)


def embed_documents(
    texts: List[str],
    target_dim: int = EMBED_DIM,
    call_type: str = "document_index",
    allow_cache_fallback: bool = True,
) -> np.ndarray:
    """
    Embed FAQ passages/documents WITHOUT an instruction (Param 2 asymmetric spec).
    Supports offline demo_cache fallback via 'doc::' keys for post-6PM Helpdesk publishing.
    """
    if not texts:
        return np.zeros((0, target_dim), dtype=np.float32)

    cleaned = [t.strip() for t in texts]
    cache = _load_demo_cache() if allow_cache_fallback else {}
    doc_keys = [f"{DOC_CACHE_PREFIX}{t}" for t in cleaned]
    all_cached = bool(cache) and all(k in cache for k in doc_keys)

    if not get_active_api_key() and all_cached:
        cached_vecs = [cache[k] for k in doc_keys]
        store.log_api_call(
            endpoint="local://demo_cache",
            call_type=call_type,
            input_count=len(cleaned),
            dim=target_dim,
            latency_ms=0.3,
            source="demo_cache",
        )
        return _post_process(cached_vecs, target_dim=target_dim)

    t_start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            results = list(pool.map(lambda s: _call_param2_single(s, instruction=None), cleaned))
        raw_vecs = [r[0] for r in results]
        total_ms = (time.perf_counter() - t_start) * 1000.0
        store.log_api_call(
            endpoint=PARAM2_API_URL,
            call_type=call_type,
            input_count=len(cleaned),
            dim=target_dim,
            latency_ms=total_ms,
            source="live_api",
        )
        return _post_process(raw_vecs, target_dim=target_dim)
    except Param2EmbedError:
        if allow_cache_fallback and all_cached:
            cached_vecs = [cache[k] for k in doc_keys]
            store.log_api_call(
                endpoint="local://demo_cache",
                call_type=call_type,
                input_count=len(cleaned),
                dim=target_dim,
                latency_ms=0.3,
                source="demo_cache",
            )
            return _post_process(cached_vecs, target_dim=target_dim)
        raise


def embed_query(
    query: str,
    target_dim: int = EMBED_DIM,
    allow_cache_fallback: bool = True,
    force_live: bool = False,
) -> Tuple[np.ndarray, str]:
    """
    Embed a single worker query WITH Param 2's native JSON 'instruction' field.
    Returns (1D L2-normalized float32 vector, source_tag: 'live_api' | 'demo_cache').
    """
    clean_q = query.strip()
    cache = _load_demo_cache() if (allow_cache_fallback and not force_live) else {}

    if not force_live and not get_active_api_key() and clean_q in cache:
        vec = _post_process([cache[clean_q]], target_dim=target_dim)[0]
        store.log_api_call(
            endpoint="local://demo_cache",
            call_type="worker_query",
            input_count=1,
            dim=target_dim,
            latency_ms=0.2,
            source="demo_cache",
        )
        return vec, "demo_cache"

    try:
        raw_vec, latency_ms = _call_param2_single(clean_q, instruction=QUERY_INSTRUCTION)
        vec = _post_process([raw_vec], target_dim=target_dim)[0]
        store.log_api_call(
            endpoint=PARAM2_API_URL,
            call_type="worker_query",
            input_count=1,
            dim=target_dim,
            latency_ms=latency_ms,
            source="live_api",
        )
        return vec, "live_api"
    except Param2EmbedError:
        if allow_cache_fallback and not force_live and clean_q in cache:
            vec = _post_process([cache[clean_q]], target_dim=target_dim)[0]
            store.log_api_call(
                endpoint="local://demo_cache",
                call_type="worker_query",
                input_count=1,
                dim=target_dim,
                latency_ms=0.2,
                source="demo_cache",
            )
            return vec, "demo_cache"
        raise