import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create all SQLite tables if they do not exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS unanswered_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                masked_query TEXT NOT NULL,
                top_score REAL NOT NULL,
                top_faq_id TEXT,
                embedding_blob BLOB NOT NULL,
                ask_count INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'pending',
                resolved_faq_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS helpdesk_faqs (
                id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                canonical_q TEXT NOT NULL,
                variants_json TEXT NOT NULL,
                answer TEXT NOT NULL,
                form_code TEXT NOT NULL,
                source_url TEXT NOT NULL,
                status TEXT NOT NULL,
                last_verified TEXT NOT NULL,
                embedding_blob BLOB NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS api_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                call_type TEXT NOT NULL,
                input_count INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                source TEXT NOT NULL
            );
            """
        )


# --- Unanswered Queue Operations ---

def add_unanswered(
    masked_query: str,
    top_score: float,
    top_faq_id: Optional[str],
    embedding: np.ndarray,
) -> int:
    """Insert a weak-match query into the queue, or increment count if identical pending query exists."""
    now = _utc_now()
    clean_q = masked_query.strip()
    vec_bytes = np.asarray(embedding, dtype=np.float32).tobytes()

    with _connect() as conn:
        existing = conn.execute(
            """
            SELECT id, ask_count FROM unanswered_queue
            WHERE LOWER(masked_query) = LOWER(?) AND status = 'pending'
            LIMIT 1
            """,
            (clean_q,),
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE unanswered_queue
                SET ask_count = ask_count + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, existing["id"]),
            )
            return int(existing["id"])

        cur = conn.execute(
            """
            INSERT INTO unanswered_queue
                (masked_query, top_score, top_faq_id, embedding_blob, ask_count, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 1, 'pending', ?, ?)
            """,
            (clean_q, float(top_score), top_faq_id, vec_bytes, now, now),
        )
        return int(cur.lastrowid)


def get_pending_unanswered() -> List[Dict[str, Any]]:
    """Return all pending unanswered queries along with their float32 numpy vectors."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, masked_query, top_score, top_faq_id, embedding_blob, ask_count, created_at
            FROM unanswered_queue
            WHERE status = 'pending'
            ORDER BY ask_count DESC, id DESC
            """
        ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in rows:
        items.append(
            {
                "id": int(r["id"]),
                "masked_query": r["masked_query"],
                "top_score": float(r["top_score"]),
                "top_faq_id": r["top_faq_id"],
                "embedding": np.frombuffer(r["embedding_blob"], dtype=np.float32).copy(),
                "ask_count": int(r["ask_count"]),
                "created_at": r["created_at"],
            }
        )
    return items


def mark_resolved(queue_ids: List[int], resolved_faq_id: str) -> None:
    """Mark one or more clustered unanswered queries as resolved by a newly published FAQ."""
    if not queue_ids:
        return
    now = _utc_now()
    placeholders = ",".join("?" for _ in queue_ids)
    with _connect() as conn:
        conn.execute(
            f"""
            UPDATE unanswered_queue
            SET status = 'resolved', resolved_faq_id = ?, updated_at = ?
            WHERE id IN ({placeholders})
            """,
            [resolved_faq_id, now, *queue_ids],
        )


def get_queue_stats() -> Dict[str, int]:
    with _connect() as conn:
        pending = conn.execute(
            "SELECT COUNT(*) FROM unanswered_queue WHERE status = 'pending'"
        ).fetchone()[0]
        resolved = conn.execute(
            "SELECT COUNT(*) FROM unanswered_queue WHERE status = 'resolved'"
        ).fetchone()[0]
        published = conn.execute("SELECT COUNT(*) FROM helpdesk_faqs").fetchone()[0]
    return {
        "pending_queries": int(pending),
        "resolved_queries": int(resolved),
        "helpdesk_faqs": int(published),
    }


# --- Live Helpdesk FAQ Persistence ---

def save_helpdesk_faq(faq: Dict[str, Any], vectors: np.ndarray) -> None:
    """
    Persist a newly answered helpdesk FAQ and its stacked (N, D) float32 embeddings
    so it remains searchable immediately and across restarts.
    """
    now = _utc_now()
    vec_array = np.asarray(vectors, dtype=np.float32)
    if vec_array.ndim == 1:
        vec_array = vec_array[None, :]

    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO helpdesk_faqs
                (id, topic, canonical_q, variants_json, answer, form_code,
                 source_url, status, last_verified, embedding_blob, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                faq["id"],
                faq["topic"],
                faq["canonical_q"],
                json.dumps(faq.get("variants", []), ensure_ascii=False),
                faq["answer"],
                faq.get("form_code", "EPFO Helpdesk"),
                faq.get("source_url", "https://www.epfo.gov.in/"),
                faq.get("status", "Helpdesk Verified"),
                faq.get("last_verified", now[:10]),
                vec_array.tobytes(),
                now,
            ),
        )


def get_helpdesk_faqs(embed_dim: int) -> List[Dict[str, Any]]:
    """Load all helpdesk-published FAQs with their reshaped (N, embed_dim) vector matrices."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, topic, canonical_q, variants_json, answer, form_code,
                   source_url, status, last_verified, embedding_blob
            FROM helpdesk_faqs
            ORDER BY created_at ASC
            """
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for r in rows:
        flat = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
        vectors = flat.reshape(-1, embed_dim)
        results.append(
            {
                "id": r["id"],
                "topic": r["topic"],
                "canonical_q": r["canonical_q"],
                "variants": json.loads(r["variants_json"]),
                "answer": r["answer"],
                "form_code": r["form_code"],
                "source_url": r["source_url"],
                "status": r["status"],
                "last_verified": r["last_verified"],
                "vectors": vectors,
            }
        )
    return results


# --- Model Call Audit Log (Proves Single-Model Compliance) ---

def log_api_call(
    endpoint: str,
    call_type: str,
    input_count: int,
    dim: int,
    latency_ms: float,
    source: str = "live_api",
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO api_audit_log
                (timestamp, endpoint, call_type, input_count, dim, latency_ms, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (_utc_now(), endpoint, call_type, int(input_count), int(dim), round(latency_ms, 2), source),
        )


def get_api_logs(limit: int = 50) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, endpoint, call_type, input_count, dim, latency_ms, source
            FROM api_audit_log
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_api_summary() -> Dict[str, Any]:
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(CASE WHEN source = 'live_api' THEN 1 ELSE 0 END), 0) AS live_calls,
                COALESCE(SUM(CASE WHEN source = 'demo_cache' THEN 1 ELSE 0 END), 0) AS cache_hits,
                COALESCE(SUM(input_count), 0) AS total_texts_embedded,
                COALESCE(AVG(CASE WHEN source = 'live_api' THEN latency_ms END), 0) AS avg_live_latency_ms
            FROM api_audit_log
            """
        ).fetchone()
    return dict(row)