import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    CLUSTER_SIM_THRESHOLD,
    DISAMBIG_MARGIN,
    EMBED_DIM,
    FAQS_PATH,
    HUB_PENALTY_ALPHA,
    HUB_TOP_K,
    INDEX_PATH,
    PII_PATTERNS,
    TAU_HIGH,
    TAU_LOW,
)
from src import embed, store


def _slice_and_normalize(arr: np.ndarray, dim: int) -> np.ndarray:
    """Truncate vectors to Matryoshka dimension `dim` and L2-normalize."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a[:dim]
        return (a / max(float(np.linalg.norm(a)), 1e-12)).astype(np.float32)
    if a.shape[1] > dim:
        a = a[:, :dim]
    norms = np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return (a / norms).astype(np.float32)


def compute_hub_excess(
    matrix: np.ndarray,
    row_faq_ids: List[str],
    top_k: int = HUB_TOP_K,
) -> np.ndarray:
    """
    Corpus-only CSLS hubness excess: mean cosine similarity of each passage to its
    top-k nearest distinct-FAQ neighbors, centered at the corpus median.
    """
    n = matrix.shape[0]
    if n < 2:
        return np.zeros((n,), dtype=np.float32)

    sim = matrix @ matrix.T
    fid_arr = np.asarray(row_faq_ids)
    same_faq = fid_arr[:, None] == fid_arr[None, :]
    sim = np.where(same_faq, -1.0, sim)

    k = max(1, min(top_k, n - 1))
    valid_counts = np.sum(~same_faq, axis=1)
    top_k_vals = np.sort(sim, axis=1)[:, -k:]
    hub_scores = np.where(valid_counts > 0, top_k_vals.mean(axis=1), 0.0)
    return (hub_scores - float(np.median(hub_scores))).astype(np.float32)


def mask_pii(text: str) -> Tuple[str, List[str]]:
    """Redact sensitive IDs/phones/PANs locally BEFORE sending text to Param 2."""
    masked = text
    redacted_tags: List[str] = []
    for pattern, replacement in PII_PATTERNS:
        if pattern.search(masked):
            masked = pattern.sub(replacement, masked)
            redacted_tags.append(replacement)
    return masked, redacted_tags


def detect_script(text: str) -> str:
    """Detect Indian script from Unicode blocks (pure deterministic rule, no AI model)."""
    script_ranges = [
        ("Devanagari (Hindi/Marathi/Nepali/Bodo/Dogri/Maithili/Sanskrit)", 0x0900, 0x097F),
        ("Bengali / Assamese / Manipuri", 0x0980, 0x09FF),
        ("Gurmukhi (Punjabi)", 0x0A00, 0x0A7F),
        ("Gujarati", 0x0A80, 0x0AFF),
        ("Odia", 0x0B00, 0x0B7F),
        ("Tamil", 0x0B80, 0x0BFF),
        ("Telugu", 0x0C00, 0x0C7F),
        ("Kannada", 0x0C80, 0x0CFF),
        ("Malayalam", 0x0D00, 0x0D7F),
        ("Perso-Arabic (Urdu/Kashmiri/Sindhi)", 0x0600, 0x06FF),
        ("Ol Chiki (Santali)", 0x1C50, 0x1C7F),
        ("Meitei Mayek (Manipuri)", 0xABC0, 0xABFF),
    ]
    counts: Dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for label, start, end in script_ranges:
            if start <= cp <= end:
                counts[label] = counts.get(label, 0) + 1
                break
    if not counts:
        return "Latin (English / Hinglish)"
    return max(counts.items(), key=lambda kv: kv[1])[0]


class PFSaathiEngine:
    def __init__(
        self,
        tau_high: float = TAU_HIGH,
        tau_low: float = TAU_LOW,
        disambig_margin: float = DISAMBIG_MARGIN,
        embed_dim: int = EMBED_DIM,
        hub_alpha: float = HUB_PENALTY_ALPHA,
    ) -> None:
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.disambig_margin = disambig_margin
        self.embed_dim = embed_dim
        self.hub_alpha = hub_alpha

        self.faqs_by_id: Dict[str, Dict[str, Any]] = {}
        self.matrix: np.ndarray = np.zeros((0, embed_dim), dtype=np.float32)
        self.hub_excess: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.row_faq_ids: List[str] = []
        self.row_texts: List[str] = []

        self.reload_index()

    def reload_index(self) -> None:
        """Load Passage-Only base vectors (Matryoshka-sliced) + live helpdesk FAQs from SQLite."""
        self.faqs_by_id.clear()
        vectors_list: List[np.ndarray] = []
        self.row_faq_ids = []
        self.row_texts = []

        if FAQS_PATH.exists() and INDEX_PATH.exists():
            with open(FAQS_PATH, "r", encoding="utf-8") as f:
                base_faqs = json.load(f)
            for item in base_faqs:
                self.faqs_by_id[item["id"]] = item

            npz = np.load(INDEX_PATH, allow_pickle=False)
            base_vecs = npz["vectors"].astype(np.float32)
            base_ids = [str(x) for x in npz["faq_ids"].tolist()]
            base_texts = [str(x) for x in npz["texts"].tolist()]

            if "row_types" in npz:
                row_types = [str(x) for x in npz["row_types"].tolist()]
                passage_mask = [rt == "passage" for rt in row_types]
                if any(passage_mask):
                    base_vecs = base_vecs[passage_mask]
                    base_ids = [fid for fid, keep in zip(base_ids, passage_mask) if keep]
                    base_texts = [txt for txt, keep in zip(base_texts, passage_mask) if keep]

            base_vecs = _slice_and_normalize(base_vecs, self.embed_dim)

            vectors_list.append(base_vecs)
            self.row_faq_ids.extend(base_ids)
            self.row_texts.extend(base_texts)

        for hd_item in store.get_helpdesk_faqs(self.embed_dim):
            faq_meta = {k: v for k, v in hd_item.items() if k != "vectors"}
            self.faqs_by_id[faq_meta["id"]] = faq_meta
            vecs = _slice_and_normalize(hd_item["vectors"], self.embed_dim)
            vectors_list.append(vecs)
            texts = [faq_meta["canonical_q"]] + faq_meta.get("variants", [])
            for idx in range(len(vecs)):
                self.row_faq_ids.append(faq_meta["id"])
                self.row_texts.append(texts[idx] if idx < len(texts) else faq_meta["canonical_q"])

        if vectors_list:
            self.matrix = np.vstack(vectors_list).astype(np.float32)
            self.hub_excess = compute_hub_excess(self.matrix, self.row_faq_ids, top_k=HUB_TOP_K)
        else:
            self.matrix = np.zeros((0, self.embed_dim), dtype=np.float32)
            self.hub_excess = np.zeros((0,), dtype=np.float32)

    def rank_faqs(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Rank indexed passages using hubness-calibrated cosine similarity."""
        if self.matrix.shape[0] == 0:
            return []

        q_norm = _slice_and_normalize(query_vec, self.embed_dim)
        scores = (self.matrix @ q_norm) - (self.hub_alpha * self.hub_excess)
        best_per_faq: Dict[str, Tuple[float, str]] = {}

        for idx, score in enumerate(scores.tolist()):
            fid = self.row_faq_ids[idx]
            if fid not in best_per_faq or score > best_per_faq[fid][0]:
                best_per_faq[fid] = (score, self.row_texts[idx])

        ranked = sorted(best_per_faq.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        results: List[Dict[str, Any]] = []
        for fid, (score, matched_variant) in ranked:
            faq = self.faqs_by_id[fid]
            results.append(
                {
                    "faq_id": fid,
                    "score": round(float(score), 4),
                    "matched_variant": matched_variant,
                    "topic": faq["topic"],
                    "canonical_q": faq["canonical_q"],
                    "answer": faq["answer"],
                    "form_code": faq.get("form_code", ""),
                    "source_url": faq.get("source_url", ""),
                    "status": faq.get("status", "Notified"),
                    "last_verified": faq.get("last_verified", ""),
                }
            )
        return results

    def answer_query(
        self,
        raw_query: str,
        log_unanswered: bool = True,
        allow_cache_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Full live pipeline: PII Mask -> Param 2 Embed -> 3-Zone Routing -> Queue if weak."""
        masked_query, pii_redacted = mask_pii(raw_query.strip())
        query_vec, embed_source = embed.embed_query(
            masked_query,
            target_dim=self.embed_dim,
            allow_cache_fallback=allow_cache_fallback,
        )
        candidates = self.rank_faqs(query_vec, top_k=5)

        if not candidates:
            return {
                "zone": "abstain",
                "script": detect_script(raw_query),
                "masked_query": masked_query,
                "pii_redacted": pii_redacted,
                "embed_source": embed_source,
                "candidates": [],
                "queue_id": None,
                "query_vec": query_vec.tolist(),
            }

        s1 = candidates[0]["score"]
        s2 = candidates[1]["score"] if len(candidates) > 1 else 0.0
        margin = round(s1 - s2, 4)

        if s1 >= self.tau_high and margin >= self.disambig_margin:
            zone = "clear"
            queue_id = None
        elif s1 >= self.tau_low:
            zone = "disambiguate"
            queue_id = None
        else:
            zone = "abstain"
            queue_id = (
                store.add_unanswered(
                    masked_query=masked_query,
                    top_score=s1,
                    top_faq_id=candidates[0]["faq_id"],
                    embedding=query_vec,
                )
                if log_unanswered
                else None
            )

        return {
            "zone": zone,
            "script": detect_script(raw_query),
            "masked_query": masked_query,
            "pii_redacted": pii_redacted,
            "embed_source": embed_source,
            "top1_score": s1,
            "top2_score": s2,
            "margin": margin,
            "candidates": candidates,
            "queue_id": queue_id,
            "query_vec": query_vec.tolist(),
        }

    def publish_helpdesk_answer(
        self,
        canonical_q: str,
        answer: str,
        topic: str = "Helpdesk Verified",
        variants: Optional[List[str]] = None,
        form_code: str = "EPFO Member Portal",
        queue_ids_to_resolve: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Embed a new verified Q+A passage via Param 2, save to SQLite, and make it live immediately."""
        clean_q = canonical_q.strip()
        clean_a = answer.strip()
        clean_variants = [v.strip() for v in (variants or []) if v.strip()]
        passage_text = f"Question: {clean_q}\nAnswer: {clean_a}"
        texts_to_embed = [passage_text] + clean_variants

        vectors = embed.embed_documents(
            texts_to_embed,
            target_dim=self.embed_dim,
            call_type="helpdesk_publish",
        )

        faq_id = f"hd_{int(np.random.default_rng().integers(100000, 999999))}"
        faq_record = {
            "id": faq_id,
            "topic": topic.strip() or "Helpdesk Verified",
            "canonical_q": clean_q,
            "variants": clean_variants,
            "answer": clean_a,
            "form_code": form_code.strip() or "EPFO Member Portal",
            "source_url": "https://www.epfo.gov.in/",
            "status": "Helpdesk Verified",
            "last_verified": "2026-12-17",
        }
        store.save_helpdesk_faq(faq_record, vectors)
        if queue_ids_to_resolve:
            store.mark_resolved(queue_ids_to_resolve, faq_id)

        self.reload_index()
        return faq_record


def cluster_unanswered_queue(
    threshold: float = CLUSTER_SIM_THRESHOLD,
    target_dim: int = EMBED_DIM,
) -> List[Dict[str, Any]]:
    """
    Group semantically similar pending queries across languages using pairwise cosine
    similarity connected components (Matryoshka dimension-safe across mixed stored dims).
    """
    items = store.get_pending_unanswered()
    if not items:
        return []

    n = len(items)
    common_dim = min(target_dim, min(len(x["embedding"]) for x in items))
    vecs = np.vstack([_slice_and_normalize(x["embedding"], common_dim) for x in items])
    sim_matrix = vecs @ vecs.T

    visited = [False] * n
    clusters: List[Dict[str, Any]] = []

    for i in range(n):
        if visited[i]:
            continue
        component = []
        stack = [i]
        visited[i] = True
        while stack:
            curr = stack.pop()
            component.append(curr)
            neighbors = np.where(sim_matrix[curr] >= threshold)[0]
            for nb in neighbors:
                nb_int = int(nb)
                if not visited[nb_int]:
                    visited[nb_int] = True
                    stack.append(nb_int)

        members = [items[idx] for idx in component]
        members.sort(key=lambda m: (m["ask_count"], m["id"]), reverse=True)
        total_asks = sum(m["ask_count"] for m in members)

        clusters.append(
            {
                "cluster_id": f"cluster_{members[0]['id']}",
                "representative_query": members[0]["masked_query"],
                "total_asks": total_asks,
                "unique_variants": len(members),
                "queue_ids": [m["id"] for m in members],
                "queries": [m["masked_query"] for m in members],
                "max_nearest_score": max(m["top_score"] for m in members),
            }
        )

    clusters.sort(key=lambda c: (c["total_asks"], c["unique_variants"]), reverse=True)
    return clusters