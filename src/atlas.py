from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd

from src.engine import PFSaathiEngine, _slice_and_normalize


def compute_pca_2d(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
    """Pure NumPy SVD 2D projection (zero external ML libraries, <5 ms)."""
    mean_vec = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean_vec
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]  # (2, D)
    coords = centered @ components.T  # (N, 2)
    var = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    explained = (round(float(var[0]) * 100, 1), round(float(var[1]) * 100, 1))
    return mean_vec.squeeze(0), components, coords, explained


def compute_csls_comparison(
    engine: PFSaathiEngine,
    query_vec: np.ndarray,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Compare Raw Cosine ranking vs. CSLS Hubness-Corrected ranking side by side."""
    if engine.matrix.shape[0] == 0:
        return []

    q_norm = _slice_and_normalize(query_vec, engine.embed_dim)
    raw_scores = (engine.matrix @ q_norm).tolist()
    csls_scores = ((engine.matrix @ q_norm) - (engine.hub_alpha * engine.hub_excess)).tolist()
    hub_vals = engine.hub_excess.tolist()

    raw_best: Dict[str, float] = {}
    csls_best: Dict[str, Tuple[float, float]] = {}

    for idx, fid in enumerate(engine.row_faq_ids):
        r = raw_scores[idx]
        c = csls_scores[idx]
        h = hub_vals[idx]
        if fid not in raw_best or r > raw_best[fid]:
            raw_best[fid] = r
        if fid not in csls_best or c > csls_best[fid][0]:
            csls_best[fid] = (c, h)

    raw_order = [fid for fid, _ in sorted(raw_best.items(), key=lambda kv: kv[1], reverse=True)]
    csls_order = [fid for fid, _ in sorted(csls_best.items(), key=lambda kv: kv[1][0], reverse=True)]

    raw_rank_map = {fid: i + 1 for i, fid in enumerate(raw_order)}
    csls_rank_map = {fid: i + 1 for i, fid in enumerate(csls_order)}

    rows: List[Dict[str, Any]] = []
    for fid in csls_order[:top_k]:
        faq = engine.faqs_by_id[fid]
        r_rank = raw_rank_map[fid]
        c_rank = csls_rank_map[fid]
        delta = r_rank - c_rank
        shift_str = f"+{delta}" if delta > 0 else (str(delta) if delta < 0 else "0")
        rows.append(
            {
                "CSLS Rank": c_rank,
                "Raw Rank": r_rank,
                "Shift": shift_str,
                "FAQ ID": fid,
                "Topic": faq.get("topic", ""),
                "Question": faq["canonical_q"][:72] + ("..." if len(faq["canonical_q"]) > 72 else ""),
                "Raw Cosine": round(raw_best[fid], 4),
                "Hub Excess": round(csls_best[fid][1], 4),
                "CSLS Score": round(csls_best[fid][0], 4),
            }
        )
    return rows


def build_atlas_chart(
    engine: PFSaathiEngine,
    query_vec: Optional[np.ndarray] = None,
    query_label: str = "Active Query",
    top_faq_ids: Optional[List[str]] = None,
) -> Tuple[alt.LayerChart, Tuple[float, float]]:
    """Build an interactive 2D Altair Semantic Atlas of all indexed FAQs + live query."""
    mean_vec, components, coords, explained = compute_pca_2d(engine.matrix)
    top_set = set(top_faq_ids or [])

    # Deduplicate to one point per FAQ (first passage row)
    seen = set()
    rows = []
    for idx, fid in enumerate(engine.row_faq_ids):
        if fid in seen:
            continue
        seen.add(fid)
        faq = engine.faqs_by_id[fid]
        rows.append(
            {
                "PC1": float(coords[idx, 0]),
                "PC2": float(coords[idx, 1]),
                "FAQ ID": fid,
                "Topic": faq.get("topic", "General"),
                "Question": faq["canonical_q"],
                "Hub Excess": round(float(engine.hub_excess[idx]), 4),
                "Highlight": "Top-3 Match" if fid in top_set else "Base FAQ",
            }
        )

    df = pd.DataFrame(rows)
    base_df = df[df["Highlight"] == "Base FAQ"]
    top_df = df[df["Highlight"] == "Top-3 Match"]

    base_layer = (
        alt.Chart(base_df)
        .mark_circle(size=65, opacity=0.62)
        .encode(
            x=alt.X("PC1:Q", title=f"PC1 ({explained[0]}% var)"),
            y=alt.Y("PC2:Q", title=f"PC2 ({explained[1]}% var)"),
            color=alt.Color("Topic:N", legend=alt.Legend(title="EPFO Topic", orient="right")),
            tooltip=["FAQ ID:N", "Topic:N", "Question:N", "Hub Excess:Q"],
        )
    )

    layers = [base_layer]

    if not top_df.empty:
        top_layer = (
            alt.Chart(top_df)
            .mark_circle(size=220, stroke="#111111", strokeWidth=2, opacity=0.95)
            .encode(
                x="PC1:Q",
                y="PC2:Q",
                color=alt.Color("Topic:N", legend=None),
                tooltip=["FAQ ID:N", "Topic:N", "Question:N", "Hub Excess:Q"],
            )
        )
        layers.append(top_layer)

    if query_vec is not None:
        q_norm = _slice_and_normalize(query_vec, engine.embed_dim)
        q_xy = (q_norm - mean_vec) @ components.T
        qx, qy = float(q_xy[0]), float(q_xy[1])

        if not top_df.empty:
            edge_rows = []
            for i, r in top_df.iterrows():
                edge_rows.append({"edge_id": f"e{i}", "PC1": qx, "PC2": qy})
                edge_rows.append({"edge_id": f"e{i}", "PC1": r["PC1"], "PC2": r["PC2"]})
            edge_layer = (
                alt.Chart(pd.DataFrame(edge_rows))
                .mark_line(strokeDash=[4, 3], color="#E11D48", strokeWidth=1.8, opacity=0.8)
                .encode(x="PC1:Q", y="PC2:Q", detail="edge_id:N")
            )
            layers.append(edge_layer)

        q_df = pd.DataFrame(
            [{"PC1": qx, "PC2": qy, "Label": query_label, "Type": "Live Query (Param 2)"}]
        )
        q_layer = (
            alt.Chart(q_df)
            .mark_point(shape="diamond", size=280, filled=True, color="#E11D48", stroke="#FFFFFF", strokeWidth=2)
            .encode(x="PC1:Q", y="PC2:Q", tooltip=["Type:N", "Label:N"])
        )
        layers.append(q_layer)

    chart = alt.layer(*layers).properties(height=420).interactive()
    return chart, explained