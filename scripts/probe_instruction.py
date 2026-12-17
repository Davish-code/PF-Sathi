from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    API_TIMEOUT_SEC,
    DATA_DIR,
    EMBED_DIM,
    HUB_PENALTY_ALPHA,
    HUB_TOP_K,
    INDEX_PATH,
    MAX_WORKERS,
    PARAM2_API_URL,
    PARAM2_MODEL,
    QUERY_INSTRUCTION,
)
from src.embed import get_active_api_key
from src.engine import compute_hub_excess


def call_raw(text: str, instruction: Optional[str] = None) -> np.ndarray:
    headers = {
        "Authorization": f"Bearer {get_active_api_key()}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {"model": PARAM2_MODEL, "input": text}
    if instruction is not None:
        payload["instruction"] = instruction

    resp = requests.post(PARAM2_API_URL, headers=headers, json=payload, timeout=API_TIMEOUT_SEC)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
    vec = np.asarray(resp.json()["data"][0]["embedding"], dtype=np.float32)
    return vec


def slice_norm(mat: np.ndarray, dim: int) -> np.ndarray:
    s = mat[:, :dim].astype(np.float32)
    return s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)


def eval_dev(
    pass_mat: np.ndarray,
    pass_ids: List[str],
    hub_excess: np.ndarray,
    dev_items: List[Dict[str, Any]],
    q_vecs: List[np.ndarray],
) -> Dict[str, Any]:
    in_tot = top1 = top3 = 0
    in_scores: List[float] = []
    oos_scores: List[float] = []

    for item, qv in zip(dev_items, q_vecs):
        q = qv[:EMBED_DIM].astype(np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = (pass_mat @ q) - (HUB_PENALTY_ALPHA * hub_excess)

        best: Dict[str, float] = {}
        for idx, sc in enumerate(scores.tolist()):
            fid = pass_ids[idx]
            if fid not in best or sc > best[fid]:
                best[fid] = sc
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_ids = [r[0] for r in ranked]
        s1 = ranked[0][1]

        if item["type"] == "in_scope":
            in_tot += 1
            in_scores.append(s1)
            if top_ids[0] == item["expected_faq_id"]:
                top1 += 1
            if item["expected_faq_id"] in top_ids:
                top3 += 1
        else:
            oos_scores.append(s1)

    gap = min(in_scores) - max(oos_scores)
    return {
        "top1": f"{top1}/{in_tot} ({top1 / in_tot * 100:.1f}%)",
        "top3": f"{top3}/{in_tot} ({top3 / in_tot * 100:.1f}%)",
        "in_min": round(min(in_scores), 4),
        "in_med": round(float(np.median(in_scores)), 4),
        "oos_max": round(max(oos_scores), 4),
        "gap": round(gap, 4),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Current QUERY_INSTRUCTION in config.py: {QUERY_INSTRUCTION!r}")

    # 1. Probe whether the hosted endpoint honors the native JSON 'instruction' field
    probe_q = "नौकरी छोड़ने के बाद पीएफ का पैसा कब निकाल सकते हैं?"
    v_plain = call_raw(probe_q, instruction=None)
    v_plain_n = v_plain / max(float(np.linalg.norm(v_plain)), 1e-12)
    print(f"Raw vector dimension returned by server: {len(v_plain)}")

    native_supported = False
    try:
        v_inst = call_raw(probe_q, instruction="Retrieve text based on user query.")
        v_inst_n = v_inst / max(float(np.linalg.norm(v_inst)), 1e-12)
        cos_diff = float(np.dot(v_plain_n, v_inst_n))
        native_supported = cos_diff < 0.9999
        print(f"Native JSON 'instruction' field HTTP 200 | cos(plain, native_inst) = {cos_diff:.6f} -> HONOURED={native_supported}")
    except Exception as exc:
        print(f"Native JSON 'instruction' field failed: {exc}")

    # 2. Load 512-d Passage-Only + CSLS index & Dev set
    npz = np.load(INDEX_PATH, allow_pickle=False)
    full_mat = npz["vectors"].astype(np.float32)
    full_ids = [str(x) for x in npz["faq_ids"].tolist()]
    row_types = [str(x) for x in npz["row_types"].tolist()] if "row_types" in npz else ["passage"] * len(full_ids)
    mask = [rt == "passage" for rt in row_types]
    pass_mat = slice_norm(full_mat[mask], EMBED_DIM)
    pass_ids = [fid for fid, keep in zip(full_ids, mask) if keep]
    hub_excess = compute_hub_excess(pass_mat, pass_ids, top_k=HUB_TOP_K)

    dev_items = json.load(open(DATA_DIR / "eval_dev.json", encoding="utf-8"))
    queries = [d["query"].strip() for d in dev_items]

    modes = [
        ("A: Current string prefix (QUERY_INSTRUCTION + q)", lambda q: call_raw(f"{QUERY_INSTRUCTION}{q}", None)),
        ("B: Plain query (no instruction, no prefix)", lambda q: call_raw(q, None)),
    ]
    if native_supported:
        modes.extend(
            [
                (
                    "C: Native JSON instruction (BharatGen default)",
                    lambda q: call_raw(q, "Retrieve text based on user query."),
                ),
                (
                    "D: Native JSON instruction (EPFO domain-specific)",
                    lambda q: call_raw(
                        q,
                        "Retrieve the official EPFO, EPS pension, EDLI, or PMVBRY rule passage that answers the user query.",
                    ),
                ),
            ]
        )
    else:
        modes.append(
            (
                "C: Official BOS-style colon prefix ('Retrieve text based on user query.: ' + q)",
                lambda q: call_raw(f"Retrieve text based on user query.: {q}", None),
            )
        )

    print("\n=== DEV SET INSTRUCTION ABLATION (15 queries, 512-d Passage-Only + CSLS) ===")
    for name, fn in modes:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            vecs = list(pool.map(fn, queries))
        r = eval_dev(pass_mat, pass_ids, hub_excess, dev_items, vecs)
        print(
            f"  {name}\n"
            f"     Top-1={r['top1']} | Top-3={r['top3']} | "
            f"InScope min/med={r['in_min']}/{r['in_med']} | OOS max={r['oos_max']} | Gap={r['gap']:+.4f}"
        )


if __name__ == "__main__":
    main()