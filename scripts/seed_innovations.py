from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import embed, store
from src.drift_radar import PRESET_CIRCULARS
from src.engine import PFSaathiEngine
from src.scam_shield import (
    SCAM_BANK_PATH,
    SCAM_DEMO_SAMPLES,
    SCAM_PROTOTYPES,
    analyze_query,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()

    # 1. Embed & save 1024-d scam prototypes (sliced to 512-d at runtime)
    scam_ids = [p["id"] for p in SCAM_PROTOTYPES]
    scam_passages = [p["passage"] for p in SCAM_PROTOTYPES]
    print(f"Embedding {len(scam_passages)} EPFO scam prototypes via Param 2...")
    scam_vecs = embed.embed_documents(
        scam_passages,
        target_dim=1024,
        call_type="scam_bank_build",
    )
    np.savez_compressed(
        SCAM_BANK_PATH,
        vectors=scam_vecs.astype(np.float32),
        scam_ids=np.array(scam_ids),
    )
    print(f"Saved {SCAM_BANK_PATH} with shape {scam_vecs.shape}")

    # 2. Pre-cache all 4 multilingual scam demo samples + 4 real 2026 circulars at 1024-d
    cache = embed._load_demo_cache()
    texts_to_cache = [msg for _, msg in SCAM_DEMO_SAMPLES] + [c["text"] for c in PRESET_CIRCULARS]
    new_entries = {}
    for txt in texts_to_cache:
        key = txt.strip()
        if key not in cache or len(cache[key]) < 1024:
            vec, _ = embed.embed_query(key, target_dim=1024, allow_cache_fallback=True)
            new_entries[key] = vec
    if new_entries:
        embed.save_to_demo_cache(new_entries)
    print(f"Cached {len(new_entries)} new scam/circular demo embeddings in demo_cache.json")

    # 3. Empirical False-Positive & Detection Self-Test
    engine = PFSaathiEngine()
    print("\n=== SCAM SHIELD DETECTION CHECK (Should ALL be True) ===")
    for label, msg in SCAM_DEMO_SAMPLES:
        res = engine.answer_query(msg, log_unanswered=False, allow_cache_fallback=True)
        qv = np.asarray(res["query_vec"], dtype=np.float32)
        verdict = analyze_query(msg, qv, faq_top1_score=res.get("top1_score", 0.0))
        print(
            f"  [{'PASS' if verdict['is_scam'] else 'MISS'}] {label:28s} | "
            f"scam={verdict['scam_score']:.3f} vs faq={res.get('top1_score', 0.0):.3f} | "
            f"flags={len(verdict['red_flags'])} | cat={verdict['category']}"
        )

    benign_checks = [
        "How do I transfer my PF when switching jobs?",
        "UAN kya hota hai aur iska kya fayda hai?",
        "पीएफ खाते में नॉमिनी कैसे जोड़ें फॉर्म 2 ऑनलाइन कैसे भरें?",
        "UMANG app se face scan karke apna UAN number kaise generate kare",
        "Mandatory PF katne ke liye monthly salary ceiling 2026 mein kya hai?",
    ]
    print("\n=== BENIGN EPFO FALSE-POSITIVE CHECK (Should ALL be False) ===")
    for q in benign_checks:
        res = engine.answer_query(q, log_unanswered=False, allow_cache_fallback=True)
        qv = np.asarray(res["query_vec"], dtype=np.float32)
        verdict = analyze_query(q, qv, faq_top1_score=res.get("top1_score", 0.0))
        print(
            f"  [{'PASS' if not verdict['is_scam'] else 'FP!!'}] "
            f"scam={verdict['scam_score']:.3f} vs faq={res.get('top1_score', 0.0):.3f} | {q[:55]}"
        )


if __name__ == "__main__":
    main()