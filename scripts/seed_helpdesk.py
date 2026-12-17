from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import CLUSTER_SIM_THRESHOLD, EMBED_DIM
from src import embed, store
from src.engine import PFSaathiEngine, cluster_unanswered_queue

# Two genuine 2026 EPFO policy gaps NOT in the static FAQ base,
# each asked in 3 different Indian languages to demonstrate cross-lingual clustering.
SEED_PENDING_QUERIES = [
    # Cluster A: EPFO 3.0 UPI / ATM PF Withdrawal (Hindi, Tamil, Marathi)
    "EPFO 3.0 से UPI या ATM कार्ड से PF का पैसा कैसे निकालें?",
    "EPFO 3.0 மூலம் UPI அல்லது ATM வழியாக PF பணத்தை எப்படி எடுப்பது?",
    "EPFO 3.0 अंतर्गत UPI किंवा ATM मधून PF चे पैसे कसे काढायचे?",
    # Cluster B: EPS-95 Higher Pension Application Status (Bengali, Odia, Hinglish)
    "EPS-95 হায়ার পেনশনের যৌথ বিকল্প ফর্মের স্ট্যাটাস কীভাবে দেখব?",
    "EPS-95 ଅଧିକ ପେନସନ୍ ଯୁଗ୍ମ ବିକଳ୍ପ ଆବେଦନର ସ୍ଥିତି କିପରି ଯାଞ୍ଚ କରିବେ?",
    "EPS 95 higher pension joint option application status kaise check kare?",
]


def main() -> None:
    store.init_db()
    existing = store.get_pending_unanswered()
    if existing:
        print(f"Pending queue already has {len(existing)} item(s). Skipping duplicate seed.")
        return

    engine = PFSaathiEngine(embed_dim=EMBED_DIM)
    cached_vecs = {}

    print(f"Seeding {len(SEED_PENDING_QUERIES)} multilingual unanswered queries via Param 2...")
    for q in SEED_PENDING_QUERIES:
        vec, _ = embed.embed_query(q, target_dim=EMBED_DIM, allow_cache_fallback=True)
        cached_vecs[q] = vec
        cands = engine.rank_faqs(vec, top_k=1)
        top_score = cands[0]["score"] if cands else 0.0
        top_fid = cands[0]["faq_id"] if cands else ""
        store.add_unanswered(
            masked_query=q,
            top_score=top_score,
            top_faq_id=top_fid,
            embedding=vec,
        )

    embed.save_to_demo_cache(cached_vecs)

    clusters = cluster_unanswered_queue(threshold=CLUSTER_SIM_THRESHOLD)
    print(f"\nSeeded {len(SEED_PENDING_QUERIES)} queries -> grouped into {len(clusters)} cross-lingual cluster(s):")
    for idx, c in enumerate(clusters, 1):
        print(f"  Cluster #{idx} ({c['unique_variants']} langs, {c['total_asks']} asks): {c['representative_query']}")


if __name__ == "__main__":
    main()