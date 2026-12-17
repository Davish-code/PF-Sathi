from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import embed, store
from src.config import DATA_DIR, MAX_WORKERS
from src.drift_radar import PRESET_CIRCULARS
from src.scam_shield import SCAM_DEMO_SAMPLES

UI_SAMPLES: List[str] = [
    "नौकरी छोड़ने के बाद पीएफ का पैसा कब और कितना निकाल सकते हैं?",
    "नोकरी बदलल्यावर जुने पीएफ खाते नवीन कंपनीत कसे ट्रान्सफर करायचे?",
    "முதல் வேலைக்கு சேரும் ஊழியர்களுக்கு 15000 ரூபாய் ஊக்கத்தொகை எப்படி கிடைக்கும்?",
    "పీఎఫ్ పెన్షన్ ఏ వయసులో వస్తుంది?",
    "ଚାକିରି ଛାଡ଼ିବା ପରେ ପିଏଫ୍ ଟଙ୍କା କେବେ ଉଠାଇ ପାରିବେ?",
    "2026 mein PF katne ki mandatory salary limit kitni ho gayi hai?",
    "job chhodne ke baad PF transfer karna hai ya withdraw?",
    "Income tax ITR file karne ki last date kya hai?",
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()
    dev = json.load(open(DATA_DIR / "eval_dev.json", encoding="utf-8"))
    test = json.load(open(DATA_DIR / "eval_test.json", encoding="utf-8"))

    all_queries: List[str] = []
    for q in (
        [x["query"] for x in dev]
        + [x["query"] for x in test]
        + UI_SAMPLES
        + [msg for _, msg in SCAM_DEMO_SAMPLES]
        + [c["text"] for c in PRESET_CIRCULARS]
    ):
        clean = q.strip()
        if clean and clean not in all_queries:
            all_queries.append(clean)

    print(f"Re-embedding {len(all_queries)} queries with native JSON instruction at 1024-d...")

    def _embed_one(q: str):
        vec, _ = embed.embed_query(q, target_dim=1024, allow_cache_fallback=False, force_live=True)
        return q, vec

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        pairs = list(pool.map(_embed_one, all_queries))

    entries: Dict[str, np.ndarray] = {q: v for q, v in pairs}
    embed.save_to_demo_cache(entries, overwrite=True)
    print(f"Replaced data/demo_cache.json with {len(entries)} fresh native-instruction 1024-d vectors.")


if __name__ == "__main__":
    main()