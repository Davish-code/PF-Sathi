import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import EMBED_DIM, FAQS_PATH, INDEX_PATH
from src import embed, store

DEMO_QUERIES = [
    # Hindi
    "नौकरी छोड़ने के बाद पीएफ का पैसा कब और कितना निकाल सकते हैं?",
    "कंपनी ने सैलरी से पीएफ काटा लेकिन जमा नहीं किया तो क्या करें?",
    # Marathi
    "नोकरी बदलल्यावर जुने पीएफ खाते नवीन कंपनीत कसे ट्रान्सफर करायचे?",
    # Tamil
    "முதல் வேலைக்கு சேரும் ஊழியர்களுக்கு 15000 ரூபாய் ஊக்கத்தொகை எப்படி கிடைக்கும்?",
    # Telugu
    "పీఎఫ్ పెన్షన్ ఎంత వస్తుంది మరియు ఏ వయసులో అర్హత ఉంటుంది?",
    # Bengali
    "কোম্পানির স্বাক্ষর ছাড়া অনলাইনে পিএফ ক্লেম করা যায় কি?",
    # Odia
    "ଚାକିରି ଛାଡ଼ିବା ପରେ ପିଏଫ୍ ଟଙ୍କା କେବେ ଉଠାଇ ପାରିବେ?",
    # Hinglish
    "UAN kya hota hai?",
    "UMANG app se face authentication karke naya UAN kaise banaye?",
    "2026 mein PF katne ki mandatory salary limit kitni ho gayi hai?",
    # Look-alike / Disambiguation test
    "job chhodne ke baad PF transfer karna hai ya withdraw?",
    # Out-of-scope (tests Abstention -> Unanswered Queue)
    "Income tax ITR file karne ki last date kya hai?",
    "PM Kisan Samman Nidhi ki agli kist kab aayegi?",
]


def main() -> None:
    store.init_db()
    if not FAQS_PATH.exists():
        raise FileNotFoundError("Run `python scripts/build_dataset.py` first.")

    with open(FAQS_PATH, "r", encoding="utf-8") as f:
        faqs = json.load(f)

    faq_ids = []
    texts = []
    row_types = []

    for item in faqs:
        # View 1: Canonical question title
        faq_ids.append(item["id"])
        texts.append(item["canonical_q"])
        row_types.append("title")

        # View 2: Full Question + Verified Answer passage (captures acronyms & definitions)
        faq_ids.append(item["id"])
        texts.append(f"{item['canonical_q']}\n{item['answer']}")
        row_types.append("passage")

        # Optional user/helpdesk variants if present
        for v in item.get("variants", []):
            if v.strip():
                faq_ids.append(item["id"])
                texts.append(v.strip())
                row_types.append("variant")

    print(f"Embedding {len(texts)} document views across {len(faqs)} FAQs (dim={EMBED_DIM})...")
    t0 = time.perf_counter()
    vectors = embed.embed_documents(texts, target_dim=EMBED_DIM, call_type="offline_index")
    elapsed = time.perf_counter() - t0

    np.savez_compressed(
        INDEX_PATH,
        vectors=vectors,
        faq_ids=np.array(faq_ids),
        texts=np.array(texts),
        row_types=np.array(row_types),
    )
    print(f"Saved {INDEX_PATH} | shape={vectors.shape} | time={elapsed:.1f}s")

    print(f"Pre-caching {len(DEMO_QUERIES)} multilingual demo queries for post-6PM resilience...")
    cached_vecs = {}
    for q in DEMO_QUERIES:
        vec, _ = embed.embed_query(q, target_dim=EMBED_DIM, allow_cache_fallback=False)
        cached_vecs[q] = vec
    embed.save_to_demo_cache(cached_vecs)
    print(f"Demo cache ready! Total demo queries cached: {len(cached_vecs)}")


if __name__ == "__main__":
    main()