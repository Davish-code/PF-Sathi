from pathlib import Path
import sys
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import embed, store
from src.embed import DOC_CACHE_PREFIX
from src.engine import PFSaathiEngine

OFFLINE_CLUSTER_RESOLUTIONS = [
    {
        "match_keyword": "EPS-95",
        "title": "How to check EPS-95 Higher Pension Joint Option status and demand notice (2026)?",
        "answer": (
            "Members who submitted the EPS-95 Joint Option for pension on higher/actual wages can track "
            "application status on the EPFO Unified Member Portal under 'Track Application Status for Pension on Higher Wages' "
            "using their UAN or Acknowledgement Number. Once the Field Office verifies wage details submitted by the employer, "
            "a Demand Letter for differential contribution plus interest is issued online with a 3-month payment window."
        ),
        "category": "Pension (EPS-95)",
        "source": "EPFO Higher Pension Portal Guidelines (2026)",
    },
    {
        "match_keyword": "UPI",
        "title": "How does EPFO 3.0 instant PF advance withdrawal via BHIM UPI / ATM work (2026)?",
        "answer": (
            "Under EPFO 3.0 auto-settlement upgrades, eligible KYC-verified members with Aadhaar-seeded UAN and linked "
            "bank accounts can initiate instant auto-settled PF advance claims (illness, housing, marriage, education) "
            "up to the notified auto-claim threshold via UMANG / BHIM UPI integration without employer attestation. "
            "EPFO never asks for UPI PIN, UAN password, or third-party APK installs."
        ),
        "category": "EPFO 3.0 & Digital Claims",
        "source": "EPFO 3.0 Digital Rollout Advisory (2026)",
    },
]

PRIVACY_DEMO_RAW = (
    "Mera UAN 100999888777 aur phone 9876543210 hai, job change ke baad purana PF transfer kaise kare?"
)

SELF_HEAL_VERIFY_QUERIES = [
    "ईपीएस-95 में असली वेतन पर ज्यादा पेंशन के लिए जॉइंट ऑप्शन आवेदन की स्थिति कैसे देखें?",
    "EPFO 3.0 mein BHIM UPI app se turant PF advance withdrawal kaise nikal sakte hain?",
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()
    engine = PFSaathiEngine()
    entries: Dict[str, np.ndarray] = {}

    # 1. Run through engine's exact PII redactor and cache the masked query at 1024-d
    res = engine.answer_query(PRIVACY_DEMO_RAW, log_unanswered=False, allow_cache_fallback=False)
    masked_q = res["masked_query"]
    print(f"Privacy Demo masked: {masked_q} | redacted={res.get('pii_redacted')}")
    q_vec, _ = embed.embed_query(masked_q, target_dim=1024, allow_cache_fallback=False, force_live=True)
    entries[masked_q] = q_vec

    # 2. Cache Tab 1 post-publish verification queries at 1024-d
    for vq in SELF_HEAL_VERIFY_QUERIES:
        vec, _ = embed.embed_query(vq, target_dim=1024, allow_cache_fallback=False, force_live=True)
        entries[vq] = vec

    # 3. Cache Tab 2 "Publish Live" passage vectors as 'doc::...' (NO instruction, 1024-d)
    passages = [f"Question: {r['title'].strip()}\nAnswer: {r['answer'].strip()}" for r in OFFLINE_CLUSTER_RESOLUTIONS]
    doc_vecs = embed.embed_documents(
        passages,
        target_dim=1024,
        call_type="offline_demo_seed",
        allow_cache_fallback=False,
    )
    for passage, vec in zip(passages, doc_vecs):
        entries[f"{DOC_CACHE_PREFIX}{passage}"] = vec

    embed.save_to_demo_cache(entries)
    print(f"Saved {len(entries)} offline-proofing vectors (queries + doc:: passages) into data/demo_cache.json!")


if __name__ == "__main__":
    main()