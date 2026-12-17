from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import drift_radar, embed, scam_shield, store
from src.engine import PFSaathiEngine

# Simulate post-6:00 PM IST API cutoff (zero API key)
embed.PARAM2_API_KEY = ""
embed.set_runtime_api_key("")

SAMPLE_QUERIES = [
    "नौकरी छोड़ने के बाद पीएफ का पैसा कब और कितना निकाल सकते हैं?",
    "नोकरी बदलल्यावर जुने पीएफ खाते नवीन कंपनीत कसे ट्रान्सफर करायचे?",
    "முதல் வேலைக்கு சேரும் ஊழியர்களுக்கு 15000 ரூபாய் ஊக்கத்தொகை எப்படி கிடைக்கும்?",
    "పీఎఫ్ పెన్షన్ ఏ వయసులో వస్తుంది?",
    "ଚାକିରି ଛାଡ଼ିବା ପରେ ପିଏଫ୍ ଟଙ୍କା କେବେ ଉଠାଇ ପାରିବେ?",
    "2026 mein PF katne ki mandatory salary limit kitni ho gayi hai?",
    "job chhodne ke baad PF transfer karna hai ya withdraw?",
    "Income tax ITR file karne ki last date kya hai?",
    "Mera UAN 100999888777 aur phone 9876543210 hai, job change ke baad purana PF transfer kaise kare?",
    "ईपीएस-95 में असली वेतन पर ज्यादा पेंशन के लिए जॉइंट ऑप्शन आवेदन की स्थिति कैसे देखें?",
    "EPFO 3.0 mein BHIM UPI app se turant PF advance withdrawal kaise nikal sakte hain?",
]

OFFLINE_PUBLISH_PASSAGES = [
    (
        "Question: How to check EPS-95 Higher Pension Joint Option status and demand notice (2026)?\n"
        "Answer: Members who submitted the EPS-95 Joint Option for pension on higher/actual wages can track "
        "application status on the EPFO Unified Member Portal under 'Track Application Status for Pension on Higher Wages' "
        "using their UAN or Acknowledgement Number. Once the Field Office verifies wage details submitted by the employer, "
        "a Demand Letter for differential contribution plus interest is issued online with a 3-month payment window."
    ),
    (
        "Question: How does EPFO 3.0 instant PF advance withdrawal via BHIM UPI / ATM work (2026)?\n"
        "Answer: Under EPFO 3.0 auto-settlement upgrades, eligible KYC-verified members with Aadhaar-seeded UAN and linked "
        "bank accounts can initiate instant auto-settled PF advance claims (illness, housing, marriage, education) "
        "up to the notified auto-claim threshold via UMANG / BHIM UPI integration without employer attestation. "
        "EPFO never asks for UPI PIN, UAN password, or third-party APK installs."
    ),
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()
    engine = PFSaathiEngine()
    failures = []

    for q in SAMPLE_QUERIES:
        try:
            res = engine.answer_query(q, log_unanswered=False, allow_cache_fallback=True)
            assert res["embed_source"] == "demo_cache"
        except Exception as exc:
            failures.append(f"Tab1 query failed: {q[:45]} -> {exc}")

    for label, msg in scam_shield.SCAM_DEMO_SAMPLES:
        try:
            res = engine.answer_query(msg, log_unanswered=False, allow_cache_fallback=True)
            assert res["embed_source"] == "demo_cache"
        except Exception as exc:
            failures.append(f"Scam demo failed: {label} -> {exc}")

    for circ in drift_radar.PRESET_CIRCULARS:
        try:
            dr = drift_radar.analyze_circular(engine, circ["text"], top_k=3)
            assert dr["embed_source"] == "demo_cache"
        except Exception as exc:
            failures.append(f"Drift circular failed: {circ['title']} -> {exc}")

    try:
        vecs = embed.embed_documents(
            OFFLINE_PUBLISH_PASSAGES,
            target_dim=engine.embed_dim,
            call_type="offline_stress_test",
            allow_cache_fallback=True,
        )
        assert vecs.shape == (len(OFFLINE_PUBLISH_PASSAGES), engine.embed_dim)
    except Exception as exc:
        failures.append(f"Tab2 Publish doc:: cache failed -> {exc}")

    if failures:
        print("OFFLINE STRESS TEST FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit(1)

    total = (
        len(SAMPLE_QUERIES)
        + len(scam_shield.SCAM_DEMO_SAMPLES)
        + len(drift_radar.PRESET_CIRCULARS)
        + len(OFFLINE_PUBLISH_PASSAGES)
    )
    print(f"PASS: All {total} demo flows (Tab 1 + Privacy + Scam Shield + Drift Radar + Tab 2 Publish) work 100% OFFLINE with zero API key!")


if __name__ == "__main__":
    main()