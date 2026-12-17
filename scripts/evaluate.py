import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    DATA_DIR,
    DISAMBIG_MARGIN,
    EMBED_DIM,
    HUB_PENALTY_ALPHA,
    HUB_TOP_K,
    INDEX_PATH,
    RESULTS_DIR,
)
from src import embed, store
from src.engine import compute_hub_excess

DEV_PATH = DATA_DIR / "eval_dev.json"
TEST_PATH = DATA_DIR / "eval_test.json"
REPORT_PATH = RESULTS_DIR / "eval_report.json"

# Dev Set (15 queries): used ONLY to calibrate TAU_LOW & TAU_HIGH
DEV_SET: List[Dict[str, Any]] = [
    {"query": "How do I transfer my PF when switching jobs?", "lang": "English", "tier": "High-Resource", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "UAN kya hota hai aur iska kya fayda hai?", "lang": "Hinglish", "tier": "Code-Mixed", "expected_faq_id": "epfo_001", "type": "in_scope"},
    {"query": "नौकरी छोड़ने के बाद पीएफ का पैसा कब निकाल सकते हैं?", "lang": "Hindi", "tier": "High-Resource", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "नवीन कंपनीत जुने पीएफ खाते कसे ट्रान्सफर करायचे?", "lang": "Marathi", "tier": "High-Resource", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "முதல் வேலைக்கு சேரும் ஊழியர்களுக்கு 15000 ரூபாய் ஊக்கத்தொகை எப்படி கிடைக்கும்?", "lang": "Tamil", "tier": "High-Resource", "expected_faq_id": "epfo_049", "type": "in_scope"},
    {"query": "పీఎఫ్ పెన్షన్ ఏ వయసులో వస్తుంది?", "lang": "Telugu", "tier": "High-Resource", "expected_faq_id": "member_092", "type": "in_scope"},
    {"query": "কোম্পানির স্বাক্ষর ছাড়া অনলাইনে পিএফ ক্লেম করা যায় কি?", "lang": "Bengali", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "નોકરી બદલ્યા પછી પીએફ ખાતું કેવી રીતે ટ્રાન્સફર કરવું?", "lang": "Gujarati", "tier": "High-Resource", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "ನೌಕರಿ ಬಿಟ್ಟ ನಂತರ ಪಿಎಫ್ ಹಣವನ್ನು ಯಾವಾಗ ಹಿಂಪಡೆಯಬಹುದು?", "lang": "Kannada", "tier": "High-Resource", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "ജോലി മാറുമ്പോൾ പഴയ പിഎഫ് അക്കൗണ്ട് എങ്ങനെ ട്രാൻസ്ഫർ ചെയ്യാം?", "lang": "Malayalam", "tier": "High-Resource", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "ਨੌਕਰੀ ਛੱਡਣ ਤੋਂ ਬਾਅਦ ਪੀਐਫ ਦੇ ਪੈਸੇ ਕਦੋਂ ਕਢਵਾ ਸਕਦੇ ਹਾਂ?", "lang": "Punjabi", "tier": "High-Resource", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "ملازمت چھوڑنے کے بعد پی ایف کی رقم کب نکالی جا سکتی ہے؟", "lang": "Urdu", "tier": "High-Resource", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "How to apply for PM Kisan Samman Nidhi installment?", "lang": "English", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "आयकर रिटर्न ITR भरने की अंतिम तिथि क्या है?", "lang": "Hindi", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "பான் கார்டு மற்றும் ஆதார் இணைப்பது எப்படி?", "lang": "Tamil", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
]

# Held-Out Test Set (35 queries): 100% unseen, spans ALL 22 Scheduled Indian Languages + English + Hinglish
TEST_SET: List[Dict[str, Any]] = [
    {"query": "What is the maximum EDLI death insurance benefit for an EPF member?", "lang": "English", "tier": "High-Resource", "expected_faq_id": "member_053", "type": "in_scope"},
    {"query": "malik salary se PF kaat raha hai par jama nahi kar raha kya kare", "lang": "Hinglish", "tier": "Code-Mixed", "expected_faq_id": "member_059", "type": "in_scope"},
    {"query": "पीएफ खाते में नॉमिनी कैसे जोड़ें फॉर्म 2 ऑनलाइन कैसे भरें?", "lang": "Hindi", "tier": "High-Resource", "expected_faq_id": "member_121", "type": "in_scope"},
    {"query": "कंपनीच्या सहीशिवाय ऑनलाइन पीएफ क्लेम कसा करायचा?", "lang": "Marathi", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "வேலை மாறும்போது பழைய பிஎஃப் கணக்கை புதிய நிறுவனத்திற்கு மாற்றுவது எப்படி?", "lang": "Tamil", "tier": "High-Resource", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "యజమాని సంతకం లేకుండా ఆన్‌లైన్‌లో పీఎఫ్ క్లెయిమ్ చేయవచ్చా?", "lang": "Telugu", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "চাকরি ছাড়ার পর কত দিন পর্যন্ত পিএফ অ্যাকাউন্টে সুদ পাওয়া যায়?", "lang": "Bengali", "tier": "High-Resource", "expected_faq_id": "member_025", "type": "in_scope"},
    {"query": "કંપનીની સહી વગર ઓનલાઈન પીએફ ક્લેમ કેવી રીતે કરવો?", "lang": "Gujarati", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "ಕಂಪನಿಯ ಸಹಿ ಇಲ್ಲದೆ ಆನ್‌ಲೈನ್‌ನಲ್ಲಿ ಪಿಎಫ್ ಕ್ಲೈಮ್ ಮಾಡುವುದು ಹೇಗೆ?", "lang": "Kannada", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "തൊഴിലുടമയുടെ ഒപ്പില്ലാതെ ഓൺലൈനായി പിഎഫ് ക്ലെയിം ചെയ്യാൻ കഴിയുമോ?", "lang": "Malayalam", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "ਕੰਪਨੀ ਦੇ ਦਸਤਖਤ ਤੋਂ ਬਿਨਾਂ ਆਨਲਾਈਨ ਪੀਐਫ ਕਲੇਮ ਕਿਵੇਂ ਕਰੀਏ?", "lang": "Punjabi", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "آجر کے دستخط کے بغیر آن لائن پی ایف کلیم کیسے جمع کرائیں؟", "lang": "Urdu", "tier": "High-Resource", "expected_faq_id": "member_081", "type": "in_scope"},
    {"query": "চাকৰি সলনি কৰিলে পুৰণি পিএফ একাউণ্ট কেনেকৈ ট্ৰেন্সফাৰ কৰিব?", "lang": "Assamese", "tier": "Scheduled-Indic", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "ଚାକିରି ଛାଡ଼ିବା ପରେ ପିଏଫ୍ ଟଙ୍କା କେବେ ଉଠାଇ ପାରିବେ?", "lang": "Odia", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "नोकरी बदलला पर पुरान पीएफ खाता केना ट्रांसफर करी?", "lang": "Maithili", "tier": "Scheduled-Indic", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "जागिर छोडेपछि पीएफ को पैसा कहिले निकाल्न सकिन्छ?", "lang": "Nepali", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "नोकरी बदल्ल्यार पोरनें पीएफ खातें नव्या कंपनींत कशें ट्रान्सफर करचें?", "lang": "Konkani", "tier": "Scheduled-Indic", "expected_faq_id": "member_034", "type": "in_scope"},
    {"query": "नौकरी छोड़ने दे बाद पीएफ दा पैसा कदूं कढाई सकदे आं?", "lang": "Dogri", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "साखरि नागारनायनि उनाव पीएफ रां माब्ला दिहुननो हायो?", "lang": "Bodo", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "থবক থাদোক্লবা মতুংদা পিএফকী শেল করম্বা মতমদা লৌথোকপা য়াগনি?", "lang": "Manipuri", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "कः यूएएन (UAN) इति किम् अस्ति?", "lang": "Sanskrit", "tier": "Scheduled-Indic", "expected_faq_id": "epfo_001", "type": "in_scope"},
    {"query": "نوکری تراونہ پتہ پی ایف پونسہ کر ہیکو کڈتھ؟", "lang": "Kashmiri", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "نوڪري ڇڏڻ کان پوءِ پي ايف جا پئسا ڪڏهن ڪڍي سگهجن ٿا؟", "lang": "Sindhi", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "ᱠᱟᱹᱢᱤ ᱵᱟᱹᱜᱤ ᱛᱟᱭᱚᱢ ᱯᱤᱮᱯᱷ ᱴᱟᱠᱟ ᱛᱤᱥ ᱚᱰᱚᱠ ᱜᱟᱱᱚᱜᱼᱟ?", "lang": "Santali", "tier": "Scheduled-Indic", "expected_faq_id": "member_033", "type": "in_scope"},
    {"query": "PF transfer ho gaya par pension ka paisa transfer nahi dikh raha", "lang": "Hinglish", "tier": "Look-Alike", "expected_faq_id": "member_127", "type": "in_scope"},
    {"query": "UMANG app se face scan karke apna UAN number kaise generate kare", "lang": "Hinglish", "tier": "Look-Alike", "expected_faq_id": "epfo_073", "type": "in_scope"},
    {"query": "Mandatory PF katne ke liye monthly salary ceiling 2026 mein kya hai?", "lang": "Hinglish", "tier": "Look-Alike", "expected_faq_id": "member_039", "type": "in_scope"},
    {"query": "Pensioner ko har saal Digital Life Certificate Jeevan Pramaan kab dena hota hai?", "lang": "Hinglish", "tier": "Look-Alike", "expected_faq_id": "member_116", "type": "in_scope"},
    {"query": "EPFO portal par Date of Exit Mark Exit kaise update karein?", "lang": "Hinglish", "tier": "Look-Alike", "expected_faq_id": "member_128", "type": "in_scope"},
    {"query": "How is monthly EPS 1995 pension calculated from pensionable salary?", "lang": "English", "tier": "Look-Alike", "expected_faq_id": "member_087", "type": "in_scope"},
    {"query": "How to apply for a new passport online in India?", "lang": "English", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "आयुष्मान भारत गोल्डन कार्ड कैसे बनवाएं?", "lang": "Hindi", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "ரயில் டிக்கெட் முன்பதிவு ரத்து செய்வது எப்படி?", "lang": "Tamil", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "SBI home loan interest rate kya chal raha hai?", "lang": "Hinglish", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
    {"query": "মমতা বন্দ্যোপাধ্যায়ের লক্ষ্মীর ভাণ্ডার প্রকল্পের টাকা কবে ঢুকবে?", "lang": "Bengali", "tier": "Out-of-Scope", "expected_faq_id": None, "type": "out_of_scope"},
]


def _write_eval_files() -> None:
    with open(DEV_PATH, "w", encoding="utf-8") as f:
        json.dump(DEV_SET, f, indent=2, ensure_ascii=False)
    with open(TEST_PATH, "w", encoding="utf-8") as f:
        json.dump(TEST_SET, f, indent=2, ensure_ascii=False)


def _slice_norm_matrix(mat: np.ndarray, dim: int) -> np.ndarray:
    sliced = mat[:, :dim].astype(np.float32)
    norms = np.maximum(np.linalg.norm(sliced, axis=1, keepdims=True), 1e-12)
    return (sliced / norms).astype(np.float32)


def _slice_norm_vecs(vecs: List[np.ndarray], dim: int) -> List[np.ndarray]:
    out = []
    for v in vecs:
        s = v[:dim].astype(np.float32)
        out.append((s / max(float(np.linalg.norm(s)), 1e-12)).astype(np.float32))
    return out


def _load_or_embed_1024(items: List[Dict[str, Any]]) -> List[np.ndarray]:
    cache = embed._load_demo_cache()
    vecs: List[np.ndarray] = []
    new_cache: Dict[str, np.ndarray] = {}

    for item in items:
        q = item["query"].strip()
        if q in cache and len(cache[q]) >= 1024:
            v = np.asarray(cache[q][:1024], dtype=np.float32)
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            vecs.append(v)
        else:
            v, _ = embed.embed_query(q, target_dim=1024, allow_cache_fallback=True)
            vecs.append(v)
            new_cache[q] = v

    if new_cache:
        embed.save_to_demo_cache(new_cache)
    return vecs


def _score_matrix(
    matrix: np.ndarray,
    row_faq_ids: List[str],
    items: List[Dict[str, Any]],
    q_vecs: List[np.ndarray],
    tau_high: float,
    tau_low: float,
    disambig_margin: float = DISAMBIG_MARGIN,
    hub_excess: Optional[np.ndarray] = None,
    hub_alpha: float = 0.0,
) -> Dict[str, Any]:
    in_scope_total = 0
    top1_hits = 0
    top3_hits = 0
    false_abstains = 0
    in_scope_scores: List[float] = []

    oos_total = 0
    oos_abstained = 0
    oos_scores: List[float] = []

    tier_stats: Dict[str, Dict[str, int]] = {}
    details = []

    for item, qv in zip(items, q_vecs):
        scores = matrix @ qv
        if hub_excess is not None and hub_alpha != 0.0:
            scores = scores - (hub_alpha * hub_excess)

        best_per_faq: Dict[str, float] = {}
        for idx, sc in enumerate(scores.tolist()):
            fid = row_faq_ids[idx]
            if fid not in best_per_faq or sc > best_per_faq[fid]:
                best_per_faq[fid] = sc

        ranked = sorted(best_per_faq.items(), key=lambda kv: kv[1], reverse=True)[:3]
        s1 = ranked[0][1] if ranked else 0.0
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = s1 - s2

        if s1 >= tau_high and margin >= disambig_margin:
            zone = "clear"
        elif s1 >= tau_low:
            zone = "disambiguate"
        else:
            zone = "abstain"

        top_ids = [r[0] for r in ranked]
        expected = item["expected_faq_id"]
        tier = item["tier"]
        tier_stats.setdefault(tier, {"total": 0, "top1": 0, "top3": 0, "abstained": 0})
        tier_stats[tier]["total"] += 1

        if item["type"] == "in_scope":
            in_scope_total += 1
            in_scope_scores.append(s1)
            if top_ids and top_ids[0] == expected:
                top1_hits += 1
                tier_stats[tier]["top1"] += 1
            if expected in top_ids:
                top3_hits += 1
                tier_stats[tier]["top3"] += 1
            if zone == "abstain":
                false_abstains += 1
                tier_stats[tier]["abstained"] += 1
        else:
            oos_total += 1
            oos_scores.append(s1)
            if zone == "abstain":
                oos_abstained += 1
                tier_stats[tier]["abstained"] += 1

        details.append(
            {
                "query": item["query"],
                "lang": item["lang"],
                "tier": tier,
                "type": item["type"],
                "expected": expected,
                "pred_top1": top_ids[0] if top_ids else None,
                "pred_top3": top_ids,
                "score": round(s1, 4),
                "zone": zone,
            }
        )

    return {
        "in_scope_total": in_scope_total,
        "top1_accuracy": round(top1_hits / max(in_scope_total, 1), 4),
        "top3_accuracy": round(top3_hits / max(in_scope_total, 1), 4),
        "false_abstain_rate": round(false_abstains / max(in_scope_total, 1), 4),
        "oos_total": oos_total,
        "oos_abstention_recall": round(oos_abstained / max(oos_total, 1), 4),
        "in_scope_score_band": {
            "min": round(min(in_scope_scores), 4) if in_scope_scores else 0.0,
            "median": round(float(np.median(in_scope_scores)), 4) if in_scope_scores else 0.0,
            "max": round(max(in_scope_scores), 4) if in_scope_scores else 0.0,
        },
        "oos_score_band": {
            "min": round(min(oos_scores), 4) if oos_scores else 0.0,
            "median": round(float(np.median(oos_scores)), 4) if oos_scores else 0.0,
            "max": round(max(oos_scores), 4) if oos_scores else 0.0,
        },
        "tier_breakdown": tier_stats,
        "predictions": details,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()
    _write_eval_files()

    with open(DEV_PATH, "r", encoding="utf-8") as f:
        dev_items = json.load(f)
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_items = json.load(f)

    npz = np.load(INDEX_PATH, allow_pickle=False)
    full_matrix = npz["vectors"].astype(np.float32)
    full_ids = [str(x) for x in npz["faq_ids"].tolist()]
    row_types = [str(x) for x in npz["row_types"].tolist()] if "row_types" in npz else ["passage"] * len(full_ids)

    title_mask = [rt == "title" for rt in row_types]
    passage_mask = [rt == "passage" for rt in row_types]

    title_matrix_1024 = full_matrix[title_mask]
    title_ids = [fid for fid, keep in zip(full_ids, title_mask) if keep]

    passage_matrix_1024 = full_matrix[passage_mask] if any(passage_mask) else full_matrix
    passage_ids = [fid for fid, keep in zip(full_ids, passage_mask) if keep] if any(passage_mask) else full_ids

    t0 = time.perf_counter()
    print(f"Loading/embedding Dev ({len(dev_items)}) & Held-Out Test ({len(test_items)}) sets...")
    dev_vecs_1024 = _load_or_embed_1024(dev_items)
    test_vecs_1024 = _load_or_embed_1024(test_items)

    # Active production config: Passage-Only + CSLS Hubness Correction at EMBED_DIM (512-d)
    active_mat = _slice_norm_matrix(passage_matrix_1024, EMBED_DIM)
    active_hub = compute_hub_excess(active_mat, passage_ids, top_k=HUB_TOP_K)
    active_dev_vecs = _slice_norm_vecs(dev_vecs_1024, EMBED_DIM)
    active_test_vecs = _slice_norm_vecs(test_vecs_1024, EMBED_DIM)

    # 1. Calibrate TAU_LOW strictly on Dev (overall accuracy across all 15 Dev queries,
    #    tie-broken by in-scope retention, taking the midpoint of the optimal band)
    cand_grid = [round(x, 2) for x in np.arange(0.64, 0.78, 0.01)]
    scored_cands = []
    for cand_low in cand_grid:
        cand_high = round(min(cand_low + 0.05, 0.82), 2)
        res = _score_matrix(
            active_mat, passage_ids, dev_items, active_dev_vecs,
            cand_high, cand_low, hub_excess=active_hub, hub_alpha=HUB_PENALTY_ALPHA,
        )
        in_kept = round((1.0 - res["false_abstain_rate"]) * res["in_scope_total"])
        oos_kept = round(res["oos_abstention_recall"] * res["oos_total"])
        total_acc = (in_kept + oos_kept) / max(res["in_scope_total"] + res["oos_total"], 1)
        retention = 1.0 - res["false_abstain_rate"]
        scored_cands.append((round(total_acc, 6), round(retention, 6), cand_low))

    best_key = max((a, r) for a, r, _ in scored_cands)
    optimal_lows = [c for a, r, c in scored_cands if (a, r) == best_key]
    best_tau_low = round(float(np.mean(optimal_lows)), 2)
    best_tau_high = round(min(best_tau_low + 0.05, 0.82), 2)

    dev_report = _score_matrix(
        active_mat, passage_ids, dev_items, active_dev_vecs,
        best_tau_high, best_tau_low, hub_excess=active_hub, hub_alpha=HUB_PENALTY_ALPHA,
    )
    test_report = _score_matrix(
        active_mat, passage_ids, test_items, active_test_vecs,
        best_tau_high, best_tau_low, hub_excess=active_hub, hub_alpha=HUB_PENALTY_ALPHA,
    )

    # 2. Index & Scoring Strategy Ablation (zero extra API calls)
    title_only_rep = _score_matrix(title_matrix_1024, title_ids, test_items, test_vecs_1024, best_tau_high, best_tau_low)
    dual_view_rep = _score_matrix(full_matrix, full_ids, test_items, test_vecs_1024, best_tau_high, best_tau_low)
    passage_raw_rep = _score_matrix(active_mat, passage_ids, test_items, active_test_vecs, best_tau_high, best_tau_low)

    index_ablation = [
        {
            "index_strategy": "Title-Only (1024-d, raw cosine)",
            "vectors": int(title_matrix_1024.shape[0]),
            "index_kb": round(title_matrix_1024.nbytes / 1024, 1),
            "top1_accuracy": title_only_rep["top1_accuracy"],
            "top3_accuracy": title_only_rep["top3_accuracy"],
        },
        {
            "index_strategy": "Dual-View Title + Passage (1024-d, max-pool)",
            "vectors": int(full_matrix.shape[0]),
            "index_kb": round(full_matrix.nbytes / 1024, 1),
            "top1_accuracy": dual_view_rep["top1_accuracy"],
            "top3_accuracy": dual_view_rep["top3_accuracy"],
        },
        {
            "index_strategy": f"Passage-Only ({EMBED_DIM}-d Matryoshka, raw cosine)",
            "vectors": int(active_mat.shape[0]),
            "index_kb": round(active_mat.nbytes / 1024, 1),
            "top1_accuracy": passage_raw_rep["top1_accuracy"],
            "top3_accuracy": passage_raw_rep["top3_accuracy"],
        },
        {
            "index_strategy": f"Passage-Only + CSLS Hubness ({EMBED_DIM}-d, alpha={HUB_PENALTY_ALPHA}) [Active]",
            "vectors": int(active_mat.shape[0]),
            "index_kb": round(active_mat.nbytes / 1024, 1),
            "top1_accuracy": test_report["top1_accuracy"],
            "top3_accuracy": test_report["top3_accuracy"],
        },
    ]

    # 3. Matryoshka Dimension Trade-Off (Passage-Only + CSLS Hubness)
    matryoshka_rows = []
    for dim in [1024, 512, 256]:
        mat_d = _slice_norm_matrix(passage_matrix_1024, dim)
        hub_d = compute_hub_excess(mat_d, passage_ids, top_k=HUB_TOP_K)
        q_vecs_d = _slice_norm_vecs(test_vecs_1024, dim)
        rep_d = _score_matrix(
            mat_d, passage_ids, test_items, q_vecs_d,
            best_tau_high, best_tau_low, hub_excess=hub_d, hub_alpha=HUB_PENALTY_ALPHA,
        )
        matryoshka_rows.append(
            {
                "dimensions": dim,
                "index_kb": round(mat_d.nbytes / 1024, 1),
                "top1_accuracy": rep_d["top1_accuracy"],
                "top3_accuracy": rep_d["top3_accuracy"],
                "false_abstain_rate": rep_d["false_abstain_rate"],
                "oos_abstention_recall": rep_d["oos_abstention_recall"],
            }
        )

    final_report = {
        "model": "param2-embedding",
        "retrieval_strategy": "passage_only_csls",
        "active_dim": EMBED_DIM,
        "hub_penalty_alpha": HUB_PENALTY_ALPHA,
        "zero_shot_no_variants": True,
        "languages_evaluated": 23,
        "tuned_thresholds": {
            "tau_high": best_tau_high,
            "tau_low": best_tau_low,
            "disambig_margin": DISAMBIG_MARGIN,
        },
        "dev_summary": {k: v for k, v in dev_report.items() if k != "predictions"},
        "test_summary": {k: v for k, v in test_report.items() if k != "predictions"},
        "index_ablation": index_ablation,
        "matryoshka_ablation": matryoshka_rows,
        "test_predictions": test_report["predictions"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print(f"\n=== ZERO-SHOT 23-LANGUAGE HELD-OUT TEST RESULTS ({EMBED_DIM}-d Passage-Only + CSLS a={HUB_PENALTY_ALPHA}) ===")
    print(f"Tuned Thresholds  : tau_high={best_tau_high}, tau_low={best_tau_low}, margin={DISAMBIG_MARGIN}")
    print(f"Dev Top-1 / Top-3 : {dev_report['top1_accuracy']*100:.1f}% / {dev_report['top3_accuracy']*100:.1f}% (OOS={dev_report['oos_abstention_recall']*100:.1f}%)")
    print(f"Test Top-1        : {test_report['top1_accuracy']*100:.1f}% ({test_report['in_scope_total']} queries)")
    print(f"Test Top-3        : {test_report['top3_accuracy']*100:.1f}%")
    print(f"False Abstain     : {test_report['false_abstain_rate']*100:.1f}%")
    print(f"OOS Abstention    : {test_report['oos_abstention_recall']*100:.1f}% ({test_report['oos_total']} OOS queries)")
    print(f"In-Scope Scores   : {test_report['in_scope_score_band']}")
    print(f"OOS Scores        : {test_report['oos_score_band']}")

    print("\nIndex & Scoring Ablation:")
    for row in index_ablation:
        print(f"  {row['index_strategy']}: Top-1={row['top1_accuracy']*100:.1f}%, Top-3={row['top3_accuracy']*100:.1f}% ({row['vectors']} vecs, {row['index_kb']} KB)")

    print("\nMatryoshka Dimension Trade-Off (Passage-Only + CSLS):")
    for row in matryoshka_rows:
        print(f"  {row['dimensions']}d -> Top-1: {row['top1_accuracy']*100:.1f}%, Top-3: {row['top3_accuracy']*100:.1f}%, FalseAbstain: {row['false_abstain_rate']*100:.1f}%, OOS: {row['oos_abstention_recall']*100:.1f}%, Index: {row['index_kb']} KB")

    print(f"\nSaved full benchmark report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()