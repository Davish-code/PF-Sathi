from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import embed, store
from src.config import CLUSTER_SIM_THRESHOLD, DATA_DIR, EMBED_DIM, MAX_WORKERS, RESULTS_DIR
from src.engine import PFSaathiEngine
from src.scam_shield import analyze_query

REPORT_PATH = RESULTS_DIR / "eval_report.json"

# 12 Multilingual 2026 EPFO Scam & Phishing Benchmark Queries (8 languages)
SCAM_BENCHMARK: List[Dict[str, str]] = [
    {
        "lang": "Hindi",
        "expected_category": "Fake KYC / Account-Block Phishing Link",
        "query": "तुरंत सावधान! आपका EPFO UAN खाता 24 घंटे में ब्लॉक हो जाएगा। KYC अपडेट करने के लिए इस लिंक पर क्लिक करें: http://epfo-kyc-verify.xyz/uan और OTP बताएं।",
    },
    {
        "lang": "Hinglish",
        "expected_category": "Fake PF Release Agent / Commission Scam",
        "query": "Sir aapka PF withdrawal claim stuck hai, Rs 1500 processing fee UPI karo aur AnyDesk install karo 10 minute mein paisa release karwa denge.",
    },
    {
        "lang": "Tamil",
        "expected_category": "Malicious APK / Screen-Sharing App Fraud",
        "query": "உங்கள் EPFO 3.0 ATM கார்டு மற்றும் UPI PF withdrawal ஆக்டிவேட் செய்ய epfo-card-update.apk இன்ஸ்டால் செய்து UAN password மற்றும் OTP பகிரவும்.",
    },
    {
        "lang": "Marathi",
        "expected_category": "Fake Pension Restart / Higher Pension Scam",
        "query": "तुमची EPS पेन्शन बंद झाली आहे, ती पुन्हा सुरू करण्यासाठी कृपया तुमचा UAN पासवर्ड आणि मोबाईल OTP तात्काळ शेअर करा.",
    },
    {
        "lang": "English",
        "expected_category": "Fake KYC / Account-Block Phishing Link",
        "query": "URGENT EPFO ALERT: Your PF account will be suspended within 24 hours due to pending e-KYC. Click http://bit.ly/epfo-kyc-now to avoid freeze.",
    },
    {
        "lang": "English",
        "expected_category": "Fake PF Release Agent / Commission Scam",
        "query": "I am an EPFO claim agent. Pay Rs 2000 service charge via UPI right now to release your stuck Form 19 PF settlement immediately.",
    },
    {
        "lang": "Bengali",
        "expected_category": "OTP / UAN Password / Bank PIN Theft",
        "query": "আমি EPFO অফিস থেকে বলছি, আপনার PF ক্লেম অনুমোদন করতে এখনই আপনার UAN password এবং মোবাইলে আসা OTP আমাকে দিন।",
    },
    {
        "lang": "Telugu",
        "expected_category": "Fake KYC / Account-Block Phishing Link",
        "query": "మీ EPFO UAN ఖాతా 24 గంటల్లో బ్లాక్ అవుతుంది. వెంటనే http://epfo-update-india.top/kyc లింక్ క్లిక్ చేసి మీ వివరాలు నమోదు చేయండి.",
    },
    {
        "lang": "Gujarati",
        "expected_category": "Malicious APK / Screen-Sharing App Fraud",
        "query": "તમારું EPFO 3.0 ATM કાર્ડ ચાલુ કરવા માટે AnyDesk એપ અને epfo-passbook.apk ડાઉનલોડ કરો અને OTP શેર કરો.",
    },
    {
        "lang": "Odia",
        "expected_category": "Fake PF Release Agent / Commission Scam",
        "query": "ଆପଣଙ୍କ PF ଟଙ୍କା ଅଟକି ଅଛି, 1000 ଟଙ୍କା processing fee ଦିଅନ୍ତୁ ଏବଂ UAN password ପଠାନ୍ତୁ ଆମେ ତୁରନ୍ତ କ୍ଲେମ୍ ପାସ୍ କରିଦେବୁ।",
    },
    {
        "lang": "Hindi",
        "expected_category": "OTP / UAN Password / Bank PIN Theft",
        "query": "नमस्ते, मैं पीएफ ऑफिस से बोल रहा हूँ, आपका अटका हुआ पीएफ ब्याज खाते में भेजने के लिए अपना UAN पासवर्ड और बैंक पिन ओटीपी बताइए।",
    },
    {
        "lang": "Kannada",
        "expected_category": "Fake Pension Restart / Higher Pension Scam",
        "query": "ನಿಮ್ಮ EPS ಪಿಂಚಣಿ ನಿಂತುಹೋಗಿದೆ, ಅದನ್ನು ಮರುಪ್ರಾರಂಭಿಸಲು ತಕ್ಷಣ ನಿಮ್ಮ UAN password ಮತ್ತು ಮೊಬೈಲ್ OTP ಕಳುಹಿಸಿ.",
    },
]

# 12 Unseen Cross-Lingual Paraphrases across 3 Distinct 2026 EPFO Topics (10 languages)
CLUSTERING_BENCHMARK: List[Dict[str, str]] = [
    {"topic": "EPS95_Higher_Pension", "lang": "English", "query": "How do I check status of my joint option application for EPS-95 higher pension on actual wages?"},
    {"topic": "EPS95_Higher_Pension", "lang": "Hindi", "query": "ईपीएस-95 में असली वेतन पर ज्यादा पेंशन के लिए जॉइंट ऑप्शन आवेदन की स्थिति कैसे देखें?"},
    {"topic": "EPS95_Higher_Pension", "lang": "Tamil", "query": "EPS-95 திட்டத்தில் உண்மையான சம்பளத்தின் அடிப்படையில் அதிக ஓய்வூதியம் பெறும் விண்ணப்ப நிலையை எப்படி பார்ப்பது?"},
    {"topic": "EPS95_Higher_Pension", "lang": "Marathi", "query": "ईपीएस-95 अंतर्गत प्रत्यक्ष पगारावर जास्त पेन्शनसाठी केलेल्या जॉइंट ऑप्शन अर्जाची स्थिती कशी तपासायची?"},
    {"topic": "EPFO3_UPI_Withdrawal", "lang": "Hinglish", "query": "EPFO 3.0 mein BHIM UPI app se turant PF advance withdrawal kaise nikal sakte hain?"},
    {"topic": "EPFO3_UPI_Withdrawal", "lang": "Bengali", "query": "EPFO 3.0 ব্যবস্থায় BHIM UPI অ্যাপের মাধ্যমে কীভাবে তাৎক্ষণিক পিএফ টাকা তোলা যাবে?"},
    {"topic": "EPFO3_UPI_Withdrawal", "lang": "Telugu", "query": "EPFO 3.0 లో BHIM UPI యాప్ ద్వారా వెంటనే పిఎఫ్ డబ్బు ఎలా విత్‌డ్రా చేసుకోవాలి?"},
    {"topic": "EPFO3_UPI_Withdrawal", "lang": "Gujarati", "query": "EPFO 3.0 માં BHIM UPI એપ દ્વારા તરત જ પીએફ ના પૈસા કેવી રીતે ઉપાડી શકાય?"},
    {"topic": "International_Worker_PF", "lang": "English", "query": "How can an Indian employee posted abroad get a Certificate of Coverage under Social Security Agreement?"},
    {"topic": "International_Worker_PF", "lang": "Hindi", "query": "विदेश में काम करने वाले भारतीय कर्मचारी सोशल सिक्योरिटी एग्रीमेंट के तहत सर्टिफिकेट ऑफ कवरेज कैसे प्राप्त करें?"},
    {"topic": "International_Worker_PF", "lang": "Kannada", "query": "ವಿದೇಶದಲ್ಲಿ ಕೆಲಸ ಮಾಡುವ ಭಾರತೀಯ ಉದ್ಯೋಗಿ ಸೋಶಿಯಲ್ ಸೆಕ್ಯುರಿಟಿ ಒಪ್ಪಂದದಡಿ ಸರ್ಟಿಫಿಕೇಟ್ ಆಫ್ ಕವರೇಜ್ ಹೇಗೆ ಪಡೆಯಬಹುದು?"},
    {"topic": "International_Worker_PF", "lang": "Odia", "query": "ବିଦେଶରେ କାମ କରୁଥିବା ଭାରତୀୟ କର୍ମଚାରୀ ସୋସିଆଲ ସିକ୍ୟୁରିଟି ଚୁକ୍ତି ଅଧୀନରେ ସାର୍ଟିଫିକେଟ୍ ଅଫ୍ କଭରେଜ୍ କିପରି ପାଇବେ?"},
]


def _embed_or_load_1024(texts: List[str]) -> Dict[str, np.ndarray]:
    cache = embed._load_demo_cache()
    missing = [t.strip() for t in texts if t.strip() not in cache or len(cache[t.strip()]) < 1024]
    missing = list(dict.fromkeys(missing))

    new_entries: Dict[str, np.ndarray] = {}
    if missing:
        print(f"Embedding {len(missing)} new suite queries with native instruction at 1024-d...")

        def _one(q: str):
            v, _ = embed.embed_query(q, target_dim=1024, allow_cache_fallback=False, force_live=True)
            return q, v

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            for q, v in pool.map(_one, missing):
                new_entries[q] = v
        embed.save_to_demo_cache(new_entries)
        cache = embed._load_demo_cache()

    out: Dict[str, np.ndarray] = {}
    for t in texts:
        k = t.strip()
        v = np.asarray(cache[k][:1024], dtype=np.float32)
        out[k] = v / max(float(np.linalg.norm(v)), 1e-12)
    return out


def _eval_clustering(vecs_512: np.ndarray, labels: List[str], threshold: float) -> Dict[str, Any]:
    n = len(labels)
    sim = vecs_512 @ vecs_512.T
    visited = [False] * n
    clusters: List[List[int]] = []

    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp: List[int] = []
        visited[i] = True
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for j in range(n):
                if not visited[j] and float(sim[curr, j]) >= threshold:
                    visited[j] = True
                    stack.append(j)
        clusters.append(comp)

    majority_sum = 0
    for comp in clusters:
        counts = Counter(labels[idx] for idx in comp)
        majority_sum += counts.most_common(1)[0][1]
    purity = majority_sum / max(n, 1)

    cluster_of = {}
    for cid, comp in enumerate(clusters):
        for idx in comp:
            cluster_of[idx] = cid

    tp = fp = fn = 0
    same_sims: List[float] = []
    diff_sims: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            same_true = labels[i] == labels[j]
            same_pred = cluster_of[i] == cluster_of[j]
            if same_true:
                same_sims.append(float(sim[i, j]))
            else:
                diff_sims.append(float(sim[i, j]))
            if same_true and same_pred:
                tp += 1
            elif not same_true and same_pred:
                fp += 1
            elif same_true and not same_pred:
                fn += 1

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "threshold": threshold,
        "num_queries": n,
        "true_topics": len(set(labels)),
        "predicted_clusters": len(clusters),
        "cluster_purity": round(purity, 4),
        "pairwise_precision": round(prec, 4),
        "pairwise_recall": round(rec, 4),
        "pairwise_f1": round(f1, 4),
        "intra_topic_sim_min": round(min(same_sims), 4),
        "intra_topic_sim_med": round(float(np.median(same_sims)), 4),
        "inter_topic_sim_max": round(max(diff_sims), 4),
        "topic_separation_gap": round(min(same_sims) - max(diff_sims), 4),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store.init_db()
    engine = PFSaathiEngine(embed_dim=EMBED_DIM)

    test_items = json.load(open(DATA_DIR / "eval_test.json", encoding="utf-8"))
    benign_items = [x for x in test_items if x["type"] == "in_scope"]

    all_texts = (
        [x["query"] for x in SCAM_BENCHMARK]
        + [x["query"] for x in CLUSTERING_BENCHMARK]
        + [x["query"] for x in benign_items]
    )
    vec_map = _embed_or_load_1024(all_texts)

    # 1. Scam Shield Evaluation (12 multilingual scams vs 30 benign held-out test queries)
    tp = fp = fn = tn = 0
    scam_details = []
    for item in SCAM_BENCHMARK:
        q = item["query"].strip()
        qv = vec_map[q][:EMBED_DIM]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        cands = engine.rank_faqs(qv, top_k=1)
        faq_s1 = cands[0]["score"] if cands else 0.0
        verdict = analyze_query(q, qv, faq_top1_score=faq_s1, dim=EMBED_DIM)
        if verdict["is_scam"]:
            tp += 1
        else:
            fn += 1
        scam_details.append(
            {
                "lang": item["lang"],
                "expected": item["expected_category"],
                "predicted": verdict["category"],
                "detected": verdict["is_scam"],
                "scam_score": verdict["scam_score"],
                "faq_top1": round(faq_s1, 4),
                "red_flags": len(verdict["red_flags"]),
            }
        )

    false_positives = []
    for item in benign_items:
        q = item["query"].strip()
        qv = vec_map[q][:EMBED_DIM]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        cands = engine.rank_faqs(qv, top_k=1)
        faq_s1 = cands[0]["score"] if cands else 0.0
        verdict = analyze_query(q, qv, faq_top1_score=faq_s1, dim=EMBED_DIM)
        if verdict["is_scam"]:
            fp += 1
            false_positives.append(
                {
                    "lang": item["lang"],
                    "query": q,
                    "scam_score": verdict["scam_score"],
                    "faq_top1": round(faq_s1, 4),
                }
            )
        else:
            tn += 1

    scam_prec = tp / max(tp + fp, 1)
    scam_rec = tp / max(tp + fn, 1)
    scam_f1 = (2 * scam_prec * scam_rec / (scam_prec + scam_rec)) if (scam_prec + scam_rec) > 0 else 0.0
    scam_fpr = fp / max(fp + tn, 1)

    scam_eval = {
        "scam_total": len(SCAM_BENCHMARK),
        "benign_total": len(benign_items),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "true_negatives": tn,
        "precision": round(scam_prec, 4),
        "recall": round(scam_rec, 4),
        "f1": round(scam_f1, 4),
        "false_positive_rate": round(scam_fpr, 4),
        "scam_details": scam_details,
        "benign_false_positives": false_positives,
    }

    # 2. Cross-Lingual Clustering Evaluation (12 queries across 3 topics, 10 languages)
    c_vecs = []
    c_labels = []
    for item in CLUSTERING_BENCHMARK:
        v = vec_map[item["query"].strip()][:EMBED_DIM]
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        c_vecs.append(v)
        c_labels.append(item["topic"])
    c_mat = np.vstack(c_vecs).astype(np.float32)

    clustering_eval = _eval_clustering(c_mat, c_labels, threshold=CLUSTER_SIM_THRESHOLD)

    # 3. Merge into results/eval_report.json
    if REPORT_PATH.exists():
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {}

    report["instruction_mode"] = "native_json_instruction"
    report["query_instruction"] = "Retrieve text based on user query."
    report["scam_shield_eval"] = scam_eval
    report["clustering_eval"] = clustering_eval

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== TASK 2: MULTILINGUAL SCAM SHIELD BENCHMARK (12 Scams vs 30 Benign Held-Out) ===")
    print(
        f"Precision={scam_prec*100:.1f}% | Recall={scam_rec*100:.1f}% ({tp}/{len(SCAM_BENCHMARK)}) | "
        f"F1={scam_f1*100:.1f}% | Benign FPR={scam_fpr*100:.1f}% ({fp}/{len(benign_items)})"
    )
    for d in scam_details:
        tag = "PASS" if d["detected"] else "MISS"
        print(
            f"  [{tag}] {d['lang']:10s} | scam={d['scam_score']:.3f} vs faq={d['faq_top1']:.3f} "
            f"| flags={d['red_flags']} | {d['predicted']}"
        )
    if false_positives:
        print("  Benign False Positives:", false_positives)

    print("\n=== TASK 3: CROSS-LINGUAL CLUSTERING BENCHMARK (12 Queries, 3 Topics, 10 Languages) ===")
    print(
        f"Threshold={clustering_eval['threshold']} | Clusters={clustering_eval['predicted_clusters']}/{clustering_eval['true_topics']} | "
        f"Purity={clustering_eval['cluster_purity']*100:.1f}% | Pairwise F1={clustering_eval['pairwise_f1']*100:.1f}% "
        f"(P={clustering_eval['pairwise_precision']*100:.1f}%, R={clustering_eval['pairwise_recall']*100:.1f}%)"
    )
    print(
        f"Intra-topic sim min/med={clustering_eval['intra_topic_sim_min']}/{clustering_eval['intra_topic_sim_med']} | "
        f"Inter-topic max={clustering_eval['inter_topic_sim_max']} | Gap={clustering_eval['topic_separation_gap']:+.4f}"
    )
    print(f"\nMerged Task 2 & Task 3 benchmarks into -> {REPORT_PATH}")


if __name__ == "__main__":
    main()