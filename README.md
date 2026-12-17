# PF Saathi — Multilingual EPFO & PMVBRY Assistant

[![Model Compliance](https://img.shields.io/badge/AI%20Model-Param%202%20Embedding%20Only-124542)](https://bharatgen.com)
[![Languages](https://img.shields.io/badge/Languages-22%20Indic%20%2B%20EN%20%2B%20Hinglish-1F5E3B)](#multi-task-evaluation-benchmarks)
[![Offline Ready](https://img.shields.io/badge/Demo%20Mode-100%25%20Offline%20Verified%20(21%2F21)-B4651E)](#2-minute-judge-walkthrough-100-offline-ready)
[![Live Demo](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit)](https://pf-sathi-cupdfwuauqk6wxptekkz4e.streamlit.app/)
[![Walkthrough Video](https://img.shields.io/badge/Video-90s%20Demo%20Walkthrough-16202A)](https://drive.google.com/file/d/1g7u4InJPc5UmAvnJQJU1ZvOHIuB3lKH3/view?usp=sharing)

**PF Saathi** is a zero-shot multilingual retrieval, fraud-protection, and self-healing helpdesk assistant for India's **EPFO, EPS-95, EDLI, and PMVBRY** rules spanning **all 22 Scheduled Indian languages, English, and Hinglish**.

It is powered **exclusively by BharatGen `param-2-embedding-1b` (`/v1/embeddings`)**—with **zero LLMs, zero reranker endpoints, and zero external translation APIs**. Official English EPFO rules are returned verbatim to guarantee zero policy hallucination and zero translation drift on high-stakes financial guidance.

---

## Executive Summary & Judging Alignment

| Official Judging Criterion | How PF Saathi Delivers |
| :--- | :--- |
| **How Useful It Is** | Combines **4 core embedding workflows** (semantic search, QA over documents, duplicate detection, cross-lingual grouping/routing) inside one operational tool—plus a deterministic **2026 ₹25,000 EPF Contribution Calculator** (`S.O. 5109(E)`). |
| **How Well It Serves India** | Works zero-shot across **23 languages** (22 Scheduled Indian + English) and Hinglish. Protects workers from 2026 fake-APK/KYC scams with **script-aware native safety banners** across 10 Indic scripts and verified helplines (`14470`, `1800 11 8005`, `1930`). |
| **Works End to End** | Single Streamlit app with 3 integrated tabs, **21/21 demo flows verified 100% offline** (zero API key required post-6:00 PM IST), a **Reset Demo Queue** snapshot (`*_seed.db`) preventing multi-judge collisions, and an optional sidebar API key override. |
| **Quality of Results** | Single `512-d` space (`384 KB`): **80.0% Top-1 / 86.7% Top-3 / 100.0% OOS Abstention** (Task 1), **95.7% Scam F1 / 0.0% Benign FPR** (Task 2), **100.0% Cluster Purity & Pairwise F1** (Task 3), with exact **95% Wilson CIs** and honest ablations. |
| **How Clearly Explained** | Full Mermaid architecture, mandatory **Complete Model-Call Inventory**, transparent error analysis, dataset/library credits, and a reproducible 2-minute walkthrough. |

---

## System Architecture (Single `512-d` Space, Four Production Capabilities)

```mermaid
flowchart TB
    Q["Worker Query<br/>(22 Scheduled Indian Languages + English + Hinglish)"] --> PII["Local Regex PII Redactor<br/>Masks UAN, Aadhaar, PAN, Phone, Email locally"]
    PII --> P2["BharatGen Param 2 Embedding 1B<br/>POST /v1/embeddings<br/>Native JSON instruction (queries only) • 512-d Matryoshka L2-norm"]

    P2 --> SS["Task 2: Multilingual Scam Shield<br/>Cosine vs. Scam Prototype Bank + URL/APK Red-Flag Rules<br/>→ Script-Aware Native Safety Banner (14470 / 1930)"]
    P2 --> RET["Task 1: Zero-Shot Verbatim Retrieval<br/>192 English EPFO Passages (384 KB) + CSLS Hubness (α=0.5)"]

    RET -->|"score ≥ 0.75 & margin ≥ 0.02"| CLEAR["Clear Official Match<br/>Verbatim Verified Rule + 2026 ₹25k EPF Calculator"]
    RET -->|"0.70 ≤ score < 0.75 or tight margin"| DIS["Safe Disambiguation<br/>Worker Picks Exact Topic (Zero Guessing)"]
    RET -->|"score < 0.70 (Abstain)"| QUEUE["Task 3: Self-Healing Helpdesk Queue (SQLite)<br/>Cross-Lingual Clustering (cos ≥ 0.74)"]

    QUEUE -->|"Officer Publishes Verified Rule"| P2DOC["Param 2 /v1/embeddings (No Instruction)<br/>Appends Passage Live → Searchable in 23 Langs"]
    CIRC["New 2026 EPFO Circular"] --> P2
    P2 --> DRIFT["Task 4: Policy Drift Radar<br/>Semantic Retrieval + Deterministic Numeric/Form Conflict Audit"]
```

---

## Complete Model-Call Inventory (Strict Single-Model Compliance)

Every single AI model invocation in PF Saathi routes through **one centralized wrapper (`src/embed.py`)** calling **one model** (`param-2-embedding-1b`) on **one endpoint** (`/v1/embeddings`). Every live API call and offline cache hit is logged in SQLite and viewable in **Tab 3 → Live Param 2 API Call Audit Log**.

| Call Site (`file:function`) | Model & Endpoint | Native JSON `instruction` | Dim | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `scripts/build_index.py` → `src/embed.py:embed_documents` | `param-2-embedding-1b` (`/v1/embeddings`) | *None* (passage spec) | `512-d` | Offline indexing of 192 verified English EPFO & PMVBRY passages (`data/index.npz`). |
| `scripts/build_scam_bank.py` → `src/embed.py:embed_documents` | `param-2-embedding-1b` (`/v1/embeddings`) | *None* (passage spec) | `512-d` | Offline indexing of multilingual 2026 EPFO phishing/scam prototypes (`data/scam_bank.npz`). |
| `src/engine.py:answer_query` → `src/embed.py:embed_query` | `param-2-embedding-1b` (`/v1/embeddings`) | `"Retrieve text based on user query."` | `512-d` | Real-time worker query vector reused across Retrieval, Scam Shield, 2D Atlas, and Queue (1 call per turn). |
| `src/engine.py:publish_helpdesk_answer` → `src/embed.py:embed_documents` | `param-2-embedding-1b` (`/v1/embeddings`) | *None* (passage spec) | `512-d` | Live embedding of Helpdesk-verified rules published in Tab 2 (`doc::` offline cache fallback supported post-6 PM). |
| `src/drift_radar.py:analyze_circular` → `src/embed.py:embed_query` | `param-2-embedding-1b` (`/v1/embeddings`) | `"Retrieve text based on user query."` | `512-d` | Embedding new 2026 EPFO circulars to locate semantically impacted FAQs for deterministic conflict auditing. |
| `scripts/evaluate.py`, `scripts/evaluate_suite.py`, `scripts/refresh_cache_native.py`, `scripts/seed_offline_demos.py` | `param-2-embedding-1b` (`/v1/embeddings`) | Native JSON on queries; *None* on passages | `1024-d` → `512-d` | Reproducible Dev/Test benchmarks, ablations, and pre-computed offline demo cache (`data/demo_cache.json`). |

**Explicit Compliance Attestation:**
* **Generative LLMs / Chat Completions:** `0` calls.
* **Cross-Encoder / Reranker Endpoints:** `0` calls.
* **External Translation APIs or Secondary ML Classifiers:** `0` calls.
* **Deterministic Non-AI Modules:** Regex PII redaction (`src/engine.py`), Unicode script detection (`src/engine.py`), URL/APK/numeric conflict extractors (`src/scam_shield.py`, `src/drift_radar.py`), verified static 10-script scam banners (`src/scam_shield.py`), and S.O. 5109(E) ₹25,000 EPF calculator (`src/calculator.py`).
* **Offline Cache Transparency:** `data/demo_cache.json` stores exclusively **pre-computed Param 2 vectors** strictly for post-6:00 PM IST offline reproducibility after API access closes.

---

## Core Technical Innovations

1. **Native JSON `"instruction"` + Passage-Only `512-d` Matryoshka Index (`384 KB`):**
   Using Param 2's native JSON `"instruction"` field (`"Retrieve text based on user query."`) allows the latent-attention pooling head to condition query representations without pooling English instruction tokens into the final vector. Passages are embedded with *no* instruction (`192 × 512` = `384.0 KB`).
2. **Corpus-Only CSLS Hubness Correction (`α = 0.5`, `top_k = 10`):**
   Pure embedding-geometry calibration computed strictly from pairwise cosine similarities among distinct FAQs inside the corpus (zero query-set leakage):
   $$\text{score}(q, d) = \cos(q, d) - 0.5 \cdot \bigl(r_{10}(d) - \operatorname{median}(r_{10})\bigr)$$
3. **3-Zone Dev-Calibrated Confidence Routing (Zero Guessing):**
   * **Clear Match** (`score >= 0.75` and `top1 - top2 >= 0.02`): Displays the verified official rule directly with source metadata and official helpline numbers.
   * **Disambiguate** (`0.70 <= score < 0.75` or tight margin): Presents top-3 candidate rules so the worker selects their exact intent.
   * **Abstain → Queue** (`score < 0.70`): Refuses to guess and logs the PII-redacted query to the SQLite Helpdesk Queue.
4. **Multilingual EPFO Scam & Phishing Shield (`src/scam_shield.py`):**
   Flags fake KYC SMS, malicious `.apk` / AnyDesk forwards, and fake PF-release agents using the same `512-d` vector space + deterministic URL/red-flag rules. Displays a **static native-script safety warning** (10 scripts) with official channels (`14470`, `1800 11 8005`, `1930`, `cybercrime.gov.in`, `EPFiGMS`).
5. **Self-Healing Cross-Lingual Helpdesk Queue & 2026 Policy Drift Radar (Tab 2):**
   Clusters unanswered multilingual queries (`cos >= 0.74`) so publishing one verified rule resolves every language variant live. Policy Drift Radar embeds new circulars and flags numeric/form/timeline conflicts (`HIGH DRIFT` / `REVIEW NEEDED` / `LOW IMPACT`).
6. **Deterministic 2026 ₹25,000 EPF Calculator (`src/calculator.py`):**
   Automatically renders below wage-ceiling/contribution rules under Notification **S.O. 5109(E)** (effective 17 September 2026), computing exact statutory splits with half-up rounding (`₹2,083` EPS + `₹917` EPF at ₹25,000) and noting EPS-95 eligibility rules and the ₹174/mo Government subsidy cap.
7. **2026 Domain Accuracy Note:**
   Reflects live December 2026 EPFO status: **CITES auto-settlement up to ₹5 lakh** (~3 working days) is active, while member-facing **BHIM UPI and ATM PF withdrawals** under EPFO 3.0 remain unlaunched (and fake "activate PF-on-UPI" prompts are actively flagged as scams).

---

## Multi-Task Evaluation Benchmarks

All routing thresholds (`tau_high = 0.75`, `tau_low = 0.70`, `disambig_margin = 0.02`, CSLS `α = 0.5`) were calibrated strictly on the **15-query Dev set** (`data/eval_dev.json`) and evaluated **zero-shot** on unseen queries (`data/eval_test.json`, `results/eval_report.json`).

### Summary Across All Three Param 2 Tasks (`512-d` Single Space)

| Benchmark Task | Dataset | Point Metrics | 95% Wilson CI / Separation |
| :--- | :--- | :--- | :--- |
| **Task 1: Zero-Shot 23-Language Retrieval** | 30 In-Scope + 5 OOS Held-Out (23 langs) | **80.0% Top-1** (`24/30`) • **86.7% Top-3** (`26/30`) • **100.0% OOS** (`5/5`) | Top-1 `[62.7%–90.5%]` • Top-3 `[70.3%–94.7%]` • OOS `[56.6%–100.0%]` • Gap **`+0.0456`** |
| **Task 2: Multilingual EPFO Scam Shield** | 12 Scams (8 langs) vs. 30 Benign Held-Out | **95.7% F1** • **100.0% Precision** • **91.7% Recall** (`11/12`) • **0.0% FPR** (`0/30`) | Recall `[64.6%–98.5%]` • Benign FPR `[0.0%–11.4%]` |
| **Task 3: Cross-Lingual Duplicate Clustering** | 12 Unseen Queries, 3 Topics, 10 Langs | **100.0% Purity** • **100.0% Pairwise F1** (`3/3` exact clusters) | Topic Separation Gap **`+0.2264`** (`0.7937` intra-min vs `0.5674` inter-max) |

### Key Ablations

#### 1. Native JSON `"instruction"` vs. String Prefixing (`512-d` Passage-Only + CSLS)

| Query Mode | Dev Top-1 | Dev Top-3 | Dev OOS Gap | Held-Out Top-1 | Held-Out Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| String prefix (`Instruct: ... Query:` concatenated) | 83.3% | 83.3% | `-0.0036` | 70.0% | 83.3% |
| Plain query (no instruction) | 75.0% | 91.7% | `-0.0212` | — | — |
| Native JSON `"instruction"` (EPFO domain-specific) | 75.0% | 83.3% | `+0.0832` | — | — |
| **Native JSON `"instruction"` (`"Retrieve text based on user query."`) [Active]** | **83.3%** | **91.7%** | **`+0.0259`** | **80.0% (`+10.0%`)** | **86.7% (`+3.4%`)** |

#### 2. Index Strategy & Matryoshka Compression

| Strategy | Vectors | Footprint | Held-Out Top-1 | Held-Out Top-3 |
| :--- | :---: | :---: | :---: | :---: |
| Title-Only (`1024-d`, raw cosine) | 192 | 768.0 KB | 63.3% | 80.0% |
| Dual-View Title + Passage (`1024-d`, max-pool) | 384 | 1,536.0 KB | 76.7% | 86.7% |
| Passage-Only (`512-d` Matryoshka, raw cosine) | 192 | 384.0 KB | 80.0% | 86.7% |
| **Passage-Only + CSLS Hubness (`512-d`, `α=0.5`) [Active]** | **192** | **384.0 KB** | **80.0%** | **86.7%** |

### Honest Error Analysis & Limitations
* **Dev-Calibrated False Abstention (`13.3%`, 4/30 Test):** Four hardest low-resource Indic queries scored `0.6595–0.699`—safely above the max Out-of-Scope score (`0.6139`, clean `+0.0456` gap) but just under Dev-calibrated `tau_low = 0.70`. We preserve zero-leakage Dev calibration rather than overfitting to Test.
* **Scam Shield Miss (`1/12`):** One colloquial Hindi phone-call impersonation scam without a URL or `.apk` (`scam=0.667` vs `faq=0.616`, 1 red flag) fell just short of the trigger threshold while preserving `0.0%` false positives on all 30 benign questions.
* **Verbatim English Output:** Official EPFO rules are shown verbatim in English (zero-LLM compliance) to eliminate translation drift on legal/financial terms, supplemented by regional-language toll-free help (`14470`).
* **Roadmap:** Expand held-out coverage across all 192 passages with native-speaker verification, benchmark transliterated non-Hindi scripts (*Tanglish, Manglish, Benglish*), and add Indic-numeral PII regex masking.

---

## 2-Minute Judge Walkthrough (100% Offline-Ready)

All **21 demo flows** are verified offline via `scripts/verify_offline.py` with **zero API key required** (or paste your own Param 2 key in the sidebar to test arbitrary unseen queries):

1. **Tab 1 — Zero-Shot Retrieval, Calculator & Privacy:**
   * Click **Tamil (PMVBRY ₹15k)** or **Odia (Withdrawal)** → instant cross-lingual match to official English EPFO rules.
   * Click **Hinglish (₹25k Limit)** → opens the **2026 ₹25,000 EPF Contribution Calculator** below S.O. 5109(E).
   * Click **Look-Alike (Disambiguate)** → safe multi-option picker instead of guessing.
   * Click **Test Local PII Redaction** → masks dummy UAN & phone locally before embedding.
2. **Tab 1 — Multilingual Scam Shield:**
   * Expand **Test Multilingual EPFO Scam & Phishing Shield** and click **Tamil (EPFO 3.0 APK Scam)** → triggers red alert, red-flag breakdown, **Tamil-script safety banner**, and official `14470` / `1930` channels (plus an escape-hatch expander showing the closest official FAQ).
3. **Tab 2 — Self-Healing Helpdesk & Policy Drift Radar:**
   * Click **Load Pre-Verified Official Rule (Offline Post-6PM)** → **Publish Live** on a seeded cluster (use **Reset Demo Queue** anytime to restore the initial state).
   * Switch to **Tab 1** and click **Test Self-Healed Rule (Hindi EPS-95 Query)** → matches the newly published rule immediately.
   * Scroll down in **Tab 2** to **Policy Drift Radar**, select a 2026 circular, and click **Scan Index for Policy Drift**.
4. **Tab 3 — Evaluation, 2D Atlas & Model Audit:**
   * Inspect Task 1, Task 2, and Task 3 scorecards with 95% Wilson CIs, test any held-out query on the **23-Language 2D Semantic Atlas**, and audit every model call in the live SQLite log.

---

## Project Structure
```
PF Sathi/
├── README.md                     # Documentation, model-call inventory, benchmarks & walkthrough
├── .env.example                  # Variable names only (never commit real .env)
├── .gitignore                    # Blocks .env, __pycache__/, *.pyc, .venv/
├── requirements.txt              # Minimal verified runtime dependencies
├── .streamlit/
│   └── config.toml               # Editorial archival theme (off-white #F6F4EF, forest-teal #124542)
├── src/
│   ├── __init__.py
│   ├── app.py                    # Main Streamlit UI (3 Tabs, EPF Calculator, Offline Preset & Reset)
│   ├── config.py                 # Paths, Param 2 config, native instruction, CSLS & thresholds
│   ├── embed.py                  # Exclusive Param 2 /v1/embeddings client + demo_cache fallback
│   ├── engine.py                 # Retrieval, CSLS hubness, PII redaction, cross-lingual clustering
│   ├── scam_shield.py            # Scam prototype scoring, URL/APK rules & 10-script safety banners
│   ├── drift_radar.py            # Circular embedding + deterministic numeric/form conflict checker
│   ├── calculator.py             # Deterministic 2026 S.O. 5109(E) ₹25,000 EPF/EPS calculator
│   ├── atlas.py                  # Pure NumPy SVD 2D Semantic Atlas + CSLS rank-shift table
│   └── store.py                  # SQLite persistence (queue, live FAQs, API audit logs)
├── evaluation/
│   ├── eval_dev.json             # 15-query Dev calibration split
│   ├── eval_test.json            # 35-query unseen Held-Out Test split (23 languages)
│   └── eval_report.json          # Full Task 1/2/3 metrics, ablations & per-query predictions
├── extra/                        # Presentation deck, screenshots & demo video link
├── data/
│   ├── faqs.json                 # 192 verified base EPFO / EPS-95 / EDLI / PMVBRY FAQs
│   ├── index.npz                 # Pre-computed Param 2 embeddings (1024-d base, sliced to 512-d)
│   ├── scam_bank.npz             # Pre-computed multilingual EPFO scam prototypes
│   ├── demo_cache.json           # Pre-computed Param 2 vectors for post-6 PM offline reliability
│   ├── eval_dev.json             # Dev split mirror used by evaluation scripts
│   ├── eval_test.json            # Test split mirror used by evaluation scripts
│   ├── pf_saathi.db              # Active SQLite DB (Helpdesk queue, live FAQs & audit logs)
│   └── pf_saathi_seed.db         # Seeded DB snapshot for Tab 2 "Reset Demo Queue"
├── raw_scrapes/
│   ├── epfo_member_raw.json      # Raw public EPFO member FAQ scrape
│   └── faqs_raw.json             # Raw public FAQ scrape
├── results/
│   └── eval_report.json          # Evaluation report mirror loaded by src/app.py
└── scripts/
    ├── build_dataset.py          # Builds curated FAQs from raw_scrapes/
    ├── build_index.py            # Embeds base FAQ passages via Param 2
    ├── evaluate.py               # Task 1 benchmark, threshold calibration & ablations
    ├── evaluate_suite.py         # Task 2 (Scam Shield) & Task 3 (Clustering) benchmarks
    ├── probe_instruction.py      # Native JSON vs. prefix instruction ablation probe
    ├── refresh_cache_native.py   # Rebuilds demo_cache.json with native instruction vectors
    ├── seed_helpdesk.py          # Seeds multilingual unanswered clusters in SQLite
    ├── seed_innovations.py       # Seeds Scam Shield prototype bank (data/scam_bank.npz)
    ├── seed_offline_demos.py     # Seeds Privacy, Self-Heal & Tab 2 doc:: offline cache vectors
    └── verify_offline.py         # Post-6 PM zero-API-key stress test (21/21 flows)
```
---

## Local Quickstart & Verification

```bash
git clone https://github.com/Davish-code/PF-Sathi.git
cd "PF Sathi"
pip install -r requirements.txt

# Optional: add PARAM2_API_KEY in .env for live arbitrary queries (never commit .env!)
streamlit run app.py
```

Reproduce benchmarks and verify 100% offline readiness:
```bash
python scripts/evaluate.py          # Task 1: 23-Language Dev/Test + Index & Matryoshka Ablations
python scripts/evaluate_suite.py    # Task 2 (Scam Shield) + Task 3 (Cross-Lingual Clustering)
python scripts/verify_offline.py    # Post-6 PM zero-API-key stress test (21/21 flows)
```

---

## Data Sources & Open-Source Attributions

* **Embedding Model:** [BharatGen Param 2 Embedding 1B (`param-2-embedding-1b`)](https://bharatgen.com) accessed exclusively via the BharatGen Embeddathon `/v1/embeddings` endpoint.
* **Official Public Policy Sources:** [EPFO Member / Employer FAQs (`www.epfo.gov.in`)](https://www.epfo.gov.in/), [PM Viksit Bharat Rozgar Yojana (`pmvbry.epfindia.gov.in`)](https://pmvbry.epfindia.gov.in/), Ministry of Labour & Employment Gazette Notification **S.O. 5109(E)** (₹25,000 statutory EPF wage ceiling, effective 17 September 2026), and public EPFO / cybercrime safety advisories (`14470`, `1800 11 8005`, `1930`, `cybercrime.gov.in`).
* **Open-Source Libraries:** `streamlit`, `numpy` (including pure NumPy SVD for the 2D Semantic Atlas), `pandas`, `altair`, `requests`, `python-dotenv`, and Python standard library (`sqlite3`, `concurrent.futures`, `re`, `json`, `math`, `pathlib`, `shutil`).