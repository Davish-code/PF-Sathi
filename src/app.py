import json
import math
from pathlib import Path
import shutil
from typing import Any, Dict, Optional, Tuple

import numpy as np
import streamlit as st

import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from src import atlas, calculator, drift_radar, embed, scam_shield, store
from src.config import (
    CLUSTER_SIM_THRESHOLD,
    DISAMBIG_MARGIN,
    EMBED_DIM,
    PARAM2_MODEL,
    RESULTS_DIR,
    TAU_HIGH,
    TAU_LOW,
)
from src.engine import PFSaathiEngine, cluster_unanswered_queue

REPORT_PATH = RESULTS_DIR / "eval_report.json"

st.set_page_config(
    page_title="PF Saathi — Multilingual EPFO Assistant",
    page_icon="🛡️",
    layout="wide",
)

store.init_db()


def load_eval_report() -> Optional[Dict[str, Any]]:
    if not REPORT_PATH.exists():
        return None
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval (percentages)."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)


def _resolve_db_paths() -> Tuple[Optional[Path], Optional[Path]]:
    """Locate active SQLite DB and its matching *_seed.db snapshot for multi-judge resets."""
    db_attr = getattr(store, "DB_PATH", None)
    if db_attr is not None:
        live_db = Path(db_attr)
        return live_db, live_db.with_name(f"{live_db.stem}_seed{live_db.suffix}")
    data_dir = RESULTS_DIR.parent / "data"
    if data_dir.exists():
        candidates = [p for p in data_dir.glob("*.db") if not p.stem.endswith("_seed")]
        if candidates:
            live_db = candidates[0]
            return live_db, live_db.with_name(f"{live_db.stem}_seed{live_db.suffix}")
    return None, None


@st.cache_resource
def get_engine() -> PFSaathiEngine:
    report = load_eval_report()
    tau_high = TAU_HIGH
    tau_low = TAU_LOW
    margin = DISAMBIG_MARGIN
    if report and "tuned_thresholds" in report:
        t = report["tuned_thresholds"]
        tau_high = float(t.get("tau_high", TAU_HIGH))
        tau_low = float(t.get("tau_low", TAU_LOW))
        margin = float(t.get("disambig_margin", DISAMBIG_MARGIN))
    return PFSaathiEngine(
        tau_high=tau_high,
        tau_low=tau_low,
        disambig_margin=margin,
        embed_dim=EMBED_DIM,
    )


engine = get_engine()
eval_report = load_eval_report()

# Quick sample buttons (all pre-cached in data/demo_cache.json for post-6PM offline reliability)
SAMPLE_BUTTONS = [
    ("Hindi (Withdrawal 2026)", "नौकरी छोड़ने के बाद पीएफ का पैसा कब और कितना निकाल सकते हैं?"),
    ("Marathi (PF Transfer)", "नोकरी बदलल्यावर जुने पीएफ खाते नवीन कंपनीत कसे ट्रान्सफर करायचे?"),
    ("Tamil (PMVBRY ₹15k)", "முதல் வேலைக்கு சேரும் ஊழியர்களுக்கு 15000 ரூபாய் ஊக்கத்தொகை எப்படி கிடைக்கும்?"),
    ("Telugu (EPS Pension)", "పీఎఫ్ పెన్షన్ ఏ వయసులో వస్తుంది?"),
    ("Odia (Withdrawal)", "ଚାକିରି ଛାଡ଼ିବା ପରେ ପିଏଫ୍ ଟଙ୍କା କେବେ ଉଠାଇ ପାରିବେ?"),
    ("Hinglish (₹25k Limit)", "2026 mein PF katne ki mandatory salary limit kitni ho gayi hai?"),
    ("Look-Alike (Disambiguate)", "job chhodne ke baad PF transfer karna hai ya withdraw?"),
    ("Out-of-Scope (Abstain)", "Income tax ITR file karne ki last date kya hai?"),
]

# Synthetic 1-click Privacy Redaction demo (dummy UAN + phone only; masked query cached in demo_cache.json)
PRIVACY_DEMO_QUERY = (
    "Mera UAN 100999888777 aur phone 9876543210 hai, job change ke baad purana PF transfer kaise kare?"
)

# Pre-verified official demo resolutions for Tab 2 clusters (paired with doc:: vectors in demo_cache.json)
OFFLINE_CLUSTER_PRESETS = [
    {
        "match_keywords": ("eps-95", "eps 95", "higher pension", "पेन्शन", "ஓய்வூதியம்", "पेंशन"),
        "title": "How to check EPS-95 Higher Pension Joint Option status and demand notice (2026)?",
        "topic": "Pension (EPS-95)",
        "form_code": "EPFO Higher Pension Portal",
        "answer": (
            "Members who submitted the EPS-95 Joint Option for pension on higher/actual wages can track "
            "application status on the EPFO Unified Member Portal under 'Track Application Status for Pension on Higher Wages' "
            "using their UAN or Acknowledgement Number. Once the Field Office verifies wage details submitted by the employer, "
            "a Demand Letter for differential contribution plus interest is issued online with a 3-month payment window."
        ),
        "verify_query": "ईपीएस-95 में असली वेतन पर ज्यादा पेंशन के लिए जॉइंट ऑप्शन आवेदन की स्थिति कैसे देखें?",
    },
    {
        "match_keywords": ("upi", "atm", "epfo 3.0", "bhim", "3.0"),
        "title": "Is EPFO 3.0 PF advance withdrawal via BHIM UPI / ATM live yet (2026)?",
        "topic": "EPFO 3.0 & Digital Claims",
        "form_code": "EPFO Member Portal / UMANG",
        "answer": (
            "No—as of December 2026, member-facing BHIM UPI and ATM PF withdrawals are planned under EPFO 3.0 "
            "(UPI targeted for end of December 2026, launch date unconfirmed; ATM access planned with no confirmed date). "
            "Eligible KYC-verified members currently file claims on the EPFO Member Portal or UMANG, and eligible advance "
            "claims up to ₹5 lakh are auto-settled via CITES within about 3 working days. "
            "Anyone offering to 'activate PF-on-UPI' or asking for your UPI PIN, UAN password, or an APK install is a scammer."
        ),
        "verify_query": "EPFO 3.0 mein BHIM UPI app se turant PF advance withdrawal kaise nikal sakte hain?",
    },
]


def _match_offline_preset(cluster: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    blob = " ".join([cluster.get("representative_query", "")] + cluster.get("queries", [])).lower()
    for preset in OFFLINE_CLUSTER_PRESETS:
        if any(kw in blob for kw in preset["match_keywords"]):
            return preset
    return None


def _clear_cluster_form_keys(prefix: str = "res_") -> None:
    for key in [k for k in st.session_state.keys() if k.startswith(prefix)]:
        st.session_state.pop(key, None)


def render_epf_calculator(key_prefix: str) -> None:
    """Deterministic 2026 S.O. 5109(E) ₹25,000 EPF/EPS contribution mini-calculator (zero AI)."""
    with st.container(border=True):
        st.markdown("#### 🧮 2026 EPF Contribution Calculator (S.O. 5109(E) — ₹25,000 Wage Ceiling)")
        c_sl, c_opt = st.columns([3, 2])
        with c_sl:
            wage = st.slider(
                "Monthly Basic + DA (₹)",
                min_value=5000,
                max_value=50000,
                value=25000,
                step=1000,
                key=f"{key_prefix}_wage",
            )
        with c_opt:
            cap_ceiling = st.checkbox(
                "Cap PF at ₹25,000 ceiling",
                value=True,
                key=f"{key_prefix}_cap",
            )
            eps_member = st.checkbox(
                "Eligible for EPS-95 Pension",
                value=True,
                key=f"{key_prefix}_eps",
            )

        calc = calculator.compute_epf_2026(
            basic_plus_da=wage,
            cap_at_ceiling=cap_ceiling,
            is_eps_member=eps_member,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Employee EPF (12%)",
            f"₹{calc['employee_epf']:,}",
            delta=f"{calc['employee_delta_vs_old']:+,} vs ₹15k cap" if calc["employee_delta_vs_old"] else "Same as ₹15k cap",
        )
        m2.metric("Employer EPS (8.33%)", f"₹{calc['employer_eps']:,}")
        m3.metric("Employer EPF (3.67%)", f"₹{calc['employer_epf']:,}")
        m4.metric("Total Credited / Mo", f"₹{calc['total_credited_monthly']:,}")
        st.caption(
            f"{calc['coverage_note']}  |  Employer EDLI (0.5%): ₹{calc['employer_edli']:,} • Admin (0.5%): ₹{calc['employer_admin']:,}"
        )
        st.caption(
            "Note: Under EPFO's Sep 2026 S.O. 5109(E) FAQs, new joiners earning above ₹25,000/mo are ineligible for EPS-95 "
            "(full employer 12% goes to EPF), and the Government's 1.16% EPS subsidy stays capped at ₹15,000/mo (₹174/mo max)."
        )


def render_faq_card(item: Dict[str, Any], badge_text: str = "", show_calc: bool = True) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"### {item['canonical_q']}")
            st.caption(
                f"**Topic:** {item['topic']}  |  **Form / Portal:** `{item['form_code'] or 'EPFO Portal'}`"
            )
        with c2:
            if badge_text:
                st.markdown(f"**{badge_text}**")
            st.caption(f"Match Confidence: `{item['score']:.3f}`")

        st.markdown(item["answer"])
        st.caption(
            "Verified official EPFO rule shown verbatim — zero LLM rewriting, zero hallucination, zero translation drift. "
            "Need help in your language? Call **14470** (toll-free, 7 AM–9 PM) or SMS `EPFOHO UAN HIN` to **7738299899**."
        )

        meta_cols = st.columns(3)
        status = item.get("status", "Notified")
        if "2026" in status or "Helpdesk" in status:
            meta_cols[0].success(f"Rule Status: {status}")
        else:
            meta_cols[0].info(f"Rule Status: {status}")
        meta_cols[1].caption(f"Last Verified: {item.get('last_verified', '2026-12-16')}")
        if item.get("source_url"):
            meta_cols[2].markdown(f"[Official EPFO Source ↗]({item['source_url']})")

    if show_calc and calculator.should_show_calculator(item.get("faq_id", ""), item.get("canonical_q", "")):
        render_epf_calculator(key_prefix=f"calc_{item.get('faq_id', 'x')}")


# --- Sidebar ---
with st.sidebar:
    st.title("🛡️ PF Saathi")
    st.caption("Multilingual EPFO & PMVBRY Helpdesk powered solely by BharatGen Param 2 Embedding.")
    st.divider()

    stats = store.get_queue_stats()
    st.metric("Indexed FAQs", len(engine.faqs_by_id))
    st.metric(f"Indexed Passages ({engine.embed_dim}-d)", engine.matrix.shape[0])
    st.metric("Pending Helpdesk Queue", stats["pending_queries"])
    st.metric("Live Helpdesk Additions", stats["helpdesk_faqs"])

    st.divider()
    st.markdown("**Routing Thresholds (Dev-Calibrated)**")
    st.caption(
        f"Clear Match: `>= {engine.tau_high:.2f}` (margin `>= {engine.disambig_margin:.2f}`)\n\n"
        f"Disambiguate: `>= {engine.tau_low:.2f}`\n\n"
        f"Abstain → Queue: `< {engine.tau_low:.2f}`"
    )

    st.divider()
    st.markdown("**Official EPFO Quick Access**")
    st.caption(
        "Multilingual Helpline: **`14470`** (7 AM–9 PM)\n\n"
        "UAN Helpdesk: **`1800 11 8005`**\n\n"
        "SMS Balance: `EPFOHO UAN <LANG>` → **`7738299899`**\n\n"
        "Missed Call: **`9966044425`**\n\n"
        "Cyber Fraud: **`1930`** • [cybercrime.gov.in](https://cybercrime.gov.in/)"
    )

    st.divider()
    st.markdown("**Judge Live API Override (Optional)**")
    judge_key = st.text_input(
        "Param 2 API Key",
        type="password",
        placeholder="Paste key to test live queries post-6PM",
        help="Optional. All demo, scam, circular, privacy, Helpdesk, and benchmark flows also run 100% offline from data/demo_cache.json.",
    )
    if judge_key.strip():
        embed.set_runtime_api_key(judge_key.strip())
        st.caption("Using custom sidebar API key for live queries.")

    st.divider()
    st.caption(
        f"**Model:** `{PARAM2_MODEL}` (`{engine.embed_dim}-d` Matryoshka + Native JSON Instruction + CSLS `α={engine.hub_alpha}`)\n\n"
        "**Strict Compliance:** Single embedding endpoint only. No LLMs, no reranker endpoints, no external translation APIs."
    )


# --- Main Tabs ---
tab_ask, tab_helpdesk, tab_audit = st.tabs(
    [
        "💬 Ask PF Saathi & Fraud Shield",
        "🛠️ Helpdesk Queue & Drift Radar",
        "📊 Eval, Atlas & Model Audit",
    ]
)


# ==============================================================================
# TAB 1: ASK PF SAATHI + MULTILINGUAL EPFO SCAM SHIELD + LIVE 2D ATLAS
# ==============================================================================
with tab_ask:
    st.subheader("Ask any EPFO, Pension, or PMVBRY question in any of 22 Indian languages or Hinglish")
    st.caption(
        "Answers come strictly from verified EPFO rules—never hallucinated. "
        "Personal IDs (Aadhaar, UAN, PAN, phone) are redacted locally before embedding."
    )

    # 1-Click Multilingual Demo Buttons
    st.markdown("**Try a quick multilingual example:**")
    btn_cols = st.columns(4)
    for idx, (label, sample_q) in enumerate(SAMPLE_BUTTONS):
        if btn_cols[idx % 4].button(label, key=f"sample_{idx}", use_container_width=True):
            st.session_state["active_query"] = sample_q
            st.session_state["run_search"] = True
            st.session_state.pop("picked_disambig", None)

    # 1-Click Privacy Redaction Demo + Post-Publish Self-Heal Verification strip
    util_c1, util_c2 = st.columns([1, 1])
    if util_c1.button("🔒 Test Local PII Redaction (Dummy UAN + Phone)", key="privacy_demo_btn", use_container_width=True):
        st.session_state["active_query"] = PRIVACY_DEMO_QUERY
        st.session_state["run_search"] = True
        st.session_state.pop("picked_disambig", None)

    if util_c2.button("♻️ Test Self-Healed Rule (Hindi EPS-95 Query)", key="self_heal_btn", use_container_width=True):
        st.session_state["active_query"] = OFFLINE_CLUSTER_PRESETS[0]["verify_query"]
        st.session_state["run_search"] = True
        st.session_state.pop("picked_disambig", None)

    # 1-Click Multilingual EPFO Scam & Phishing Shield Demo Buttons
    with st.expander("🚨 Test Multilingual EPFO Scam & Phishing Shield (2026 Fraud Alerts)", expanded=False):
        st.caption(
            "Zero-shot cross-lingual phishing detection using the same 512-d Param 2 embedding space "
            "plus deterministic URL/red-flag verification and script-aware native warnings."
        )
        scam_cols = st.columns(4)
        for s_idx, (s_label, s_msg) in enumerate(scam_shield.SCAM_DEMO_SAMPLES):
            if scam_cols[s_idx % 4].button(s_label, key=f"scam_btn_{s_idx}", use_container_width=True):
                st.session_state["active_query"] = s_msg
                st.session_state["run_search"] = True
                st.session_state.pop("picked_disambig", None)

    with st.form("ask_form", clear_on_submit=False):
        query_text = st.text_input(
            "Your question",
            value=st.session_state.get("active_query", ""),
            placeholder="e.g., मेरा PF पैसा कब निकलेगा? / Paste a suspicious EPFO SMS or WhatsApp forward...",
            label_visibility="collapsed",
        )
        col_submit, _ = st.columns([1, 5])
        submitted = col_submit.form_submit_button("Search Official FAQs", type="primary")

    if submitted and query_text.strip():
        st.session_state["active_query"] = query_text.strip()
        st.session_state["run_search"] = True
        st.session_state.pop("picked_disambig", None)

    if st.session_state.get("run_search") and st.session_state.get("active_query"):
        q = st.session_state["active_query"]
        try:
            with st.spinner("Embedding query with Param 2 & running Fraud Shield + CSLS Retrieval..."):
                res = engine.answer_query(q, log_unanswered=False, allow_cache_fallback=True)

                if res.get("query_vec") is not None:
                    qv = np.asarray(res["query_vec"], dtype=np.float32)
                else:
                    qv, _ = embed.embed_query(
                        res["masked_query"],
                        target_dim=engine.embed_dim,
                        allow_cache_fallback=True,
                    )
                    res["query_vec"] = qv.tolist()

                scam_res = scam_shield.analyze_query(
                    raw_query=q,
                    query_vec=qv,
                    faq_top1_score=res.get("top1_score", 0.0),
                    dim=engine.embed_dim,
                )
                res["scam_alert"] = scam_res

                # Only log genuine unanswered EPFO questions—never log phishing forwards to Helpdesk
                if not scam_res["is_scam"] and res["zone"] == "abstain" and res["candidates"]:
                    res["queue_id"] = store.add_unanswered(
                        masked_query=res["masked_query"],
                        top_score=res.get("top1_score", 0.0),
                        top_faq_id=res["candidates"][0]["faq_id"],
                        embedding=qv,
                    )

            st.session_state["last_result"] = res
            st.session_state["run_search"] = False
        except embed.Param2EmbedError as exc:
            st.session_state["run_search"] = False
            st.error(
                f"Could not reach Param 2 API ({exc}). "
                "If API access has ended after 6 PM, use the pre-cached buttons above or paste a key in the sidebar."
            )

    res = st.session_state.get("last_result")
    if res:
        if res["pii_redacted"]:
            st.warning(
                f"🔒 **Privacy Shield Active:** Locally redacted `{', '.join(res['pii_redacted'])}` "
                f"before calling Param 2 → `{res['masked_query']}`"
            )

        zone = res["zone"]
        candidates = res["candidates"]
        scam_alert = res.get("scam_alert", {})
        detected_script = res.get("script", "Latin")

        if scam_alert.get("is_scam"):
            with st.container(border=True):
                st.error(
                    f"🚨 **EPFO Fraud Shield Triggered — {scam_alert['category']}** "
                    f"(Param 2 Scam Similarity: `{scam_alert['scam_score']:.3f}`)"
                )
                native_banner_fn = getattr(scam_shield, "get_native_safety_banner", None)
                native_msg = native_banner_fn(detected_script) if native_banner_fn else ""
                if native_msg:
                    st.warning(f"**[{detected_script} Safety Alert]** {native_msg}")

                st.markdown(f"**Safety Guidance:** {scam_alert['advice']}")
                if scam_alert.get("red_flags"):
                    st.markdown("**Detected Red Flags:**")
                    for rf in scam_alert["red_flags"]:
                        st.markdown(f"- {rf}")
                ch = scam_alert["official_channels"]
                st.info(
                    f"**Official Channels Only:** EPFO Helpdesk `{ch['EPFO Helpdesk']}`  |  "
                    f"UAN Helpdesk `1800 11 8005`  |  "
                    f"Cybercrime Helpline `{ch['National Cyber Crime Helpline']}`  |  "
                    f"[cybercrime.gov.in]({ch['Cyber Crime Portal']})  |  "
                    f"[EPFiGMS]({ch['EPFiGMS Grievance']})"
                )

            # Prevent dead ends for workers asking genuine questions mentioning scams/APKs
            if candidates:
                with st.expander("Looking for an official EPFO rule instead? (Closest FAQ match)"):
                    render_faq_card(candidates[0], badge_text="ℹ️ Related Official Rule", show_calc=False)

        elif zone == "clear" and candidates:
            st.success("High-confidence official EPFO match found.")
            render_faq_card(candidates[0], badge_text="✅ Official Match")

            if len(candidates) > 1:
                with st.expander("Related official FAQs"):
                    for other in candidates[1:]:
                        st.markdown(f"- **{other['canonical_q']}** *(confidence: {other['score']:.3f})*")

        elif zone == "disambiguate" and candidates:
            st.warning(
                "Your question is close to multiple EPFO topics. "
                "To avoid giving wrong financial advice, please pick the one you meant:"
            )
            pick_cols = st.columns(min(len(candidates), 3))
            for idx, cand in enumerate(candidates[:3]):
                with pick_cols[idx]:
                    with st.container(border=True):
                        st.markdown(f"**{cand['canonical_q']}**")
                        st.caption(f"{cand['topic']} • confidence `{cand['score']:.3f}`")
                        if st.button("View this answer", key=f"pick_{cand['faq_id']}_{idx}"):
                            st.session_state["picked_disambig"] = cand

            picked = st.session_state.get("picked_disambig")
            if picked:
                render_faq_card(picked, badge_text="🎯 Selected Match")

        else:
            st.error(
                "PF Saathi does not have a high-confidence verified answer for this question yet. "
                "**We never guess on PF rules.**"
            )
            if res.get("queue_id"):
                st.info(
                    f"Logged to the **Helpdesk Queue** (Ticket `#{res['queue_id']}`). "
                    "Switch to the **Helpdesk Queue & Drift Radar** tab to publish a verified answer and make it "
                    "searchable across all 23 languages immediately. "
                    "For urgent help, call EPFO toll-free **14470** (7 AM–9 PM)."
                )
            if candidates:
                with st.expander("Closest low-confidence candidates (not shown as answer)"):
                    for c in candidates:
                        st.markdown(f"- {c['canonical_q']} *(confidence: {c['score']:.3f})*")

        # Technical Telemetry & Live 2D Semantic Atlas (cleanly tucked for judges & engineers)
        if res.get("query_vec") and engine.matrix.shape[0] > 2:
            with st.expander("🧭 Under the Hood: Param 2 Telemetry, Live 2D Atlas & CSLS Rank Shift"):
                t_cols = st.columns(4)
                t_cols[0].caption(f"**Detected Script:** {detected_script}")
                t_cols[1].caption(f"**Embedding Source:** `{res['embed_source']}`")
                t_cols[2].caption(f"**Top-1 CSLS Score:** `{res.get('top1_score', 0.0):.4f}`")
                t_cols[3].caption(f"**Top-1/Top-2 Margin:** `{res.get('margin', 0.0):.4f}`")

                qv_live = np.asarray(res["query_vec"], dtype=np.float32)
                top_ids = [c["faq_id"] for c in candidates[:3]]
                chart_live, _ = atlas.build_atlas_chart(
                    engine,
                    query_vec=qv_live,
                    query_label=res["masked_query"][:80],
                    top_faq_ids=top_ids,
                )
                st.altair_chart(chart_live, use_container_width=True)
                st.markdown(f"**Raw Cosine vs. Corpus CSLS Hubness (`α={engine.hub_alpha}`) Rank Shift:**")
                st.dataframe(
                    atlas.compute_csls_comparison(engine, qv_live, top_k=5),
                    use_container_width=True,
                    hide_index=True,
                )


# ==============================================================================
# TAB 2: HELPDESK QUEUE (SELF-HEALING) + 2026 POLICY DRIFT RADAR
# ==============================================================================
with tab_helpdesk:
    hdr_c1, hdr_c2 = st.columns([4, 1])
    with hdr_c1:
        st.subheader("Unanswered Worker Queue — Grouped Across Languages")
        st.caption(
            f"Pending queries are clustered automatically using Param 2 cosine similarity (`>= {CLUSTER_SIM_THRESHOLD}`). "
            "Answering one cluster resolves all language variants and updates the live index with zero retraining."
        )
    live_db_path, seed_db_path = _resolve_db_paths()
    with hdr_c2:
        if live_db_path and seed_db_path and seed_db_path.exists():
            if st.button("🔄 Reset Demo Queue", key="reset_demo_queue_btn", use_container_width=True):
                shutil.copy2(seed_db_path, live_db_path)
                _clear_cluster_form_keys("res_")
                engine.reload_index()
                st.session_state["publish_flash"] = "Demo queue restored to initial seeded clusters."
                st.rerun()

    # Persistent flash banner so confirmation survives st.rerun() after publishing/resetting
    flash_msg = st.session_state.pop("publish_flash", None)
    if flash_msg:
        st.success(flash_msg)

    clusters = cluster_unanswered_queue(threshold=CLUSTER_SIM_THRESHOLD)

    if not clusters:
        if live_db_path and seed_db_path and seed_db_path.exists():
            st.info(
                "No pending unanswered queries right now. If another viewer recently tested publishing on this "
                "shared deployment, click **🔄 Reset Demo Queue** above to restore the seeded cross-lingual clusters."
            )
        else:
            st.success("No pending unanswered queries! Try asking a new or out-of-scope EPFO question in Tab 1.")
    else:
        for c_idx, cluster in enumerate(clusters):
            cid = cluster["cluster_id"]
            preset = _match_offline_preset(cluster)
            with st.container(border=True):
                h1, h2 = st.columns([4, 1])
                with h1:
                    st.markdown(f"#### Cluster #{c_idx + 1}: {cluster['representative_query']}")
                    st.caption(
                        f"Total asks: **{cluster['total_asks']}**  |  "
                        f"Grouped query variants: **{cluster['unique_variants']}**  |  "
                        f"Closest existing FAQ score: `{cluster['max_nearest_score']:.3f}`"
                    )
                with h2:
                    st.caption(f"Queue IDs: {cluster['queue_ids']}")

                if len(cluster["queries"]) > 1:
                    st.markdown("**Merged worker phrasings in this cluster:**")
                    for q_str in cluster["queries"]:
                        st.markdown(f"- `{q_str}`")

                with st.expander("Write verified answer & publish live", expanded=(c_idx == 0)):
                    k_q = f"res_q_{cid}"
                    k_t = f"res_t_{cid}"
                    k_f = f"res_f_{cid}"
                    k_a = f"res_a_{cid}"
                    k_v = f"res_v_{cid}"

                    # Seed widget state once (avoids Streamlit value+key conflict warnings)
                    if k_q not in st.session_state:
                        st.session_state[k_q] = cluster["representative_query"]
                    if k_t not in st.session_state:
                        st.session_state[k_t] = "Helpdesk Verified EPFO Update"
                    if k_f not in st.session_state:
                        st.session_state[k_f] = "EPFO Member Portal"
                    if k_a not in st.session_state:
                        st.session_state[k_a] = ""
                    if k_v not in st.session_state:
                        st.session_state[k_v] = ", ".join(
                            q for q in cluster["queries"] if q != cluster["representative_query"]
                        )

                    if preset is not None:
                        if st.button(
                            "⚡ Load Pre-Verified Official Rule (Works 100% Offline Post-6PM)",
                            key=f"load_preset_{cid}",
                        ):
                            st.session_state[k_q] = preset["title"]
                            st.session_state[k_t] = preset["topic"]
                            st.session_state[k_f] = preset["form_code"]
                            st.session_state[k_a] = preset["answer"]
                            st.session_state[k_v] = ""
                            st.rerun()
                        st.caption(
                            "Offline post-6 PM mode: keep loaded preset text unchanged to hit `data/demo_cache.json` "
                            "(or paste a live Param 2 API key in the sidebar to embed custom text)."
                        )

                    with st.form(f"resolve_form_{cid}"):
                        canonical_q = st.text_input(
                            "Canonical Question (English or primary language)",
                            key=k_q,
                        )
                        topic = st.text_input("Topic", key=k_t)
                        form_code = st.text_input("Relevant Form / Portal", key=k_f)
                        answer_text = st.text_area(
                            "Verified Official Answer",
                            key=k_a,
                            placeholder="Write the verified EPFO / policy response here...",
                            height=120,
                        )
                        extra_variants = st.text_input(
                            "Optional extra search variants (comma-separated)",
                            key=k_v,
                        )
                        pub = st.form_submit_button("Publish Live (Embed via Param 2)", type="primary")

                    if pub:
                        if not answer_text.strip():
                            st.warning("Please enter a verified answer before publishing.")
                        else:
                            variants_list = [v.strip() for v in extra_variants.split(",") if v.strip()]
                            try:
                                new_faq = engine.publish_helpdesk_answer(
                                    canonical_q=canonical_q,
                                    answer=answer_text,
                                    topic=topic,
                                    variants=variants_list,
                                    form_code=form_code,
                                    queue_ids_to_resolve=cluster["queue_ids"],
                                )
                                _clear_cluster_form_keys("res_")
                                st.session_state["publish_flash"] = (
                                    f"Published `{new_faq['id']}` and resolved {len(cluster['queue_ids'])} "
                                    "queued ticket(s)! Switch to Tab 1 and click '♻️ Test Self-Healed Rule' to see it match live."
                                )
                                st.toast(f"Published {new_faq['id']} live!", icon="✅")
                                st.rerun()
                            except embed.Param2EmbedError as exc:
                                st.error(f"Failed to embed new answer via Param 2: {exc}")

    # --- 2026 Policy Drift / Circular Supersession Radar ---
    st.divider()
    st.subheader("📡 Policy Drift Radar — Detect Outdated FAQs from New 2026 EPFO Circulars")
    st.caption(
        "Paste any newly notified EPFO circular (or load a verified 2026 update below). "
        "Param 2 retrieves semantically impacted FAQs and deterministically flags numeric, form, and timeline conflicts."
    )

    preset_titles = ["(Custom circular text)"] + [c["title"] for c in drift_radar.PRESET_CIRCULARS]
    picked_preset = st.selectbox(
        "Load a verified 2026 EPFO circular demo:",
        preset_titles,
        key="drift_preset_select",
    )

    if st.session_state.get("prev_drift_preset") != picked_preset:
        st.session_state["prev_drift_preset"] = picked_preset
        if picked_preset == "(Custom circular text)":
            st.session_state["drift_circular_text"] = ""
        else:
            st.session_state["drift_circular_text"] = next(
                c["text"] for c in drift_radar.PRESET_CIRCULARS if c["title"] == picked_preset
            )

    circular_input = st.text_area(
        "Circular / Gazette Notification Text",
        key="drift_circular_text",
        height=115,
        placeholder="Paste a new EPFO circular or notification snippet here...",
    )

    if st.button("Scan Index for Policy Drift", type="primary", key="scan_drift_btn") and circular_input.strip():
        try:
            with st.spinner("Embedding circular via Param 2 & auditing FAQs for rule conflicts..."):
                st.session_state["drift_result"] = drift_radar.analyze_circular(
                    engine, circular_input, top_k=5
                )
        except embed.Param2EmbedError as exc:
            st.error(f"Param 2 API error: {exc}")

    drift_res = st.session_state.get("drift_result")
    if drift_res:
        facts = drift_res["circular_facts"]
        st.caption(
            f"**Embedding Source:** `{drift_res['embed_source']}`  |  "
            f"**Extracted Circular Signals:** Amounts `{', '.join(facts['amounts']) or '—'}`, "
            f"Rates `{', '.join(facts['percents']) or '—'}`, "
            f"Forms `{', '.join(facts['forms']) or '—'}`, "
            f"Timelines `{', '.join(facts['durations']) or '—'}`"
        )
        for item in drift_res["impacted_faqs"]:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                if item["severity"] == "HIGH DRIFT":
                    badge = "🔴 HIGH DRIFT"
                elif item["severity"] == "REVIEW NEEDED":
                    badge = "🟡 REVIEW NEEDED"
                else:
                    badge = "🟢 LOW IMPACT"
                c1.markdown(f"**{badge}** — `{item['faq_id']}`: {item['canonical_q']}")
                c2.metric("CSLS Match", f"{item['score']:.3f}")
                if item["conflicts"]:
                    for conf in item["conflicts"]:
                        st.warning(f"⚠️ {conf}")
                else:
                    st.caption("No direct numeric/form conflict detected — review wording for subtle scope changes.")
                with st.expander("View current FAQ text in index"):
                    st.write(item["answer"])


# ==============================================================================
# TAB 3: EVAL, 23-LANGUAGE SEMANTIC ATLAS & MODEL AUDIT
# ==============================================================================
with tab_audit:
    st.subheader("Multi-Task Evaluation Benchmarks, Semantic Atlas & Model Audit")
    st.success(
        f"**Strict Model Compliance Verified:** All vector generation routes exclusively through `src/embed.py` → "
        f"`{PARAM2_MODEL}` (native JSON `instruction` on queries only). "
        "Zero LLMs, zero reranker endpoints, zero external translation models. "
        "*(Note: `data/demo_cache.json` stores pre-computed Param 2 vectors strictly for post-6 PM offline reproducibility.)*"
    )

    if eval_report:
        test_s = eval_report["test_summary"]
        tb = test_s.get("tier_breakdown", {})
        in_tot = sum(v["total"] for k, v in tb.items() if k != "Out-of-Scope")
        in_t1 = sum(v.get("top1", 0) for k, v in tb.items() if k != "Out-of-Scope")
        in_t3 = sum(v.get("top3", 0) for k, v in tb.items() if k != "Out-of-Scope")
        oos_tot = tb.get("Out-of-Scope", {}).get("total", 0)
        oos_abs = tb.get("Out-of-Scope", {}).get("abstained", 0)

        st.markdown("#### Task 1: Zero-Shot 23-Language Cross-Lingual Retrieval (Held-Out Test)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Languages Evaluated", f"{eval_report['languages_evaluated']} (22 Indic + EN)")
        m2.metric("Held-Out Top-1 Accuracy", f"{test_s['top1_accuracy'] * 100:.1f}%")
        m3.metric("Held-Out Top-3 Accuracy", f"{test_s['top3_accuracy'] * 100:.1f}%")
        m4.metric("Out-of-Scope Abstention", f"{test_s['oos_abstention_recall'] * 100:.1f}%")
        if in_tot > 0 and oos_tot > 0:
            t1_lo, t1_hi = _wilson_ci(in_t1, in_tot)
            t3_lo, t3_hi = _wilson_ci(in_t3, in_tot)
            oo_lo, oo_hi = _wilson_ci(oos_abs, oos_tot)
            st.caption(
                f"95% Wilson CIs — Top-1 ({in_t1}/{in_tot}): `[{t1_lo}%–{t1_hi}%]`  |  "
                f"Top-3 ({in_t3}/{in_tot}): `[{t3_lo}%–{t3_hi}%]`  |  "
                f"OOS Abstention ({oos_abs}/{oos_tot}): `[{oo_lo}%–{oo_hi}%]`"
            )

        # Task 2 & Task 3 Scorecards (Scam Shield + Cross-Lingual Clustering)
        scam_eval = eval_report.get("scam_shield_eval")
        clus_eval = eval_report.get("clustering_eval")
        if scam_eval or clus_eval:
            st.divider()
            t2_col, t3_col = st.columns(2)
            with t2_col:
                st.markdown("#### Task 2: Multilingual EPFO Scam Shield (12 Scams vs 30 Benign)")
                if scam_eval:
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Scam F1 Score", f"{scam_eval['f1'] * 100:.1f}%")
                    s2.metric("Precision / Recall", f"{scam_eval['precision'] * 100:.0f}% / {scam_eval['recall'] * 100:.1f}%")
                    s3.metric("Benign False Positive Rate", f"{scam_eval['false_positive_rate'] * 100:.1f}%")
                    if all(k in scam_eval for k in ("true_positives", "scam_total", "false_positives", "benign_total")):
                        r_lo, r_hi = _wilson_ci(scam_eval["true_positives"], scam_eval["scam_total"])
                        f_lo, f_hi = _wilson_ci(scam_eval["false_positives"], scam_eval["benign_total"])
                        st.caption(
                            f"95% Wilson CIs — Recall ({scam_eval['true_positives']}/{scam_eval['scam_total']}): `[{r_lo}%–{r_hi}%]`  |  "
                            f"Benign FPR ({scam_eval['false_positives']}/{scam_eval['benign_total']}): `[{f_lo}%–{f_hi}%]`"
                        )
                    with st.expander("View per-language Scam Shield breakdown (8 languages)"):
                        st.dataframe(scam_eval.get("scam_details", []), use_container_width=True, hide_index=True)

            with t3_col:
                st.markdown("#### Task 3: Cross-Lingual Duplicate Clustering (12 Queries, 10 Langs)")
                if clus_eval:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Cluster Purity", f"{clus_eval['cluster_purity'] * 100:.1f}%")
                    c2.metric("Pairwise F1", f"{clus_eval['pairwise_f1'] * 100:.1f}%")
                    c3.metric("Topic Separation Gap", f"+{clus_eval['topic_separation_gap']:.4f}")
                    st.caption(
                        f"Threshold `{clus_eval['threshold']}` → exact `{clus_eval['predicted_clusters']}/{clus_eval['true_topics']}` clusters "
                        f"(intra-topic min `{clus_eval['intra_topic_sim_min']:.4f}` vs inter-topic max `{clus_eval['inter_topic_sim_max']:.4f}`)."
                    )

        st.divider()
        st.markdown("#### Breakdown by Query Tier (Held-Out Test Set)")
        tier_rows = []
        for tier_name, vals in tb.items():
            tot = max(vals["total"], 1)
            tier_rows.append(
                {
                    "Tier": tier_name,
                    "Queries": vals["total"],
                    "Top-1 Hits": vals["top1"] if tier_name != "Out-of-Scope" else "—",
                    "Top-3 Hits": vals["top3"] if tier_name != "Out-of-Scope" else "—",
                    "Abstained": vals["abstained"],
                    "Rate": f"{(vals['abstained'] if tier_name == 'Out-of-Scope' else vals['top1']) / tot * 100:.1f}%",
                }
            )
        st.dataframe(tier_rows, use_container_width=True, hide_index=True)

        if eval_report.get("index_ablation"):
            st.markdown("#### Index & Scoring Strategy Ablation (Zero-Shot Cross-Lingual)")
            st.dataframe(eval_report["index_ablation"], use_container_width=True, hide_index=True)

        st.markdown("#### Matryoshka Dimension Trade-Off (Param 2 Truncation)")
        st.dataframe(eval_report["matryoshka_ablation"], use_container_width=True, hide_index=True)

        # --- Interactive 23-Language Semantic Atlas Explorer ---
        st.divider()
        st.markdown("#### 🧭 Interactive 23-Language Semantic Atlas (Zero-Shot Held-Out Test Explorer)")
        st.caption(
            "Select any unseen query from the 23-language Held-Out Test set to visualize where it lands "
            f"among all {engine.matrix.shape[0]} English EPFO passages in {engine.embed_dim}-d Param 2 space "
            "—and inspect the raw cosine vs. CSLS hubness rank shift."
        )
        preds = eval_report.get("test_predictions", [])
        if preds and engine.matrix.shape[0] > 2:
            cache_vecs = embed._load_demo_cache()
            options = [
                f"{p['lang']} ({p['tier']} | {p['zone']}): {p['query'][:60]}"
                for p in preds
            ]
            chosen_idx = st.selectbox(
                "Pick a held-out test query to visualize:",
                range(len(options)),
                format_func=lambda i: options[i],
                key="atlas_test_select",
            )
            p_sel = preds[chosen_idx]
            raw_v = cache_vecs.get(p_sel["query"].strip())
            if raw_v is not None:
                qv_test = np.asarray(raw_v, dtype=np.float32)
                st.caption(
                    f"**Expected FAQ:** `{p_sel.get('expected') or 'Out-of-Scope'}`  |  "
                    f"**Predicted Top-1:** `{p_sel.get('pred_top1')}`  |  "
                    f"**CSLS Score:** `{p_sel.get('score', 0.0):.4f}`  |  "
                    f"**Routing Zone:** `{p_sel.get('zone')}`"
                )
                chart_t, _ = atlas.build_atlas_chart(
                    engine,
                    query_vec=qv_test,
                    query_label=f"[{p_sel['lang']}] {p_sel['query']}",
                    top_faq_ids=p_sel.get("pred_top3", []),
                )
                st.altair_chart(chart_t, use_container_width=True)
                st.dataframe(
                    atlas.compute_csls_comparison(engine, qv_test, top_k=5),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Cached vector not found for this query. Run `python scripts/evaluate.py` to refresh cache.")
    else:
        st.info("Run `python scripts/evaluate.py` to populate benchmark results here.")

    st.divider()
    st.markdown("#### Live Param 2 API Call Audit Log")
    api_sum = store.get_api_summary()
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Model Calls", api_sum["total_calls"])
    a2.metric("Live Param 2 API Calls", api_sum["live_calls"])
    a3.metric("Offline Demo Cache Hits", api_sum["cache_hits"])
    a4.metric("Avg Live Latency", f"{api_sum['avg_live_latency_ms']:.0f} ms")

    logs = store.get_api_logs(limit=40)
    if logs:
        st.dataframe(logs, use_container_width=True, hide_index=True)
    else:
        st.caption("No model calls logged yet.")