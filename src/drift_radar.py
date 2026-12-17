import re
from typing import Any, Dict, List, Set

from src import embed
from src.engine import PFSaathiEngine

PRESET_CIRCULARS: List[Dict[str, str]] = [
    {
        "title": "S.O. 5109(E) — Statutory Wage Ceiling Raised to ₹25,000 (17 Sept 2026)",
        "text": (
            "Notification S.O. 5109(E) dated 17 September 2026 under the Code on Social Security, 2020: "
            "The Central Government notifies ₹25,000 per month as the revised statutory EPF wage ceiling, "
            "replacing the earlier ₹15,000 monthly ceiling. New joiners earning up to ₹25,000 must be "
            "enrolled; mandatory contributions remain 12% employee (₹3,000) and 12% employer (8.33% EPS "
            "₹2,083 + 3.67% EPF ₹917)."
        ),
    },
    {
        "title": "CBT 240th Meeting — 10% Minimum Balance & 2-Month Final Wait (19 Nov 2026, Pending Notification)",
        "text": (
            "EPFO Central Board of Trustees 240th meeting approval dated 19 November 2026 (awaiting formal "
            "gazette notification): Reduces minimum retained PF balance for partial withdrawals from 25% "
            "to 10% (allowing up to 90% withdrawal), cuts the unemployment waiting period for final PF "
            "settlement from 12 months to 2 months, and introduces a Systematic Withdrawal Plan for members "
            "aged above 55 with balances exceeding ₹5 lakh."
        ),
    },
    {
        "title": "EPF Scheme 2026 & Form 121 Tax Rule — ₹5 Lakh Auto-Settlement (2026)",
        "text": (
            "Under the EPF Scheme, 2026 (G.S.R. 525(E)) replacing the 1952 scheme, advance claims up to "
            "₹5 lakh are eligible for automated system settlement if KYC is complete, and 13 partial "
            "withdrawal provisions are merged into 3 groups (Essential Needs, Housing, Special Circumstances). "
            "Effective 1 April 2026, Form 121 replaces Forms 15G and 15H for claiming nil-TDS exemption."
        ),
    },
    {
        "title": "EPFO 3.0 — BHIM UPI PF Withdrawal Rollout (Dec 2026)",
        "text": (
            "Under the EPFO 3.0 technology upgrade, eligible members will be able to view withdrawable PF "
            "balances and initiate instant UPI-based partial PF withdrawals through the BHIM application "
            "under the simplified 3-category withdrawal framework."
        ),
    },
]

AMOUNT_REGEX = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakh|lakhs|crore|crores|k)?\b",
    re.IGNORECASE,
)
PERCENT_REGEX = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
FORM_REGEX = re.compile(r"\bforms?\s+([0-9]+[a-z]?(?:\s*(?:and|/|&)\s*[0-9]+[a-z]?)?)\b", re.IGNORECASE)
DURATION_REGEX = re.compile(r"\b(\d+)\s*(months?|days?|years?)\b", re.IGNORECASE)
SCHEME_YEAR_REGEX = re.compile(r"\b(1952|1995|2020|2025|2026)\b")


def _normalize_rupees(raw_num: str, unit: str) -> int:
    val = float(raw_num.replace(",", ""))
    u = (unit or "").lower()
    if "lakh" in u:
        val *= 100_000
    elif "crore" in u:
        val *= 10_000_000
    elif u == "k":
        val *= 1_000
    return int(round(val))


def _fmt_rupees(amount: int) -> str:
    if amount >= 100_000 and amount % 100_000 == 0:
        return f"₹{amount // 100_000} lakh"
    return f"₹{amount:,}"


def extract_policy_facts(text: str) -> Dict[str, Set[Any]]:
    amounts: Set[int] = set()
    for num, unit in AMOUNT_REGEX.findall(text):
        try:
            amounts.add(_normalize_rupees(num, unit))
        except ValueError:
            pass

    percents = {f"{p}%" for p in PERCENT_REGEX.findall(text)}

    forms: Set[str] = set()
    for grp in FORM_REGEX.findall(text):
        for token in re.split(r"\s*(?:and|/|&)\s*", grp, flags=re.IGNORECASE):
            tok = token.strip().upper()
            if tok:
                forms.add(f"Form {tok}")

    durations = {
        f"{n} {u.lower().rstrip('s')}"
        for n, u in DURATION_REGEX.findall(text)
    }
    years = set(SCHEME_YEAR_REGEX.findall(text))

    return {
        "amounts": amounts,
        "percents": percents,
        "forms": forms,
        "durations": durations,
        "years": years,
    }


def _detect_conflicts(circ_facts: Dict[str, Set[Any]], faq_facts: Dict[str, Set[Any]]) -> List[str]:
    conflicts: List[str] = []

    c_amt, f_amt = circ_facts["amounts"], faq_facts["amounts"]
    if c_amt and f_amt and not (c_amt == f_amt):
        new_only = sorted(c_amt - f_amt)
        old_only = sorted(f_amt - c_amt)
        if new_only and old_only:
            conflicts.append(
                f"Rupee limit shift: Circular cites {', '.join(_fmt_rupees(x) for x in new_only[:3])} "
                f"vs. FAQ cites {', '.join(_fmt_rupees(x) for x in old_only[:3])}"
            )

    c_pct, f_pct = circ_facts["percents"], faq_facts["percents"]
    if c_pct and f_pct:
        new_p = sorted(c_pct - f_pct)
        old_p = sorted(f_pct - c_pct)
        if new_p and old_p:
            conflicts.append(f"Percentage shift: Circular {', '.join(new_p[:3])} vs. FAQ {', '.join(old_p[:3])}")

    c_frm, f_frm = circ_facts["forms"], faq_facts["forms"]
    if c_frm and f_frm:
        new_f = sorted(c_frm - f_frm)
        old_f = sorted(f_frm - c_frm)
        if new_f and old_f:
            conflicts.append(f"Form change: Circular {', '.join(new_f[:3])} vs. FAQ {', '.join(old_f[:3])}")

    c_dur, f_dur = circ_facts["durations"], faq_facts["durations"]
    if c_dur and f_dur:
        new_d = sorted(c_dur - f_dur)
        old_d = sorted(f_dur - c_dur)
        if new_d and old_d:
            conflicts.append(f"Timeline shift: Circular {', '.join(new_d[:3])} vs. FAQ {', '.join(old_d[:3])}")

    if "2026" in circ_facts["years"] and ("1952" in faq_facts["years"] or "1995" in faq_facts["years"]):
        legacy = sorted(faq_facts["years"] & {"1952", "1995"})
        conflicts.append(f"Legacy scheme reference: FAQ references {', '.join(legacy)} scheme while circular cites 2026")

    return conflicts


def analyze_circular(
    engine: PFSaathiEngine,
    circular_text: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Embed a new EPFO circular via Param 2, retrieve the semantically impacted FAQs,
    and flag deterministic numeric/form/timeline conflicts for helpdesk review.
    """
    clean_text = circular_text.strip()
    vec, embed_source = embed.embed_query(
        clean_text,
        target_dim=engine.embed_dim,
        allow_cache_fallback=True,
    )
    candidates = engine.rank_faqs(vec, top_k=top_k)
    circ_facts = extract_policy_facts(clean_text)

    impacted: List[Dict[str, Any]] = []
    for cand in candidates:
        faq_text = f"{cand['canonical_q']}\n{cand['answer']}"
        faq_facts = extract_policy_facts(faq_text)
        conflicts = _detect_conflicts(circ_facts, faq_facts)

        if conflicts and cand["score"] >= 0.65:
            severity = "HIGH DRIFT"
        elif cand["score"] >= 0.70 or conflicts:
            severity = "REVIEW NEEDED"
        else:
            severity = "LOW IMPACT"

        impacted.append(
            {
                **cand,
                "severity": severity,
                "conflicts": conflicts,
            }
        )

    return {
        "embed_source": embed_source,
        "circular_facts": {
            "amounts": [_fmt_rupees(x) for x in sorted(circ_facts["amounts"])],
            "percents": sorted(circ_facts["percents"]),
            "forms": sorted(circ_facts["forms"]),
            "durations": sorted(circ_facts["durations"]),
        },
        "impacted_faqs": impacted,
    }