from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _find_raw(filename: str) -> Path:
    for candidate in [ROOT / "raw_scrapes" / filename, ROOT / filename]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in raw_scrapes/ or project root.")


with open(_find_raw("faqs_raw.json"), "r", encoding="utf-8") as f:
    pmvbry_raw = json.load(f)

with open(_find_raw("epfo_member_raw.json"), "r", encoding="utf-8") as f:
    member_raw = json.load(f)

DROP_IDS = {"epfo_008", "epfo_022", "epfo_080", "member_137"}

ANSWER_OVERRIDES = {
    "epfo_055": "No. There is no establishment baseline requirement for an eligible First Timer employee to receive the Part A incentive.",
    "epfo_068": "Yes. In case of death of an eligible First Timer before the 1st or 2nd instalment is credited, the nominee receives the Part A incentive.",
    "epfo_074": "Yes. An employee who generates their own UAN using Face Authentication Technology (FAT) on the UMANG App can link it to the employer's establishment for scheme benefits.",
    "member_026": "Yes. Daily-rated and piece-rated employees working in a covered establishment are eligible to become EPF members.",
    "member_043": "No. Eligible employees in a covered establishment are mandatorily enrolled in EPF; opting out is not available.",
    "member_044": "No. An EPF member cannot discontinue EPF membership while continuing in employment with a covered establishment.",
    "member_047": "Yes. You can continue your EPF membership after leaving employment until you withdraw your dues, though interest stops once the account becomes inoperative.",
    "member_054": "No. EPF withdrawal amounts are settled electronically into the member's verified bank account, not via money order.",
    "member_063": "Yes. Under Section 11 of the EPF & MP Act, PF contributions enjoy statutory priority over other debts during insolvency or winding up.",
    "member_074": "No. An employer cannot join the EPF as a member; coverage is for employees.",
    "member_077": "No. An employee who joins a covered establishment at or after attaining age 58 cannot become a member of the Employees' Pension Scheme (EPS).",
    "member_086": "Yes. An employee who did not opt for the earlier Family Pension Scheme, 1971 can join EPS-1995 subject to eligibility.",
    "member_095": "Yes. An EPS pensioner can draw pension from any notified bank branch across India under centralized pension disbursement.",
    "member_096": "No. EPS-1995 pension is a fixed monthly pension calculated from pensionable salary and service; there is no automatic annual increase or DA.",
    "member_100": "No. Surrendering or selling your full pension for a lump sum is not permitted under EPS-1995 (the commutation option was deleted from 26.09.2008).",
    "member_113": "Yes. A separate bank account is required to draw child pension (operated through a guardian if the child is a minor).",
    "member_115": "No. A member or family member cannot draw more than one EPS-1995 pension for the same spell of service.",
    "member_053": "Under the EDLI Scheme, 2026 (notified 29 June 2026), the maximum assurance benefit on death in service is ₹7,00,000 (minimum ₹2,50,000 with 12 months' continuous service, calculated as 35 × average monthly wages up to the wage ceiling + 50% of average PF balance capped at ₹1.75 lakh). Note: EPFO's legacy FAQ page still displays the older ₹6,00,000 figure.",
    "member_033": "Under the revised 2026 EPF withdrawal framework, partial withdrawals are consolidated into 3 categories (essential needs, housing, special circumstances) with a 12-month service requirement and access up to 75% of the balance (25% retained). Upon unemployment, 75% can be withdrawn immediately and the remaining 25% after 1 year of unemployment. Eligible claims up to ₹5 lakh are auto-settled via CITES in ~3 working days. (Legacy rule cited a 2-month resignation wait.)",
    "member_039": "Effective 17 September 2026 (Notification S.O. 5109(E) under the Code on Social Security, 2020), the mandatory EPF wage ceiling increased from ₹15,000 to ₹25,000/month. Employees earning up to ₹25,000/month are mandatorily covered, and existing members continue even after pay exceeds the ceiling. Higher-wage employees can opt in voluntarily with employer consent.",
    "member_041": "Effective 17 September 2026 (Notification S.O. 5109(E)), mandatory EPF coverage applies up to ₹25,000/month (revised upward from the earlier ₹15,000 ceiling). Employees joining for the first time with wages above ₹25,000/month are not mandatorily required to join, unless both employer and employee opt in jointly.",
}

UPDATED_2026_IDS = {"member_053", "member_033", "member_039", "member_041"}

SEED_VARIANTS = {
    # "epfo_001": ["UAN kya hota hai", "Universal Account Number meaning", "PF UAN full form", "UAN kya hai","UAN number kya hota hai"],
    # "epfo_048": ["UMANG app face auth UAN", "FAT UAN authentication kaise kare", "face verification PF"],
    # "epfo_049": ["PMVBRY first timer 15000 kaise milega", "Part A incentive instalments", "pehli naukri PF incentive"],
    # "epfo_054": ["maximum incentive first job scheme", "PMVBRY kitna paisa milta hai", "15000 limit Part A"],
    # "epfo_073": ["naya UAN kaise banaye", "generate UAN using UMANG app", "create UAN online"],
    # "epfo_079": ["EPFO complaint kaise kare", "PF grievance portal epfigms", "PF problem complaint online"],
    # "member_025": ["job chhodne ke baad PF par interest kab tak milega", "inoperative EPF account 36 months", "PF interest after leaving job"],
    # "member_029": ["company PF jama nahi kar rahi kaise check kare", "employer not depositing PF passbook check", "check monthly PF deposit SMS"],
    # "member_033": ["PF withdrawal kaise kare job chhodne ke baad", "resignation PF withdrawal waiting period 2026", "kitna PF nikal sakte hain 75 percent"],
    # "member_034": ["job change karne par PF transfer kaise kare", "Form 13 PF transfer online", "merge old PF account to new company"],
    # "member_039": ["PF mandatory salary limit 25000", "EPF wage ceiling 2026", "kitni salary par PF katna zaroori hai"],
    # "member_053": ["EDLI insurance claim amount 7 lakh", "EPF death insurance maximum amount", "PF member death benefit"],
    # "member_055": ["UAN status kaise check kare", "check my UAN active or not", "unified member portal UAN"],
    # "member_059": ["employer deducted PF but did not deposit complaint", "malik PF kaat kar jama nahi kar raha", "EPFO action against defaulting employer"],
    # "member_081": ["claim without employer signature Form 19 10C 31", "company sign nahi kar rahi PF kaise nikale", "online PF claim without employer attestation"],
    # "member_087": ["EPS 95 pension calculation formula", "monthly PF pension kitni milegi", "pensionable salary 60 months formula"],
    # "member_092": ["PF pension kis umar mein milti hai", "EPS pension age 58 or 50 early pension", "minimum age for EPFO pension"],
    # "member_116": ["Jeevan Pramaan Digital Life Certificate EPFO", "pensioner life certificate kab submit kare", "DLC submission UMANG CSC"],
    # "member_121": ["PF e-nomination Form 2 kaise bhare", "add family member nominee in EPF", "online nomination EPFO"],
    # "member_127": ["PF transfer ho gaya par pension amount transfer nahi hua", "EPS amount not transferred with PF", "only PF transferred not pension"],
    # "member_128": ["Mark Exit date of exit EPF EPS different", "date of exit update UAN portal", "how to mark exit in EPFO"],
}


def clean_text(text: str, is_question: bool = False) -> str:
    text = text.replace(
        "andwith a previous contributory membership of Employees Provident Fund either with EPFO or Exempted Trust and",
        "and",
    )
    text = text.replace("meet the meet the", "meet the")
    text = text.replace("EPO portal", "EPFO portal")
    text = text.replace("full calendar month**", "full calendar month")
    text = text.replace("EEPS ension", "EPS pension")
    text = text.replace("Date of Exist", "Date of Exit")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if is_question:
        text = re.sub(r"\?\s*\d+\s*$", "?", text)
    return text.strip()


def assign_pmvbry_topic(num: int) -> str:
    if num <= 8: return "PMVBRY: Key Definitions"
    if num <= 14: return "PMVBRY: Scheme Overview"
    if num <= 26: return "PMVBRY: Registration & Applicability"
    if num <= 47: return "PMVBRY: Employer Incentives (Part B)"
    if num <= 61: return "PMVBRY: First-Timer Incentives (Part A)"
    if num <= 72: return "PMVBRY: DBT Payments & Disbursal"
    if num <= 74: return "UAN & UMANG Face Auth"
    if num <= 78: return "PMVBRY: Exempted Establishments"
    return "EPFO Grievances & IT System"


def assign_member_topic(q: str, a: str) -> str:
    text = (q + " " + a).lower()
    if any(k in text for k in ["pension", "eps", "widow", "orphan", "commutation", "life certificate", "superannuation"]):
        return "EPS-1995 Pension & Family Pension"
    if any(k in text for k in ["edli", "assurance benefit"]):
        return "EDLI Life Insurance"
    if any(k in text for k in ["transfer", "form 13", "annexure-k"]):
        return "PF Account Transfer"
    if any(k in text for k in ["withdraw", "form-19", "form 19", "form-31", "attest", "mark exit"]):
        return "PF Withdrawal & Claims"
    if any(k in text for k in ["default", "not paid", "recover", "contractor", "insolvent", "406/409"]):
        return "Employer Default & Worker Rights"
    if any(k in text for k in ["nomination", "form no-2", "deceased", "nominee"]):
        return "Nomination & Death Claims"
    if any(k in text for k in ["international worker", "ssa", "nepal"]):
        return "International Workers"
    if any(k in text for k in ["uan", "passbook"]):
        return "UAN & Passbook"
    return "EPF Membership, Wages & Interest"


def detect_form_code(q: str, a: str) -> str:
    text = q + " " + a
    for code, pat in [
        ("Form 19 / 10C / 31", r"Form-19|Form 19"),
        ("Form 13 (Online Transfer)", r"Form 13"),
        ("Form 2 (E-Nomination)", r"Form No\.?-?\s*2"),
        ("Form 5 IF (EDLI)", r"EDLI|Assurance Benefit"),
        ("UMANG App (FAT)", r"UMANG|FAT"),
        ("EPFiGMS Portal", r"epfigms"),
        ("Digital Life Certificate (DLC)", r"Life Certificate|DLC"),
        ("Unified Member Portal", r"unifiedportal|Mark Exit"),
        ("Monthly ECR", r"\bECR\b"),
    ]:
        if re.search(pat, text, re.IGNORECASE):
            return code
    return "EPFO Member Portal"


def main() -> None:
    merged = []
    for item in pmvbry_raw + member_raw:
        if item["id"] in DROP_IDS:
            continue
        q = clean_text(item["canonical_q"], is_question=True)
        a = ANSWER_OVERRIDES.get(item["id"], clean_text(item["answer"]))
        if item["id"].startswith("epfo_"):
            topic = assign_pmvbry_topic(int(item["id"].split("_")[1]))
        else:
            topic = assign_member_topic(q, a)
        status = "Updated (Sept 2026)" if item["id"] in UPDATED_2026_IDS else "Notified"
        merged.append({
            "id": item["id"],
            "topic": topic,
            "canonical_q": q,
            "variants": SEED_VARIANTS.get(item["id"], []),
            "answer": a,
            "form_code": detect_form_code(q, a),
            "source_url": item["source_url"],
            "status": status,
            "last_verified": "2026-12-16",
        })

    out_path = DATA_DIR / "faqs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(merged)} verified FAQs -> {out_path}")
    for t, c in Counter(x["topic"] for x in merged).most_common():
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()