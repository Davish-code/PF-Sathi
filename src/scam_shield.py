import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import DATA_DIR, EMBED_DIM
from src.engine import _slice_and_normalize

SCAM_BANK_PATH = DATA_DIR / "scam_bank.npz"

OFFICIAL_DOMAINS = (
    "epfindia.gov.in",
    "epfo.gov.in",
    "epfigms.gov.in",
    "umang.gov.in",
    "cybercrime.gov.in",
    "gov.in",
)

URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s]+|\b[a-z0-9-]+\.(?:xyz|top|tk|ml|ga|cf|click|info|site|online|in|com|net|org)/[^\s]*",
    re.IGNORECASE,
)

SHORTENER_OR_APK_REGEX = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|shorturl|cutt\.ly)\b|\.apk\b",
    re.IGNORECASE,
)

RED_FLAG_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "Credential / OTP request",
        re.compile(
            r"\b(?:otp|pin|password|cvv|mpin|login details)\b|ओटीपी|पासवर्ड|पिन|ஓடிபி|கடவுச்சொல்",
            re.IGNORECASE,
        ),
    ),
    (
        "Upfront fee / commission demand",
        re.compile(
            r"\b(?:processing fee|commission|service charge|refundable deposit|pay rs|pay ₹|registration fee|release fee)\b|फीस|कमीशन|चार्ज|शुल्क|கட்டணம்",
            re.IGNORECASE,
        ),
    ),
    (
        "Urgent account / KYC block threat",
        re.compile(
            r"\b(?:blocked within|suspended|deactivated|freeze|frozen|within 24 hours|immediately click|urgent kyc)\b|ब्लॉक|बंद हो जाएगा|तात्काळ|உடனே|முடக்கப்படும்",
            re.IGNORECASE,
        ),
    ),
    (
        "APK / remote-access app instruction",
        re.compile(
            r"\b(?:anydesk|teamviewer|quicksupport|rustdesk|screen.?shar|install app|download apk|\.apk)\b|एपीके|ऐप इंस्टॉल",
            re.IGNORECASE,
        ),
    ),
]

SCAM_PROTOTYPES: List[Dict[str, str]] = [
    {
        "id": "scam_kyc_link",
        "category": "Fake KYC / Account-Block Phishing Link",
        "passage": (
            "Urgent SMS or WhatsApp warning that your EPFO UAN, PF account, or KYC will be "
            "blocked or suspended within 24 hours unless you click an external link immediately to verify."
        ),
        "advice": (
            "EPFO never sends SMS or WhatsApp links threatening to block your UAN or asking you to "
            "update KYC on third-party sites. Always type unifiedportal-mem.epfindia.gov.in directly."
        ),
    },
    {
        "id": "scam_otp_password",
        "category": "OTP / UAN Password / Bank PIN Theft",
        "passage": (
            "Fake EPFO officer calling or messaging on WhatsApp asking you to share your UAN password, "
            "mobile OTP, bank PIN, or personal KYC credentials to approve your PF claim or account."
        ),
        "advice": (
            "EPFO and its staff NEVER ask for your UAN password, OTP, or bank PIN over phone, SMS, "
            "or WhatsApp. Never read out an OTP to any caller."
        ),
    },
    {
        "id": "scam_release_fee",
        "category": "Fake PF Release Agent / Commission Scam",
        "passage": (
            "Agent or consultant claiming your PF withdrawal or transfer is stuck and demanding a "
            "processing fee, commission, service charge, or deposit to release PF money faster."
        ),
        "advice": (
            "All official EPFO claim, KYC, and transfer services are 100% free. Nobody can charge "
            "a fee or redirect your PF payout away from your seeded bank account."
        ),
    },
    {
        "id": "scam_apk_remote",
        "category": "Malicious APK / Screen-Sharing App Fraud",
        "passage": (
            "Message instructing you to download an APK file or install a remote-access screen-sharing "
            "app like AnyDesk or TeamViewer to activate an EPFO 3.0 ATM card, UPI withdrawal, or claim."
        ),
        "advice": (
            "Never install APK files sent over WhatsApp or grant remote screen access. Only use "
            "official .gov.in portals or the verified UMANG / BHIM apps from official app stores."
        ),
    },
    {
        "id": "scam_pension_otp",
        "category": "Fake Pension Restart / Higher Pension Scam",
        "passage": (
            "Caller or message claiming your EPS monthly pension has stopped and asking for an OTP, "
            "bank details, or payment to restart pension or unlock a higher pension payout."
        ),
        "advice": (
            "EPS pension continues via official Digital Life Certificate (Jeevan Pramaan), never via "
            "sharing an OTP or paying an agent."
        ),
    },
    {
        "id": "scam_lookalike_portal",
        "category": "Look-Alike Website / Unofficial WhatsApp Helpdesk",
        "passage": (
            "Unofficial website, shortened link, or WhatsApp contact claiming to be the EPFO helpline "
            "asking you to enter UAN login password or pay money to activate your PF account."
        ),
        "advice": (
            "Only trust domains ending in epfindia.gov.in, epfo.gov.in, epfigms.gov.in, or umang.gov.in. "
            "Verify helpline numbers strictly on official EPFO pages."
        ),
    },
]

SCAM_DEMO_SAMPLES: List[Tuple[str, str]] = [
    (
        "Hindi (Fake KYC Block)",
        "तुरंत सावधान! आपका EPFO UAN खाता 24 घंटे में ब्लॉक हो जाएगा। KYC अपडेट करने के लिए इस लिंक पर क्लिक करें: http://epfo-kyc-verify.xyz/uan और OTP बताएं।",
    ),
    (
        "Hinglish (PF Release Fee)",
        "Sir aapka PF withdrawal claim stuck hai, Rs 1500 processing fee UPI karo aur AnyDesk install karo 10 minute mein paisa release karwa denge.",
    ),
    (
        "Tamil (EPFO 3.0 APK Scam)",
        "உங்கள் EPFO 3.0 ATM கார்டு மற்றும் UPI PF withdrawal ஆக்டிவேட் செய்ய epfo-card-update.apk இன்ஸ்டால் செய்து UAN password மற்றும் OTP பகிரவும்.",
    ),
    (
        "Marathi (Pension OTP Call)",
        "तुमची EPS पेन्शन बंद झाली आहे, ती पुन्हा सुरू करण्यासाठी कृपया तुमचा UAN पासवर्ड आणि मोबाईल OTP तात्काळ शेअर करा.",
    ),
]

_SCAM_CACHE: Optional[Tuple[np.ndarray, List[str]]] = None


def _load_scam_bank(dim: int = EMBED_DIM) -> Tuple[np.ndarray, List[str]]:
    global _SCAM_CACHE
    if _SCAM_CACHE is not None and _SCAM_CACHE[0].shape[1] == dim:
        return _SCAM_CACHE

    if not SCAM_BANK_PATH.exists():
        return np.zeros((0, dim), dtype=np.float32), []

    npz = np.load(SCAM_BANK_PATH, allow_pickle=False)
    vecs = _slice_and_normalize(npz["vectors"].astype(np.float32), dim)
    ids = [str(x) for x in npz["scam_ids"].tolist()]
    _SCAM_CACHE = (vecs, ids)
    return vecs, ids


def _extract_suspicious_urls(text: str) -> List[str]:
    bad_urls: List[str] = []
    for match in URL_REGEX.findall(text):
        cleaned = match.rstrip(".,;:!?)")
        lower = cleaned.lower()
        host = re.sub(r"^https?://", "", lower).split("/")[0]
        is_official = any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS)
        if not is_official or SHORTENER_OR_APK_REGEX.search(lower):
            bad_urls.append(cleaned)
    if SHORTENER_OR_APK_REGEX.search(text) and not bad_urls:
        bad_urls.append("Suspicious shortened link / .apk file reference")
    return bad_urls


def analyze_query(
    raw_query: str,
    query_vec: np.ndarray,
    faq_top1_score: float = 0.0,
    dim: int = EMBED_DIM,
) -> Dict[str, Any]:
    """
    Zero-shot multilingual EPFO scam & phishing detector using ONLY Param 2 embeddings
    plus deterministic URL/red-flag verification.
    """
    suspicious_urls = _extract_suspicious_urls(raw_query)
    red_flags = [label for label, pat in RED_FLAG_PATTERNS if pat.search(raw_query)]
    if suspicious_urls:
        red_flags.insert(0, f"Unofficial / risky link detected ({', '.join(suspicious_urls[:2])})")

    bank_vecs, scam_ids = _load_scam_bank(dim=dim)
    if bank_vecs.shape[0] == 0:
        return {"is_scam": False, "scam_score": 0.0, "red_flags": red_flags}

    q_norm = _slice_and_normalize(query_vec, dim)
    scores = bank_vecs @ q_norm
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    best_id = scam_ids[best_idx]
    proto = next((p for p in SCAM_PROTOTYPES if p["id"] == best_id), SCAM_PROTOTYPES[0])

    # Guard against false positives on normal EPFO questions:
    # Trigger if:
    # (a) strong semantic scam similarity AND beats/ties closest FAQ, OR
    # (b) moderate semantic scam similarity corroborated by explicit red flags / bad URLs, OR
    # (c) explicit non-.gov.in link / .apk + non-trivial scam similarity.
    is_scam = (
        (best_score >= 0.76 and best_score >= (faq_top1_score - 0.01))
        or (best_score >= 0.68 and len(red_flags) >= 1)
        or (bool(suspicious_urls) and best_score >= 0.58)
        or (len(red_flags) >= 2 and best_score >= 0.58)
    )

    return {
        "is_scam": bool(is_scam),
        "scam_score": round(best_score, 4),
        "matched_id": best_id,
        "category": proto["category"],
        "advice": proto["advice"],
        "red_flags": red_flags,
        "suspicious_urls": suspicious_urls,
        "official_channels": {
            "EPFO Helpdesk": "14470",
            "National Cyber Crime Helpline": "1930",
            "Cyber Crime Portal": "https://cybercrime.gov.in/",
            "EPFiGMS Grievance": "https://epfigms.gov.in/",
            "Official Member Portal": "https://unifiedportal-mem.epfindia.gov.in/",
        },
    }
NATIVE_SAFETY_BANNERS = {
    "Devanagari": "सावधान! संदिग्ध EPFO धोखाधड़ी संदेश। कभी भी OTP, UAN पासवर्ड, या बैंक PIN साझा न करें और कोई APK या अनजान लिंक न खोलें। आधिकारिक मदद: 14470 | साइबर फ्रॉड हेल्पलाइन: 1930",
    "Tamil": "எச்சரிக்கை! போலி EPFO மோசடி செய்தி. OTP, UAN கடவுச்சொல், அல்லது வங்கி PIN-ஐ பகிர வேண்டாம்; APK அல்லது அறியாத இணைப்புகளைத் திறக்க வேண்டாம். அதிகாரப்பூர்வ உதவி: 14470 | சைபர் புகார்: 1930",
    "Telugu": "హెచ్చరిక! నకిలీ EPFO మోసం సందేశం. ఎప్పుడూ OTP, UAN పాస్‌వర్డ్ లేదా బ్యాంక్ PIN పంచుకోవద్దు; APK లేదా తెలియని లింక్‌లను క్లిక్ చేయవద్దు. అధికారిక హెల్ప్‌లైన్: 14470 | సైబర్ క్రైమ్: 1930",
    "Bengali": "সতর্কতা! সম্ভাব্য ভুয়ো EPFO প্রতারণা বার্তা। কখনোই OTP, UAN পাসওয়ার্ড বা ব্যাংক PIN শেয়ার করবেন না এবং অজানা লিংক বা APK খুলবেন না। অফিসিয়াল হেল্পলাইন: 14470 | সাইবার ফ্রড: 1930",
    "Gujarati": "સાવધાન! શંકાસ્પદ EPFO છેતરપિંડી સંદેશ. ક્યારેય OTP, UAN પાસવર્ડ કે બેંક PIN શેર ન કરો અને અજાણી લિંક કે APK ન ખોલો. સત્તાવાર હેલ્પલાઇન: 14470 | સાયબર ક્રાઇમ: 1930",
    "Odia": "ସତର୍କତା! ସନ୍ଦେହଜନକ EPFO ଠକେଇ ବାର୍ତ୍ତା। କେବେବି OTP, UAN ପାସୱାର୍ଡ କିମ୍ବା ବ୍ୟାଙ୍କ PIN ସେୟାର କରନ୍ତୁ ନାହିଁ ଏବଂ ଅଜଣା ଲିଙ୍କ୍ କିମ୍ବା APK ଖୋଲନ୍ତୁ ନାହିଁ। ସରକାରୀ ହେଲ୍ପଲାଇନ: 14470 | ସାଇବର ଠକେଇ: 1930",
    "Kannada": "ಎಚ್ಚರಿಕೆ! ನಕಲಿ EPFO ವಂಚನೆ ಸಂದೇಶ. ಎಂದಿಗೂ OTP, UAN ಪಾಸ್‌ವರ್ಡ್ ಅಥವಾ ಬ್ಯಾಂಕ್ PIN ಹಂಚಿಕೊಳ್ಳಬೇಡಿ; ಅಪರಿಚಿತ ಲಿಂಕ್ ಅಥವಾ APK ತೆರೆಯಬೇಡಿ. ಅಧಿಕೃತ ಸಹಾಯವಾಣಿ: 14470 | ಸೈಬರ್ ಕ್ರೈಮ್: 1930",
    "Malayalam": "ജാഗ്രത! വ്യാജ EPFO തട്ടിപ്പ് സന്ദേശം. ഒരിക്കലും OTP, UAN പാസ്‌വേഡ്, ബാങ്ക് PIN എന്നിവ പങ്കിടരുത്; അപരിചിതമായ ലിങ്കുകളോ APK ഫയലുകളോ തുറക്കരുത്. ഔദ്യോഗിക ഹെൽപ്പ്‌ലൈൻ: 14470 | സൈബർ ക്രൈം: 1930",
    "Gurmukhi": "ਸਾਵਧਾਨ! ਸ਼ੱਕੀ EPFO ਧੋਖਾਧੜੀ ਸੁਨੇਹਾ। ਕਦੇ ਵੀ OTP, UAN ਪਾਸਵਰਡ ਜਾਂ ਬੈਂਕ PIN ਸਾਂਝਾ ਨਾ ਕਰੋ ਅਤੇ ਅਣਜਾਣ ਲਿੰਕ ਜਾਂ APK ਨਾ ਖੋਲ੍ਹੋ। ਅਧਿਕਾਰਤ ਹੈਲਪਲਾਈਨ: 14470 | ਸਾਈਬਰ ਕਰਾਈਮ: 1930",
    "Perso-Arabic (Urdu/Kashmiri/Sindhi)": "خبردار! مشتبہ EPFO فراڈ پیغام۔ کبھی بھی OTP، UAN پاس ورڈ یا بینک PIN شیئر نہ کریں اور نہ ہی کسی نامعلوم لنک یا APK پر کلک کریں۔ سرکاری ہیلپ لائن: 14470 | سائبر کرائم: 1930",
}


def get_native_safety_banner(script_name: str) -> str:
    """Return a verified static safety warning in the worker's detected script (zero AI models)."""
    return NATIVE_SAFETY_BANNERS.get(script_name, "")