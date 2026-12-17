import os
import re
from pathlib import Path
from dotenv import load_dotenv

# --- Project Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RAW_DIR = BASE_DIR / "raw_scrapes"

FAQS_PATH = DATA_DIR / "faqs.json"
INDEX_PATH = DATA_DIR / "index.npz"
DEMO_CACHE_PATH = DATA_DIR / "demo_cache.json"
DB_PATH = DATA_DIR / "pf_saathi.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --- Param 2 API Settings (Single Allowed AI Model) ---
PARAM2_API_URL = os.getenv(
    "PARAM2_API_URL", "https://api-3cf4b59f.bharatgen.com/v1/embeddings"
).strip()
PARAM2_API_KEY = os.getenv("PARAM2_API_KEY", "").strip()
PARAM2_MODEL = os.getenv("PARAM2_MODEL", "param2-embedding").strip()

EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))
API_TIMEOUT_SEC = 20
MAX_WORKERS = 6

# Single-line asymmetric retrieval instruction added ONLY to user queries
QUERY_INSTRUCTION = "Retrieve text based on user query."

# --- Corpus-Only CSLS Hubness Correction (zero extra models, zero query leakage) ---
HUB_PENALTY_ALPHA = 0.5
HUB_TOP_K = 10

# --- 3-Zone Matching Thresholds (overridden by Dev-calibrated results/eval_report.json) ---
TAU_HIGH = 0.78
TAU_LOW = 0.72
DISAMBIG_MARGIN = 0.02
CLUSTER_SIM_THRESHOLD = 0.74

# --- Pre-Embedding PII Redaction Patterns ---
PII_PATTERNS = [
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[REDACTED_ID]"),
    (re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE), "[REDACTED_PAN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[REDACTED_EMAIL]"),
]