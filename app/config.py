"""
config.py -> constants shared by every module. No imports from the rest of the project.
"""
import os
import re
from pathlib import Path

SQL_MODEL = "openai/gpt-oss-120b"    # writes SQL
TEXT_MODEL = "openai/gpt-oss-20b"    # writes the English answer (+ rewrites follow-ups, chart spec)

WORK_DIR = Path(os.getenv("WORK_DIR", "."))
DEFAULT_CACHE_PATH = WORK_DIR / "llm_cache.db"

QUERY_TIMEOUT_S = 20          # kill runaway SQL (e.g. accidental cross joins)
MAX_RESULT_ROWS = 5000
MAX_CONTEXT_CHARS = 9000      # cap on the data dictionary so prompts stay inside Groq token limits

SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls")

# Used by both ingest.py (date detection) and db.py (data dictionary)
ISO_LIKE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")

EXAMPLE_NOTES = (
    "Money columns (total_revenue, net_income, market_cap_usd_m ...) are in USD Billions.\n"
    "Columns ending in _pct are percentages (12.5 means 12.5%).\n"
    "p_e_ratio is NULL when earnings are negative.\n"
    "Join financials and stock_market on ticker AND year."
)