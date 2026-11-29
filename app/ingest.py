"""
ingest.py -> uploaded CSV/Excel files -> clean DataFrames -> SQLite (one table per file/sheet).
"""
from __future__ import annotations

import io
import re
import sqlite3
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import ISO_LIKE, SUPPORTED_EXTENSIONS

SQLITE_RESERVED = {
    "abort", "all", "alter", "and", "as", "between", "by", "case", "check", "column", "create",
    "default", "delete", "desc", "distinct", "drop", "else", "end", "except", "exists", "from",
    "group", "having", "in", "index", "insert", "into", "is", "join", "key", "like", "limit",
    "not", "null", "on", "or", "order", "primary", "references", "select", "set", "table", "then",
    "to", "union", "unique", "update", "values", "when", "where", "with",
}


# ---------------------------------------------------------------- names
def clean_identifier(name: Any, fallback: str = "col") -> str:
    """'Revenue Growth (%)' -> 'revenue_growth_pct', 'P/E Ratio' -> 'p_e_ratio'. Always a safe SQL name."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.strip().lower().replace("%", "pct")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_") or fallback
    if s[0].isdigit():
        s = f"c_{s}"
    if s in SQLITE_RESERVED:
        s = f"{s}_col"
    return s


def clean_table_name(name: Any) -> str:
    s = clean_identifier(name, "table")
    return f"{s[:-4]}_tbl" if s.endswith("_col") and s[:-4] in SQLITE_RESERVED else s


def clean_column(name: Any) -> str:
    return clean_identifier(name, "col")


def unique_names(names: List[str]) -> List[str]:
    """Make names unique ('x', 'x' -> 'x', 'x_2'), e.g. when two columns clean to the same name."""
    seen, out = set(), []
    for n in names:
        cand, i = n, 2
        while cand in seen:
            cand, i = f"{n}_{i}", i + 1
        seen.add(cand)
        out.append(cand)
    return out


# ---------------------------------------------------------------- reading files
def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc)
            if df.shape[1] == 1:  # maybe ';' or tab separated
                df2 = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
                if df2.shape[1] > 1:
                    df = df2
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise ValueError(f"Could not read CSV: {last_err}")


def read_uploaded_file(filename: str, data: bytes) -> Dict[str, pd.DataFrame]:
    """Return {table_hint: DataFrame}. CSV -> 1 table; Excel -> 1 table per sheet."""
    path = Path(filename)
    suffix, stem = path.suffix.lower(), path.stem
    if suffix in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        if len(sheets) == 1:
            return {stem: next(iter(sheets.values()))}
        return {f"{stem}_{sheet}": df for sheet, df in sheets.items()}
    if suffix in (".csv", ".tsv", ".txt"):
        return {stem: _read_csv_bytes(data)}
    raise ValueError(f"Unsupported file type '{suffix}'. Use: {', '.join(SUPPORTED_EXTENSIONS)}")


def load_uploads(files: Dict[str, bytes]) -> Dict[str, pd.DataFrame]:
    """{filename: bytes} -> {table_name: DataFrame} with unique, SQL-safe table names."""
    raw: List[tuple] = []
    for fname, data in files.items():
        raw.extend(read_uploaded_file(fname, data).items())
    names = unique_names([clean_table_name(hint) for hint, _ in raw])
    return {n: df for n, (_, df) in zip(names, raw)}


# ---------------------------------------------------------------- cleaning values
_DATE_NAME = re.compile(r"(date|time|timestamp|day|month|period)", re.I)


def _to_num(s: pd.Series) -> pd.Series:
    t = (s.astype(str).str.strip()
         .str.replace(r"^\((.*)\)$", r"-\1", regex=True)         # (123) -> -123
         .str.replace(r"[,$€£₹%\s]", "", regex=True))
    return pd.to_numeric(t, errors="coerce")


def _is_text(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
                or pd.api.types.is_bool_dtype(s))


def _coerce_column(s: pd.Series, colname: str) -> pd.Series:
    """Fix common CSV problems: '$1,234' / '12%' stored as text, and dates stored as text/datetime."""
    if pd.api.types.is_datetime64_any_dtype(s):
        has_time = (s.dropna().dt.normalize() != s.dropna()).any()
        return s.dt.strftime("%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d")
    if not _is_text(s):
        return s
    filled = s.dropna().astype(str).str.strip()
    filled = filled[filled != ""]
    if filled.empty:
        return s
    # numbers written with currency symbols / thousands separators / percent signs
    if filled.str.contains(r"[$€£₹,%]").any():
        num = _to_num(s)
        if num[filled.index].notna().mean() >= 0.95:
            return num
    # dates stored as text
    sample = filled.head(50)
    looks_like_date = sample.str.match(ISO_LIKE).mean() > 0.9 or (
        _DATE_NAME.search(colname) and sample.str.contains(r"\d").mean() > 0.9)
    if looks_like_date:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(s, errors="coerce")
        if parsed.notna().sum() >= 0.95 * len(filled):
            return _coerce_column(parsed, colname)
    return s


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names (unique, SQL-safe) and fix text-typed numbers/dates."""
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").copy()
    df.columns = unique_names([clean_column(c) if str(c).strip() else f"col_{i}"
                               for i, c in enumerate(df.columns)])
    for c in df.columns:
        df[c] = _coerce_column(df[c], c)
    return df


# ---------------------------------------------------------------- write SQLite
def build_database(frames: Dict[str, pd.DataFrame], db_path: Path) -> Dict[str, List[str]]:
    """
    Write every DataFrame to a fresh SQLite file (one table each). Also indexes columns that appear in
    more than one table (probable join keys). Returns {table: [columns]}.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    if not frames:
        raise ValueError("No tables to load.")
    prepared = {t: prepare_dataframe(df) for t, df in frames.items()}
    for t, df in prepared.items():
        if df.empty or df.shape[1] == 0:
            raise ValueError(f"Table '{t}' has no usable data.")
    con = sqlite3.connect(db_path)
    try:
        for t, df in prepared.items():
            df.to_sql(t, con, index=False, if_exists="replace")
        owners: Dict[str, List[str]] = {}
        for t, df in prepared.items():
            for c in df.columns:
                owners.setdefault(c, []).append(t)
        for c, tabs in owners.items():
            if len(tabs) > 1:
                for t in tabs:
                    con.execute(f'CREATE INDEX IF NOT EXISTS "ix_{t}_{c}" ON "{t}"("{c}")')
        con.commit()
    finally:
        con.close()
    return {t: list(df.columns) for t, df in prepared.items()}