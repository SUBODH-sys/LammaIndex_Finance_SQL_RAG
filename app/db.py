"""
db.py -> read-only SQLite access, table listing/preview, and the auto-generated data dictionary.
"""
from __future__ import annotations

import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from llama_index.core import SQLDatabase

from config import ISO_LIKE, MAX_CONTEXT_CHARS, QUERY_TIMEOUT_S


# ---------------------------------------------------------------- read-only access
def _ro_uri(db_path: Path) -> str:
    return "file:" + urllib.parse.quote(Path(db_path).resolve().as_posix(), safe="/:") + "?mode=ro"


def ro_connect(db_path: Path, timeout_s: float = QUERY_TIMEOUT_S) -> sqlite3.Connection:
    """Read-only SQLite connection with a time limit: the LLM can never modify data or hang the app."""
    con = sqlite3.connect(_ro_uri(db_path), uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    deadline = time.time() + timeout_s
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 100_000)
    return con


def get_readonly_engine(db_path: Path):
    return create_engine("sqlite://", creator=lambda: ro_connect(db_path), poolclass=NullPool)


def list_tables(db_path: Path) -> List[str]:
    con = ro_connect(db_path)
    try:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        con.close()


def get_sql_database(db_path: Path) -> SQLDatabase:
    eng = get_readonly_engine(db_path)
    return SQLDatabase(eng, include_tables=list_tables(db_path))


def get_columns(db_path: Path) -> Dict[str, List[str]]:
    """{table: [column names]}"""
    con = ro_connect(db_path)
    try:
        return {t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')] for t in list_tables(db_path)}
    finally:
        con.close()


def table_preview(db_path: Path, table: str, n: int = 10) -> pd.DataFrame:
    con = ro_connect(db_path)
    try:
        return pd.read_sql_query(f'SELECT * FROM "{table}" LIMIT {int(n)}', con)
    finally:
        con.close()


# ---------------------------------------------------------------- data dictionary
def profile_database(db_path: Path, max_distinct: int = 51) -> Dict[str, Dict[str, Any]]:
    """Per table: row count and per column: type, nulls, distinct count, min/max, distinct values/examples."""
    con = ro_connect(db_path, timeout_s=60)
    prof: Dict[str, Dict[str, Any]] = {}
    try:
        for t in list_tables(db_path):
            n_rows = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = []
            for r in con.execute(f'PRAGMA table_info("{t}")').fetchall():
                name, ctype = r[1], (r[2] or "").upper()
                info = {"name": name, "type": ctype or "TEXT", "nulls": 0, "distinct": 0,
                        "min": None, "max": None, "values": [], "examples": []}
                try:
                    nn, nd, lo, hi = con.execute(
                        f'SELECT SUM("{name}" IS NULL), COUNT(DISTINCT "{name}"), MIN("{name}"), MAX("{name}") '
                        f'FROM "{t}"').fetchone()
                    info.update(nulls=nn or 0, distinct=nd, min=lo, max=hi)
                    lim = max_distinct if nd <= max_distinct else 5
                    vals = [v[0] for v in con.execute(
                        f'SELECT DISTINCT "{name}" FROM "{t}" WHERE "{name}" IS NOT NULL ORDER BY 1 LIMIT {lim}')]
                    info["values" if nd <= max_distinct else "examples"] = vals
                except sqlite3.Error:
                    pass
                cols.append(info)
            prof[t] = {"rows": n_rows, "columns": cols}
    finally:
        con.close()
    return prof


def _fmt(v: Any, maxlen: int = 40) -> str:
    s = f"{v:.6g}" if isinstance(v, float) else str(v)
    return s if len(s) <= maxlen else s[: maxlen - 1] + "…"


def _render_context(prof: Dict[str, Dict[str, Any]], list_limit: int, notes: str) -> str:
    lines = ["DATA DICTIONARY (auto-generated from the uploaded data)"]
    owners: Dict[str, List[str]] = {}
    for t, p in prof.items():
        lines.append(f"Table `{t}` ({p['rows']} rows)")
        for c in p["columns"]:
            owners.setdefault(c["name"], []).append(t)
            numeric = c["type"] in ("INTEGER", "REAL", "NUMERIC", "FLOAT", "DOUBLE", "INT")
            if c["distinct"] == 0:
                desc = "all values empty"
            elif numeric:
                desc = f"range {_fmt(c['min'])} to {_fmt(c['max'])}"
                if c["distinct"] <= 10 and c["type"] in ("INTEGER", "INT"):
                    desc += "; values: " + ", ".join(_fmt(v) for v in c["values"])
            elif (isinstance(c["min"], str) and ISO_LIKE.match(c["min"])
                  and isinstance(c["max"], str) and ISO_LIKE.match(c["max"])):
                desc = f"dates from {c['min']} to {c['max']}"
            elif c["values"] and c["distinct"] <= list_limit:
                desc = f"{c['distinct']} distinct: " + "; ".join(f"'{_fmt(v)}'" for v in c["values"])
            else:
                ex = c["values"][:5] or c["examples"]
                desc = f"{c['distinct']} distinct, e.g. " + "; ".join(f"'{_fmt(v)}'" for v in ex)
            if c["nulls"]:
                desc += f"; {c['nulls']} NULLs"
            lines.append(f"  - {c['name']} ({c['type']}): {desc}")
    shared = {c: tabs for c, tabs in owners.items() if len(tabs) > 1}
    if shared:
        lines.append(
            "Columns present in several tables (likely join keys): "
            + "; ".join(f"{c} ({', '.join(tabs)})" for c, tabs in shared.items())
            + ". When joining, join on ALL key columns that identify a row (e.g. an id AND a year/date), "
              "and always qualify shared column names with the table name."
        )
    if notes.strip():
        lines.append("NOTES FROM THE USER (trust these):\n" + notes.strip()[:2500])
    return "\n".join(lines) + "\n"


def build_schema_context(db_path: Path, notes: str = "", max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    Data dictionary added to the text-to-SQL prompt. Fully automatic, so it works for any upload.
    If it gets too long (many columns), value lists are shortened step by step to protect token limits.
    """
    prof = profile_database(db_path)
    text = ""
    for limit in (50, 20, 10, 5, 0):
        text = _render_context(prof, limit, notes)
        if len(text) <= max_chars:
            return text
    return text[:max_chars]