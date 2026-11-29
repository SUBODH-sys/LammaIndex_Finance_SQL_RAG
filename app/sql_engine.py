"""
sql_engine.py -> text-to-SQL prompts, the LlamaIndex NLSQLTableQueryEngine, SQL execution and the
English answer writer.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

from llama_index.core import PromptTemplate
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.prompts import PromptType
from llama_index.core.query_engine import NLSQLTableQueryEngine

from config import MAX_RESULT_ROWS, QUERY_TIMEOUT_S
from db import get_sql_database, list_tables, ro_connect

# One shared, harmless embed model: the SQL engine needs no embeddings, and this stops
# LlamaIndex from asking for an OpenAI key.
_MOCK_EMBED = MockEmbedding(embed_dim=8)

TEXT_TO_SQL_TMPL = (
    "Given an input question, create a syntactically correct {dialect} query to run, "
    "then look at the results and answer.\n"
    "Rules:\n"
    "- Only use the tables and columns listed below. Never invent columns or tables.\n"
    "- Write ONE read-only SELECT statement (a WITH ... SELECT is fine).\n"
    "- When the user names an entity (a company, product, person, city ...), find the matching column in the "
    "data dictionary and match case-insensitively with LOWER(column) LIKE '%name%'.\n"
    "- Always include identifying columns (name/id and any year/date/period column) next to the metrics you "
    "return, so the result is self-explanatory and can be charted.\n"
    "- For 'top N' / 'highest' / 'lowest' questions use ORDER BY with LIMIT. For other plain lists use LIMIT 50.\n"
    "- Ratios, rates and totals that already exist as columns are precomputed; do not recompute them unless asked.\n"
    "- If the question asks for a chart, plot or graph, do not mention charts: just return the rows needed "
    "(for example a period column plus the metric columns, or a category plus an aggregated value).\n"
    "- Output the raw SQL after 'SQLQuery:' with no markdown fences and no explanation.\n\n"
    "Use this exact format, each item on its own line:\n"
    "Question: question here\n"
    "SQLQuery: SQL query to run\n"
    "SQLResult: result of the SQLQuery\n"
    "Answer: final answer here\n\n"
    "Only use the following tables:\n{schema}\n\n"
    "Question: {query_str}\n"
    "SQLQuery: "
)
TEXT_TO_SQL_PROMPT = PromptTemplate(TEXT_TO_SQL_TMPL, prompt_type=PromptType.TEXT_TO_SQL)

SYNTHESIS_TMPL = (
    "You are a data analyst. Answer the question using ONLY the SQL result below.\n"
    "Be concise (2-5 sentences). Quote numbers with their units and the year/period when present. "
    "Infer units only from column names (e.g. *_pct = percent, *_usd = US dollars, *_m = millions) or the notes; "
    "never invent units. If the result is empty, say no matching data was found. "
    "If the question asks for a chart, do not say you cannot draw one: the chart is rendered separately, "
    "so just summarise the key takeaway from the data.\n"
    "{notes_block}\n"
    "Question: {query_str}\n"
    "SQL: {sql_query}\n"
    "SQL result: {context_str}\n"
    "Answer: "
)
SYNTHESIS_PROMPT = PromptTemplate(SYNTHESIS_TMPL, prompt_type=PromptType.SQL_RESPONSE_SYNTHESIS_V2)


def build_query_engine(llm, db_path: Path, schema_context: str) -> NLSQLTableQueryEngine:
    """SQL-only engine (1 SQL-model call per question). Rebuild it whenever the tables change."""
    return NLSQLTableQueryEngine(
        sql_database=get_sql_database(db_path),
        tables=list_tables(db_path),
        llm=llm,
        embed_model=_MOCK_EMBED,
        text_to_sql_prompt=TEXT_TO_SQL_PROMPT,
        context_str_prefix=schema_context,
        synthesize_response=False,
    )


def write_answer(text_llm, question: str, sql: str, df: Optional[pd.DataFrame], notes: str = "") -> str:
    """English answer from the SQL result, produced by the small text model (no schema in the prompt)."""
    if df is None or df.empty:
        return "No matching data was found."
    shown = df.head(50)
    rows = shown.to_string(index=False)[:6000]
    if len(df) > len(shown):
        rows += f"\n(showing the first {len(shown)} of {len(df)} rows)"
    notes_block = f"Notes about the data: {notes.strip()[:1500]}\n" if notes.strip() else ""
    prompt = SYNTHESIS_PROMPT.format(query_str=question, sql_query=sql, context_str=rows, notes_block=notes_block)
    return text_llm.complete(prompt).text.strip()


def clean_sql(sql: Optional[str]) -> Optional[str]:
    if not sql:
        return None
    return re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I | re.M).strip().rstrip(";")


def run_sql_df(sql: str, db_path: Path, max_rows: int = MAX_RESULT_ROWS) -> pd.DataFrame:
    """Run the generated SQL on the read-only DB (with time + row limits) and return a DataFrame."""
    sql = clean_sql(sql)
    if not sql or not re.match(r"^\s*(select|with)\b", sql, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    con = ro_connect(db_path)
    try:
        return pd.read_sql_query(f"SELECT * FROM (\n{sql}\n) LIMIT {int(max_rows)}", con)
    except Exception as e:  # noqa: BLE001  (pandas wraps sqlite errors in DatabaseError)
        if "interrupted" in str(e).lower():
            raise TimeoutError(f"The query took longer than {QUERY_TIMEOUT_S}s and was stopped.") from e
        raise
    finally:
        con.close()