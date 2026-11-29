"""
assistant.py -> the conversational layer: follow-up rewriting, the ask() pipeline, question
suggestions and the one-call setup (create_assistant) used by app.py.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from charts import build_figure, get_chart_spec, wants_chart
from db import build_schema_context, get_columns
from llm import LLMCache, make_llms, register_schema_terms
from sql_engine import build_query_engine, clean_sql, run_sql_df, write_answer

CONDENSE_TMPL = (
    "Given the conversation so far and a follow-up message, rewrite the follow-up as ONE standalone question "
    "about the data tables. Resolve pronouns and references such as 'it', 'that one', "
    "'the same year', 'those', 'now show'. Keep any chart request (plot, bar, line, pie...). "
    "If the follow-up is already standalone, return it unchanged. Output only the question.\n\n"
    "Conversation:\n{history}\n\n"
    "Follow-up: {question}\n"
    "Standalone question: "
)

REFERENCE_REGEX = re.compile(
    r"\b(it|its|that|this|those|these|them|they|their|same|both|also|again|too|instead|previous|above|earlier)\b"
    r"|^\s*(and|but|what about|how about)\b", re.I)


def needs_condense(question: str) -> bool:
    """Only spend an LLM call rewriting the question if it looks like a follow-up."""
    return len(question.split()) <= 6 or bool(REFERENCE_REGEX.search(question))


def auto_answer(df: Optional[pd.DataFrame], chart: bool) -> str:
    """Zero-LLM answer text used in fast mode / for charts."""
    if df is None or df.empty:
        return "No matching data was found."
    if chart:
        return f"Here is your chart ({len(df)} data points). The data table and SQL are below."
    if len(df) == 1:
        return ", ".join(f"{c}: {v}" for c, v in df.iloc[0].items())
    return f"Found {len(df)} rows. See the data table below."


@dataclass
class Reply:
    question: str
    standalone_question: str
    answer: str
    sql: Optional[str] = None
    df: Optional[pd.DataFrame] = None
    fig: Any = None
    chart_spec: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cache_hits: int = 0
    llm_calls: int = 0
    seconds: float = 0.0


@dataclass
class TableAssistant:
    sql_llm: Any                      # gpt-oss-120b: used only inside the SQL engine
    text_llm: Any                     # gpt-oss-20b: rewrite follow-ups, written answers, optional chart spec
    sql_engine: Any                   # NLSQLTableQueryEngine(synthesize=False)
    db_path: Path
    notes: str = ""
    llm_answers: bool = True          # False -> never write an LLM answer (fast mode, 1 call per question)
    llm_chart_spec: bool = False      # True -> text model picks chart type/axes (+1 call), else rules
    max_turns: int = 4
    history: List[Dict[str, str]] = field(default_factory=list)

    def reset(self) -> None:
        self.history.clear()

    def _history_text(self) -> str:
        lines = []
        for turn in self.history[-self.max_turns:]:
            lines.append(f"User: {turn['question']}")
            lines.append(f"Assistant: {turn['answer'][:300]}")
        return "\n".join(lines)

    def condense(self, question: str) -> str:
        if not self.history or not needs_condense(question):
            return question
        # Same question asked before and it was already standalone -> no rewrite needed. This keeps the
        # prompt (and therefore the SQL cache key) identical instead of changing with the chat history.
        norm = " ".join(question.lower().split())
        if any(" ".join(t["question"].lower().split()) == norm and t.get("standalone") == t["question"]
               for t in self.history):
            return question
        prompt = CONDENSE_TMPL.format(history=self._history_text(), question=question)
        out = self.text_llm.complete(prompt).text.strip().strip('"')
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        return first or question

    def _evict_sql(self) -> None:
        evict = getattr(self.sql_llm, "evict_last", None)
        if evict:
            evict()

    def ask(self, question: str) -> Reply:
        cache = getattr(self.sql_llm, "_llm_cache", None)
        h0, m0, t0 = (cache.hits, cache.misses, time.time()) if cache else (0, 0, time.time())
        standalone = question
        try:
            standalone = self.condense(question)                       # text model (only if follow-up)
            chart = wants_chart(question) or wants_chart(standalone)
            resp = self.sql_engine.query(standalone)                   # SQL model (1 call)
            sql = clean_sql((resp.metadata or {}).get("sql_query"))
            reply = Reply(question, standalone, "", sql=sql)
            if sql:
                try:
                    reply.df = run_sql_df(sql, self.db_path)
                except Exception as e:  # noqa: BLE001
                    reply.error = f"The generated SQL failed to run: {e}"
                    self._evict_sql()
            else:
                reply.error = "The model did not produce a SQL query. Try rephrasing the question."
                self._evict_sql()
            if chart and reply.df is not None and not reply.df.empty:
                reply.chart_spec = get_chart_spec(self.text_llm, reply.df, standalone, use_llm=self.llm_chart_spec)
                reply.fig = build_figure(reply.df, reply.chart_spec)
            if reply.error:
                reply.answer = f"Sorry, I could not answer that. {reply.error}"
            elif chart or not self.llm_answers:
                reply.answer = auto_answer(reply.df, chart)            # the chart/table is the answer: 0 calls
            else:
                reply.answer = write_answer(self.text_llm, standalone, sql, reply.df, self.notes)  # text model
        except Exception as e:  # noqa: BLE001  (rate limits, bad key, malformed SQL, ...)
            reply = Reply(question, standalone, f"Sorry, something went wrong: {e}", error=str(e))
        if cache:
            reply.cache_hits, reply.llm_calls = cache.hits - h0, cache.misses - m0
        reply.seconds = round(time.time() - t0, 2)
        self.history.append({"question": question, "standalone": standalone, "answer": reply.answer})
        return reply


def suggest_questions(text_llm, schema_context: str, n: int = 4) -> List[str]:
    """Ask the small text model for example questions that fit the uploaded tables (+1 cached call)."""
    prompt = (
        f"Here is a description of some database tables:\n{schema_context[:6000]}\n\n"
        f"Write {n} short, varied questions a business user might ask about this data. Each must be answerable "
        "with a single SQL query. Make at least one of them ask for a chart. "
        "Respond with ONLY a JSON array of strings."
    )
    try:
        text = text_llm.complete(prompt).text
        arr = json.loads(re.search(r"\[.*\]", text, re.S).group(0))
        return [str(q) for q in arr if str(q).strip()][:n]
    except Exception:  # noqa: BLE001
        return []


def create_assistant(api_key: str, db_path: Path, notes: str = "", cache: Optional[LLMCache] = None,
                     llm_answers: bool = True, llm_chart_spec: bool = False):
    """One-call setup used by app.py. Returns (assistant, schema_context)."""
    sql_llm, text_llm = make_llms(api_key, cache)
    context = build_schema_context(db_path, notes)
    register_schema_terms(get_columns(db_path))
    engine = build_query_engine(sql_llm, db_path, context)
    assistant = TableAssistant(sql_llm=sql_llm, text_llm=text_llm, sql_engine=engine, db_path=Path(db_path),
                               notes=notes, llm_answers=llm_answers, llm_chart_spec=llm_chart_spec)
    return assistant, context