"""
charts.py -> chart detection, rule-based / LLM chart specs and Plotly figure building.
Works for any DataFrame; has no dependency on the rest of the project.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px

CHART_REGEX = re.compile(
    r"\b(chart|plot|graph|visuali[sz]e|visuali[sz]ation|histogram|pie|scatter)\b"
    r"|\b(line|bar|area|box)\s*(chart|graph|plot)\b", re.I)
CHART_TYPES = ["line", "bar", "scatter", "pie", "area", "histogram", "box"]
TIME_NAME = re.compile(r"(^|_)(year|yr|fy|date|month|quarter|period|time|day|week)($|_)", re.I)

CHART_SPEC_INSTRUCTIONS = (
    "You are a data-visualisation assistant. Choose the best chart for the data below.\n"
    "Respond with ONLY one JSON object, no markdown, in this shape:\n"
    '{"chart_type": "line|bar|scatter|pie|area|histogram|box", "x": "<column>", '
    '"y": "<column>" or ["<column>", "<column>"] or null, "color": "<column>" or null, "title": "<short title>"}\n'
    "Rules: use exact column names. line/area for trends over time; bar for comparing categories; "
    "pie only for shares with at most 10 slices; scatter for the relationship between two numeric columns; "
    "histogram for the distribution of one numeric column (y = null). "
    "If the user named a chart type, use it. If several entities appear in one column, use it as color.\n"
)


def wants_chart(text: str) -> bool:
    return bool(CHART_REGEX.search(text or ""))


def _time_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) or TIME_NAME.search(str(c)):
            return c
    return None


def _title(hint: str) -> str:
    t = re.sub(r"^\s*(please\s+)?(plot|show( me)?|chart|graph|draw|visuali[sz]e|give me|create)\s+", "", hint, flags=re.I)
    return (t[:1].upper() + t[1:])[:90]


def _fallback_spec(df: pd.DataFrame, hint: str = "") -> Dict[str, Any]:
    """Rule-based chart choice (0 LLM calls). Also the fallback when an LLM spec is invalid."""
    tcol = _time_col(df)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != tcol]
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c != tcol]
    ctype = next((t for t in CHART_TYPES if re.search(rf"\b{t}\b", hint, re.I)), None)
    title = _title(hint)
    if ctype == "pie" and cat and num:
        return {"chart_type": "pie", "x": cat[0], "y": num[0], "color": None, "title": title}
    if ctype == "histogram" and (num or tcol):
        return {"chart_type": "histogram", "x": (num or [tcol])[0], "y": None, "color": None, "title": title}
    if tcol and num:
        color = cat[0] if cat and df[cat[0]].nunique() > 1 else None
        return {"chart_type": ctype or "line", "x": tcol, "y": num if not color else num[0],
                "color": color, "title": title}
    if cat and num:
        return {"chart_type": ctype or "bar", "x": cat[0], "y": num[0], "color": None, "title": title}
    if len(num) >= 2:
        return {"chart_type": ctype or "scatter", "x": num[0], "y": num[1], "color": None, "title": title}
    return {"chart_type": "histogram", "x": df.columns[0], "y": None, "color": None, "title": title}


def _valid_spec(spec: Any, df: pd.DataFrame) -> bool:
    if not isinstance(spec, dict) or spec.get("chart_type") not in CHART_TYPES or spec.get("x") is None:
        return False
    ys = spec.get("y")
    ys = [] if ys is None else (ys if isinstance(ys, list) else [ys])
    cols = [spec.get("x")] + ys + ([spec["color"]] if spec.get("color") else [])
    if not all(c in df.columns for c in cols):
        return False
    if spec["chart_type"] != "histogram" and not ys:
        return False
    return all(pd.api.types.is_numeric_dtype(df[y]) for y in ys)


def get_chart_spec(llm, df: pd.DataFrame, question: str, use_llm: bool = False) -> Dict[str, Any]:
    """Default: rule-based (free). use_llm=True asks the LLM to choose (+1 call), validated, with fallback."""
    if not use_llm or llm is None:
        return _fallback_spec(df, question)
    prompt = (f"{CHART_SPEC_INSTRUCTIONS}\nUser request: {question}\n"
              f"Columns: {list(df.columns)}\nRows: {len(df)}\nSample:\n{df.head(8).to_string(index=False)}\n\nJSON:")
    try:
        text = llm.complete(prompt).text
        spec = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        if _valid_spec(spec, df):
            return spec
    except Exception:  # noqa: BLE001
        pass
    return _fallback_spec(df, question)


def build_figure(df: pd.DataFrame, spec: Dict[str, Any]):
    """Turn a DataFrame + chart spec into a Plotly figure."""
    df = df.copy()
    ctype, x, y, color = spec["chart_type"], spec["x"], spec.get("y"), spec.get("color")
    title = spec.get("title") or ""
    if isinstance(y, list) and len(y) == 1:
        y = y[0]
    if isinstance(y, list):
        color = None  # px cannot combine a list of y columns with a color column
    if x in df.columns and (pd.api.types.is_datetime64_any_dtype(df[x]) or TIME_NAME.search(str(x))):
        df = df.sort_values([c for c in [x, color] if c in df.columns])
        if pd.api.types.is_numeric_dtype(df[x]):
            df[x] = df[x].astype(str)          # years as categories (no 2021.5 ticks)
    common = dict(title=title, template="plotly_white")
    if ctype == "line":
        fig = px.line(df, x=x, y=y, color=color, markers=True, **common)
    elif ctype == "area":
        fig = px.area(df, x=x, y=y, color=color, **common)
    elif ctype == "bar":
        fig = px.bar(df, x=x, y=y, color=color, barmode="group", **common)
    elif ctype == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, hover_data=list(df.columns), **common)
    elif ctype == "box":
        fig = px.box(df, x=x, y=y, color=color, **common)
    elif ctype == "pie":
        fig = px.pie(df, names=x, values=y, **common)
    else:
        fig = px.histogram(df, x=x, color=color, **common)
    fig.update_layout(legend_title_text="", margin=dict(l=20, r=20, t=60, b=20))
    return fig