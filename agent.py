"""LangGraph agent: Orchestrator -> (Programmer <-> Executor <-> Inspector | Stats | ML) -> Explainer."""
import contextlib
import io
import re
import sqlite3
from typing import Any, Optional, TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
from langgraph.graph import END, StateGraph

import tools

MODEL = "qwen2.5:7b"      # any model you have pulled in Ollama, e.g. "llama3.1:8b"
MAX_RETRIES = 3
ROUTES = ["sql", "stats", "predict", "python"]


def llm(prompt: str, system: str = "You are a precise data analyst.") -> str:
    r = ollama.chat(model=MODEL,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": prompt}],
                    options={"temperature": 0})
    return r["message"]["content"]


class State(TypedDict, total=False):
    question: str
    df: Any
    schema: str
    target: Optional[str]
    route: str
    code: str
    output: str
    figure: Any
    table: Any
    error: Optional[str]
    retries: int
    answer: str
    trace: list


def schema_text(df: pd.DataFrame) -> str:
    lines = []
    for c in df.columns:
        col = df[c]
        if not pd.api.types.is_numeric_dtype(col) and col.nunique() <= 10:
            vals = col.value_counts().to_dict()
            lines.append(f"- {c} (text, categories with row counts: {vals})")
        else:
            lines.append(f"- {c} ({col.dtype}); e.g. {col.dropna().unique()[:4].tolist()}")
    return f"{len(df)} rows, columns:\n" + "\n".join(lines)


def _log(s, msg):
    s.setdefault("trace", []).append(msg)


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:python|sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


# ------------------------------------------------------------------- nodes
def route_node(s: State):
    q = s["question"].lower()
    prompt = f"""Classify the user's question about a campus placement dataset into ONE label:
- sql: simple filtering/aggregation/counting/grouping (averages, counts, top-N)
- stats: asks whether a factor influences/affects/is related to placement (hypothesis test)
- predict: asks to train a model, predict placement/salary, or which features matter most
- python: needs a chart/plot or a custom calculation

Question: {s['question']}
Reply with only the label."""
    reply = llm(prompt).strip().lower()
    route = next((r for r in ROUTES if r in reply), None)
    if route is None:  # keyword fallback if the small model rambles
        if re.search(r"plot|chart|graph|histogram|visuali", q): route = "python"
        elif re.search(r"predict|model|train|important", q): route = "predict"
        elif re.search(r"influenc|affect|relat|correl|signific|impact", q): route = "stats"
        else: route = "sql"
    _log(s, f"Orchestrator chose: {route}")
    return {"route": route, "retries": 0, "error": None, "trace": s.get("trace", [])}


def stats_node(s: State):
    df, tgt = s["df"], s["target"]
    if not tgt:
        return {"error": "Could not detect a placement-status column."}
    cols = [c for c in df.columns if c != tgt]
    pick = llm(f"Columns: {cols}\nQuestion: {s['question']}\n"
               "Which ONE column is the factor the question asks about? "
               "Reply with the exact column name, or NONE.").strip().strip("`'\" ")
    if pick in cols:
        res = tools.association(df, pick, tgt)
        out = tools.format_association(res)
        _log(s, f"Stats tool: {res['test']} on '{pick}'")
        return {"output": out, "error": None}
    table = tools.screen_all(df, tgt)
    _log(s, "Stats tool: screened all features")
    return {"output": "Association of every feature with placement (ranked by p-value):\n"
                      + table.round(4).to_string(index=False), "table": table, "error": None}


def predict_node(s: State):
    df, tgt = s["df"], s["target"]
    task = "salary" if re.search(r"salary|ctc|package", s["question"].lower()) else "placement"
    try:
        res = tools.train_model(df, tgt, task)
    except Exception as e:
        return {"error": str(e)}
    _log(s, f"ML tool: trained {task} model")
    return {"output": tools.format_model(res), "table": res["importance"], "error": None}


def programmer_node(s: State):
    if s["route"] == "sql":
        prompt = f"""Write ONE SQLite SELECT query answering the question.
Table name: placement
{s['schema']}
Rules: use exact column names (case-sensitive); only SELECT; no explanations.
- To count rows per category, use GROUP BY the category column (e.g. SELECT status, COUNT(*) AS n FROM placement GROUP BY status).
- COUNT(col) counts all non-null rows, NOT rows matching a condition. To count a condition use SUM(col = 'X') or COUNT(*) with WHERE.
- Category values are exactly as listed in the schema; counts can never exceed the row total.
Question: {s['question']}
Return only the SQL in a ```sql block."""
    else:
        prompt = f"""Write Python (pandas/numpy/matplotlib) answering the question.
A DataFrame named `df` is already loaded. `pd`, `np`, `plt` are already imported.
{s['schema']}
Rules: use exact column names; do NOT import anything or read files; print() the final
numbers/tables; for charts use plt (add title and axis labels); count categories with df[col].value_counts() or groupby; no explanations.
- For a numeric column (percentages, scores, salary) NEVER print value_counts(); print
  df.groupby('<status column>')['<col>'].describe() instead.
- For histograms use plt.hist(..., bins=15) on the data itself (do not hard-code a 0-100 range); do not call plt.show().
Question: {s['question']}
Return only the code in a ```python block."""
    code = _strip_fences(llm(prompt))
    _log(s, f"Programmer wrote {s['route']} code")
    return {"code": code}


def _sanity(res: pd.DataFrame, n: int):
    """Catch results that run fine but are logically impossible."""
    cnt = [c for c in res.columns if pd.api.types.is_integer_dtype(res[c])
           and re.search(r"count|^n$|cnt|total|num|placed|student", c, re.I)]
    for c in cnt:
        if res[c].sum() > n:
            raise ValueError(f"Column '{c}' sums to {int(res[c].sum())}, more than the {n} rows in the data. "
                             "Counts per category must add up to at most the row total; use GROUP BY.")
    if len(res) == 1:
        low = {c.lower(): c for c in res.columns}
        for c in low:
            m = re.match(r"(not|non|un)_?(.+)", c)
            if m and m.group(2) in low and res[[low[c], low[m.group(2)]]].iloc[0].sum() > n:
                raise ValueError(f"'{c}' and '{m.group(2)}' together exceed the {n} rows in the data; "
                                 "the two counts should add up to the row total. Use GROUP BY.")


# Drop harmless imports of the libraries we already provide (pd, np, plt)
_SAFE_IMPORT = re.compile(
    r"^[ \t]*(?:import\s+(pandas|numpy|matplotlib\.pyplot|matplotlib)(?:\s+as\s+(\w+))?"
    r"|from\s+matplotlib\s+import\s+pyplot(?:\s+as\s+(\w+))?)[ \t]*$", re.M)


def _strip_safe_imports(code: str, env: dict):
    mods = {"pandas": pd, "numpy": np, "matplotlib.pyplot": plt, "matplotlib": matplotlib}
    def repl(m):
        if m.group(1):
            env[m.group(2) or m.group(1).split(".")[0]] = mods[m.group(1)]
        else:
            env[m.group(3) or "pyplot"] = plt
        return ""
    return _SAFE_IMPORT.sub(repl, code)


BLOCKED = re.compile(r"(\bimport\b|__\w+__|\bopen\s*\(|\beval\s*\(|\bexec\s*\(|\bos\.|\bsys\.|subprocess|\bshutil)")


def executor_node(s: State):
    df, code = s["df"], s["code"]
    try:
        if s["route"] == "sql":
            if not re.match(r"^\s*(select|with)\b", code, re.I) or \
               re.search(r"\b(drop|delete|update|insert|alter|attach|pragma)\b", code, re.I):
                raise PermissionError("Only read-only SELECT queries are allowed.")
            con = sqlite3.connect(":memory:")
            df.to_sql("placement", con, index=False)
            res = pd.read_sql_query(code, con).head(100)
            con.close()
            _sanity(res, len(df))
            _log(s, "Executor: SQL ran OK")
            return {"output": res.to_string(index=False), "table": res, "error": None}
        env = {"df": df.copy(), "pd": pd, "np": np, "plt": plt}
        code = _strip_safe_imports(code, env)
        if BLOCKED.search(code):
            raise PermissionError("Blocked: only pandas, numpy and matplotlib are available and they are "
                                  "already imported as pd, np, plt. Remove the import / file / system call.")
        plt.close("all")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<generated>", "exec"), env)
        fig = plt.gcf() if plt.get_fignums() else None
        _log(s, "Executor: Python ran OK")
        return {"output": buf.getvalue().strip() or "(code ran, nothing printed)",
                "figure": fig, "error": None}
    except Exception as e:
        _log(s, f"Executor error: {type(e).__name__}: {e}")
        return {"error": f"{type(e).__name__}: {e}"}


def inspector_node(s: State):
    lang = "SQLite SQL" if s["route"] == "sql" else "Python"
    prompt = f"""The following {lang} failed.
Dataset info:
{s['schema']}

Code:
{s['code']}

Error:
{s['error']}

Note: `df`, `pd`, `np`, `plt` are already available; never write import statements.
Diagnose the cause (e.g. wrong column name/case, wrong dtype) and return the FULL corrected
code only, in a code block."""
    fixed = _strip_fences(llm(prompt))
    n = s.get("retries", 0) + 1
    _log(s, f"Inspector fix attempt {n}")
    return {"code": fixed, "retries": n}


def _grounding(s: State) -> str:
    """Exact per-group summary stats for numeric columns the question/code refers to,
    so the explainer never has to guess from truncated raw output."""
    df, tgt = s["df"], s.get("target")
    if not tgt or tgt not in df.columns:
        return ""
    text = (s["question"] + " " + s.get("code", "")).lower()
    cols = [c for c in df.columns if c != tgt and pd.api.types.is_numeric_dtype(df[c])
            and re.search(rf"\b{re.escape(c.lower())}\b", text)]
    if not cols:
        return ""
    parts = [f"Exact summary of '{c}' by {tgt}:\n"
             + df.groupby(tgt)[c].describe().round(2).to_string() for c in cols[:3]]
    return "\n\n".join(parts)


def explain_node(s: State):
    if s.get("error"):
        return {"answer": f"I could not compute this reliably after {s.get('retries', 0)} "
                          f"correction attempts. Last error: {s['error']}\n"
                          "Try rephrasing the question or naming the columns explicitly."}
    has_chart = s.get("figure") is not None
    causal = ("This is a statistical association: briefly remind the reader that association "
              "does not prove causation." if s["route"] in ("stats", "predict") else
              "Do not mention causation.")
    prompt = f"""Question: {s['question']}
Total rows in dataset: {len(s['df'])}

COMPUTED RESULTS (from real code run on the data):
{s.get('output', '')}

{_grounding(s) if s["route"] in ("python", "sql") else ""}

Answer in 2-5 sentences. Copy numbers exactly as shown above; never invent or recompute values.
If the results above are cut off with "..." do NOT describe patterns from the visible rows; base
comparisons only on the exact summary statistics (mean, median, min, max).
Do not guess what a chart looks like; only state what the numbers show.
{causal}
{"A chart was drawn from this data." if has_chart else "No chart was drawn; do not mention charts."}"""
    return {"answer": llm(prompt)}


# ------------------------------------------------------------------- graph
def _after_route(s):  return {"stats": "stats", "predict": "predict"}.get(s["route"], "programmer")
def _after_exec(s):   return "inspector" if s.get("error") and s.get("retries", 0) < MAX_RETRIES else "explain"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("route", route_node), ("stats", stats_node), ("predict", predict_node),
                     ("programmer", programmer_node), ("executor", executor_node),
                     ("inspector", inspector_node), ("explain", explain_node)]:
        g.add_node(name, fn)
    g.set_entry_point("route")
    g.add_conditional_edges("route", _after_route)
    g.add_edge("stats", "explain")
    g.add_edge("predict", "explain")
    g.add_edge("programmer", "executor")
    g.add_conditional_edges("executor", _after_exec)
    g.add_edge("inspector", "executor")
    g.add_edge("explain", END)
    return g.compile()


GRAPH = build_graph()


def ask(df: pd.DataFrame, question: str) -> State:
    state: State = {"question": question, "df": df, "schema": schema_text(df),
                    "target": tools.find_target(df), "trace": []}
    return GRAPH.invoke(state)