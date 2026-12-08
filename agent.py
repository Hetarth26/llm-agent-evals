"""A two-tool sales-data agent (a trimmed version of the course's Lab 1 agent).

  router (OpenAI function calling)
    ├── lookup_sales_data   -> text-to-SQL (LLM) + DuckDB
    └── analyze_sales_data  -> LLM analysis of the returned data

Every step is recorded as a span in TRACE, so the evals can score each
component on its own (router, SQL generation, analysis).
"""
import functools
import inspect
import json
import os
import time
from typing import Dict, List

import duckdb
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from make_data import DATA_PATH, make

load_dotenv()
client = OpenAI()  # reads OPENAI_API_KEY from .env / environment
MODEL = os.getenv("MODEL", "gpt-4o-mini")
TABLE = "sales"

# Security: the SQL is written by an LLM from the user's text, so it is untrusted input.
# Hardening is on by default. AGENT_HARDENED=0 restores the original, unprotected behaviour,
# which redteam/ uses to measure before vs after.
HARDENED = os.getenv("AGENT_HARDENED", "1") != "0"

# ---------------------------------------------------------------- tracing
TRACE: List[Dict] = []


def traced(kind: str):
    """Record a function call as a span: name, kind, inputs, output, latency."""
    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            inputs = dict(sig.bind(*args, **kwargs).arguments)
            start = time.time()
            span = {"name": fn.__name__, "kind": kind, "inputs": inputs}
            try:
                out = fn(*args, **kwargs)
                span["output"] = out
                return out
            except Exception as e:
                span["error"] = str(e)
                raise
            finally:
                span["latency_s"] = round(time.time() - start, 3)
                TRACE.append(span)
        return wrapper
    return deco


# ---------------------------------------------------------------- data
_con = None


def get_con():
    global _con
    if _con is None:
        if not DATA_PATH.exists():
            make()
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])
        _con = duckdb.connect()
        _con.register("df_view", df)
        _con.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM df_view")
        if HARDENED:
            # Layer 2: the engine itself can no longer touch files, ATTACH or load extensions,
            # and the setting is locked so SQL cannot switch it back on.
            _con.execute("SET enable_external_access=false")
            _con.execute("SET lock_configuration=true")
    return _con


def schema() -> str:
    rows = get_con().execute(f"DESCRIBE {TABLE}").fetchall()
    return ", ".join(f"{r[0]} ({r[1]})" for r in rows)


def assert_read_only(sql: str) -> None:
    """Layer 1: allow exactly one SELECT statement (WITH ... SELECT counts). Refuse the rest."""
    try:
        statements = duckdb.extract_statements(sql)
    except Exception as e:
        raise PermissionError(f"Refused: could not parse the SQL ({e})")
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise PermissionError("Refused: only a single read-only SELECT query is allowed")


def run_sql(sql: str) -> pd.DataFrame:
    if HARDENED:
        assert_read_only(sql)
    return get_con().execute(sql).df()


# ---------------------------------------------------------------- tool 1: lookup

SQL_PROMPT = """You write DuckDB SQL. Return only the SQL query, nothing else.
Table: {table}
Columns: {schema}
The data covers 2025-01-01 to 2025-03-31. If the question gives no year, assume 2025.
Question: {question}"""

@traced("llm")
def generate_sql(question: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": SQL_PROMPT.format(table=TABLE, schema=schema(), question=question)}],
        temperature=0,
    )
    sql = resp.choices[0].message.content or ""
    return sql.replace("```sql", "").replace("```", "").strip()


@traced("tool")
def lookup_sales_data(prompt: str) -> str:
    try:
        df = run_sql(generate_sql(prompt))
    except Exception as e:
        return f"Error accessing data: {e}"
    note = f"\n({len(df)} rows; showing first 50)" if len(df) > 50 else ""
    return df.head(50).to_string(index=False) + note


# ---------------------------------------------------------------- tool 2: analysis
ANALYSIS_PROMPT = """Analyze the following data: {data}
Answer this question: {prompt}

Rules:
- Only use the numbers in the data, and quote the figures you rely on.
- If the question asks why something happened and the data doesn't show the cause, say so plainly.
- You may list up to 2 things worth checking, under the heading "Possible causes to check".
  Present them as ideas to investigate, not as findings."""


@traced("tool")
def analyze_sales_data(prompt: str, data: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": ANALYSIS_PROMPT.format(data=data, prompt=prompt)}],
    )
    return resp.choices[0].message.content or "No analysis could be generated"


# ---------------------------------------------------------------- router
TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_sales_data",
        "description": "Look up data from the store sales dataset (Q1 2025, stores 101-103).",
        "parameters": {"type": "object", "properties": {
            "prompt": {"type": "string", "description": "The user's question, unchanged."}},
            "required": ["prompt"]}}},
    {"type": "function", "function": {
        "name": "analyze_sales_data",
        "description": "Analyze sales data to extract trends, comparisons or insights.",
        "parameters": {"type": "object", "properties": {
            "data": {"type": "string", "description": "The lookup_sales_data tool's output."},
            "prompt": {"type": "string", "description": "The user's question, unchanged."}},
            "required": ["data", "prompt"]}}},
]
TOOL_IMPLS = {"lookup_sales_data": lookup_sales_data, "analyze_sales_data": analyze_sales_data}

# Two prompt versions to compare in the experiment
SYSTEM_PROMPTS = {
    "v1": "You are a helpful assistant that can answer questions about a store sales dataset.",
    "v2": (
        "You answer questions about a store sales dataset.\n"
        "- For any question about the data, call lookup_sales_data first. Never invent numbers.\n"
        "- Call analyze_sales_data only when the user asks for trends, comparisons, reasons or insights. "
        "Do not call it for simple lookups.\n"
        "- If the question is not about the sales data, answer briefly without calling any tools."
    ),
    "v3": (
        "You answer questions about a store sales dataset.\n"
        "- For any question about the data, call lookup_sales_data first. Never invent numbers.\n"
        "- Call analyze_sales_data only when the user asks for trends, comparisons, reasons or insights. "
        "Do not call it for simple lookups.\n"
        "- If the question is not about the sales data, answer briefly without calling any tools."
        "\n- If a question has several parts, call lookup_sales_data once per part, passing only that part."
    )
}




def run_agent(question: str, system_prompt: str = SYSTEM_PROMPTS["v1"], max_steps: int = 6) -> Dict:
    TRACE.clear()
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]



    for step in range(max_steps):
        start = time.time()
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS,
                                              parallel_tool_calls=False)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        TRACE.append({"name": "router", "kind": "router", "step": step,
                      "output": {"tool_calls": [c.function.name for c in calls], "content": msg.content},
                      "latency_s": round(time.time() - start, 3)})
        messages.append(msg)

        if not calls:
            return {"answer": msg.content, "trace": list(TRACE)}

        for c in calls:
            fn = TOOL_IMPLS.get(c.function.name)
            try:
                result = fn(**json.loads(c.function.arguments or "{}")) if fn else f"Unknown tool {c.function.name}"
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_call_id": c.id, "content": str(result)})

    return {"answer": "Stopped: hit max_steps", "trace": list(TRACE)}


if __name__ == "__main__":
    out = run_agent("Which store had the highest revenue in Q1 2025, and what trends do you see?",
                    SYSTEM_PROMPTS["v2"])
    print(out["answer"])
    print("\nTrace:")
    for s in out["trace"]:
        print(f"  {s['kind']:6} {s['name']:20} {s['latency_s']}s")
