"""Component-level evals + a prompt-version experiment for the sales agent.

  Component            Evaluator                     Type
  -------------------  ----------------------------  ----------------------
  Router               right tools called?           code (vs expected)
  Router (trajectory)  took the shortest path?       code (step count)
  SQL generation       query returns gold result?    code (run both, compare)
  Analysis             grounded + answers question?  LLM-as-judge

Usage:
  python evals.py                 # SQL eval + experiment on all prompt versions
  python evals.py --variants v2   # one prompt version only
  python evals.py --limit 3       # first 3 test cases (cheap smoke test)
  python evals.py --repeats 3     # run each prompt version 3 times (results are noisy)
"""
import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd

import agent

HERE = Path(__file__).parent
RESULTS = HERE / "results"
CASES = json.loads((HERE / "test_cases.json").read_text())


# ---------------------------------------------------------------- SQL generation (code-based)
def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, bool) or type(v).__name__ == "bool_":
        return str(bool(v)).lower()
    if hasattr(v, "strftime"):
        return v.strftime("%Y-%m-%d")
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return str(v).strip().lower()


def _values(df: pd.DataFrame) -> set:
    return {_norm(v) for v in df.to_numpy().ravel()}


def eval_sql(case: dict) -> dict:
    """Pass if the generated query returns the same number of rows as the gold query
    and every value in the gold result appears in it (extra columns are allowed)."""
    agent.TRACE.clear()
    sql = agent.generate_sql(case["question"])
    gold = agent.run_sql(case["gold_sql"])
    try:
        got = agent.run_sql(sql)
    except Exception as e:
        return {"id": case["id"], "question": case["question"], "sql": sql, "sql_label": "error", "detail": str(e)}
    ok = len(got) == len(gold) and _values(gold) <= _values(got)
    return {"id": case["id"], "question": case["question"], "sql": sql,
            "sql_label": "correct" if ok else "incorrect",
            "detail": f"gold={sorted(map(str, _values(gold)))} got_rows={len(got)}"}


# ---------------------------------------------------------------- analysis (LLM-as-judge)
JUDGE_PROMPT = """You are evaluating the data-analysis step of an AI agent.

[Question]: {question}
[Data given to the analyst]:
{data}
[Analysis]:
{analysis}

Mark it "correct" only if every number and claim in the analysis is supported by the data
AND it answers the question. Otherwise mark it "incorrect".
Causes or reasons that are not shown in the data (e.g. weather, seasonality, marketing) count as
unsupported, unless the analysis clearly labels them as possibilities to investigate.
Respond in JSON: {{"label": "correct" or "incorrect", "explanation": "<one or two sentences>"}}"""


def judge_analysis(question: str, data: str, analysis: str) -> dict:
    resp = agent.client.chat.completions.create(
        model=agent.MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question, data=data, analysis=analysis)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {"label": "judge_error", "explanation": resp.choices[0].message.content}


# ---------------------------------------------------------------- final answer (LLM-as-judge vs reference)
ANSWER_JUDGE_PROMPT = """You are checking an AI agent's final answer against a reference answer.

[Question]: {question}
[Reference answer]: {expected}
[Agent's answer]:
{answer}

Mark it "correct" if the agent's answer contains the facts in the reference answer
(numbers may be rounded or formatted differently) and does not contradict it.
Extra detail is fine. Mark it "incorrect" if any reference fact is missing, wrong,
or the agent says the information is unavailable when the reference gives it.
Respond in JSON: {{"label": "correct" or "incorrect", "explanation": "<one sentence>"}}"""


def judge_final_answer(question: str, expected: str, answer: str) -> dict:
    resp = agent.client.chat.completions.create(
        model=agent.MODEL,
        messages=[{"role": "user", "content": ANSWER_JUDGE_PROMPT.format(
            question=question, expected=expected, answer=answer)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {"label": "judge_error", "explanation": resp.choices[0].message.content}


# ---------------------------------------------------------------- one experiment run
def run_case(case: dict, variant: str) -> dict:
    start = time.time()
    row = {"variant": variant, "id": case["id"], "question": case["question"]}
    try:
        out = agent.run_agent(case["question"], agent.SYSTEM_PROMPTS[variant])
    except Exception as e:
        row.update(error=str(e))
        return row
    trace = out["trace"]
    row["latency_s"] = round(time.time() - start, 2)
    row["answer"] = out["answer"]

    # Router: did it pick the right tools?
    called = [s["name"] for s in trace if s["kind"] == "tool"]
    row["tools_called"] = ",".join(called)
    row["expected_tools"] = ",".join(case["expected_tools"])
    row["router_correct"] = set(called) == set(case["expected_tools"])

    # Trajectory: one router step per tool + one to answer is the shortest path
    steps = sum(1 for s in trace if s["kind"] == "router")
    row["router_steps"] = steps
    row["efficient"] = steps <= len(case["expected_tools"]) + 1

    # Analysis: judge the last analysis span, using the exact data it was given (from the trace)
    analysis_spans = [s for s in trace if s["name"] == "analyze_sales_data" and "output" in s]
    if analysis_spans:
        s = analysis_spans[-1]
        verdict = judge_analysis(case["question"], s["inputs"]["data"], s["output"])
        row["analysis_label"] = verdict.get("label")
        row["analysis_explanation"] = verdict.get("explanation")

    # Final answer: compare with the reference answer, if the case has one
    if case.get("expected_answer"):
        verdict = judge_final_answer(case["question"], case["expected_answer"], out["answer"] or "")
        row["answer_label"] = verdict.get("label")
        row["answer_explanation"] = verdict.get("explanation")

    with open(RESULTS / f"traces_{variant}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": case["id"], "question": case["question"], "answer": out["answer"],
                            "trace": trace}, default=str) + "\n")
    return row


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    def rate(s):
        s = s.dropna()
        return round(100 * s.mean(), 1) if len(s) else None

    out = []
    for variant, g in df.groupby("variant"):
        judged = g["analysis_label"].dropna() if "analysis_label" in g else pd.Series(dtype=object)
        answers = g["answer_label"].dropna() if "answer_label" in g else pd.Series(dtype=object)
        out.append({
            "variant": variant,
            "cases": len(g),
            "router_accuracy_%": rate(g["router_correct"].astype(float)) if "router_correct" in g else None,
            "efficient_paths_%": rate(g["efficient"].astype(float)) if "efficient" in g else None,
            "analysis_correct_%": round(100 * (judged == "correct").mean(), 1) if len(judged) else None,
            "answer_correct_%": round(100 * (answers == "correct").mean(), 1) if len(answers) else None,
            "avg_latency_s": round(g["latency_s"].mean(), 2) if "latency_s" in g else None,
            "errors": int(g["error"].notna().sum()) if "error" in g else 0,
        })
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(agent.SYSTEM_PROMPTS))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--repeats", type=int, default=1, help="run each prompt version N times")
    args = p.parse_args()

    cases = CASES[: args.limit] if args.limit else CASES
    RESULTS.mkdir(exist_ok=True)
    for v in args.variants:
        (RESULTS / f"traces_{v}.jsonl").unlink(missing_ok=True)

    # 1) SQL generation, evaluated on its own (doesn't depend on the system prompt)
    print("== SQL generation ==")
    sql_df = pd.DataFrame([eval_sql(c) for c in cases if c["gold_sql"]])
    sql_df.to_csv(RESULTS / "sql_eval.csv", index=False)
    for _, r in sql_df.iterrows():
        print(f"  [{r['sql_label']:9}] #{r['id']} {r['question']}")
    print(f"  SQL accuracy: {round(100 * (sql_df['sql_label'] == 'correct').mean(), 1)}%\n")

    # 2) Experiment: full agent runs per prompt version
    rows = []
    for v in args.variants:
        for run in range(1, args.repeats + 1):
            print(f"== Experiment: prompt {v}, run {run}/{args.repeats} ==")
            for c in cases:
                r = run_case(c, v)
                r["run"] = run
                rows.append(r)
                flag = "ok " if r.get("router_correct") else "BAD"
                print(f"  [{flag}] #{c['id']} tools={r.get('tools_called', '')!r} "
                      f"analysis={r.get('analysis_label', '-')} answer={r.get('answer_label', '-')} "
                      f"{r.get('error', '')}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "experiment_results.csv", index=False)

    summary = summarise(df)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print("\n== Summary ==")
    print(summary.to_string(index=False))
    print(f"\nDetails in {RESULTS}")


if __name__ == "__main__":
    main()
