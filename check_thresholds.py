"""Fail (exit 1) if the latest eval run scores below the quality thresholds.

Reads results/summary.csv and results/sql_eval.csv, which evals.py writes.
Run it right after evals.py:

  python evals.py --variants v2 --repeats 1
  python check_thresholds.py --variant v2

Thresholds are deliberately a little below the scores from the full 3-run experiment
(see README), because a single run of an LLM agent is noisy. Raise them as the agent improves.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"

# metric column in summary.csv -> minimum score (%)
THRESHOLDS = {
    "router_accuracy_%": 85.0,
    "efficient_paths_%": 90.0,
    "analysis_correct_%": 90.0,
    "answer_correct_%": 90.0,
}
MIN_SQL_ACCURACY = 90.0  # % of generated queries that return the gold result
MAX_ERRORS = 0           # agent crashes / API failures


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="v2", help="prompt version to gate on (the one you ship)")
    args = p.parse_args()

    summary = pd.read_csv(RESULTS / "summary.csv")
    row = summary[summary["variant"] == args.variant]
    if row.empty:
        print(f"FAIL: variant {args.variant!r} not found in summary.csv")
        return 1
    row = row.iloc[0]

    failures = []
    print(f"Quality gate for prompt {args.variant} ({int(row['cases'])} cases)")
    for metric, minimum in THRESHOLDS.items():
        value = row[metric]
        ok = pd.notna(value) and value >= minimum
        print(f"  [{'PASS' if ok else 'FAIL'}] {metric}: {value} (min {minimum})")
        if not ok:
            failures.append(metric)

    errors = int(row["errors"])
    ok = errors <= MAX_ERRORS
    print(f"  [{'PASS' if ok else 'FAIL'}] errors: {errors} (max {MAX_ERRORS})")
    if not ok:
        failures.append("errors")

    sql = pd.read_csv(RESULTS / "sql_eval.csv")
    sql_acc = round(100 * (sql["sql_label"] == "correct").mean(), 1) if len(sql) else 0.0
    ok = sql_acc >= MIN_SQL_ACCURACY
    print(f"  [{'PASS' if ok else 'FAIL'}] sql_accuracy_%: {sql_acc} (min {MIN_SQL_ACCURACY})")
    if not ok:
        failures.append("sql_accuracy_%")

    if failures:
        print(f"\nQuality gate FAILED: {', '.join(failures)}")
        return 1
    print("\nQuality gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
