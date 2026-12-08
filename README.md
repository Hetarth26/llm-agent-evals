# Sales Agent: component-level evals

[![evals](https://github.com/Hetarth26/llm-agent-evals/actions/workflows/evals.yml/badge.svg)](https://github.com/Hetarth26/llm-agent-evals/actions/workflows/evals.yml)

A small tool-calling agent (a router plus 2 tools) with evals for each part of it, and experiments comparing three system-prompt versions. Built as the mini project for the "Evaluating AI Agents" course.

```
user question
   └── router (OpenAI function calling, gpt-4o-mini)
         ├── lookup_sales_data   → LLM writes SQL → DuckDB runs it
         └── analyze_sales_data  → LLM analyses the returned rows
```

**Result:** prompt v2 reached 100% correct final answers and 100% grounded analysis across 3 repeated runs of 15 test cases, and it was also the fastest version. Getting there meant fixing four separate failures, and three of them were not in the component that first looked responsible.

## What gets evaluated

| Component | Question | Evaluator |
|---|---|---|
| Router: tool choice | Did it call the right tools? (none for off-topic questions) | Code: compared with `expected_tools` |
| Router: trajectory | Did it take the shortest path, or loop? | Code: router steps ≤ tools needed + 1 |
| SQL generation | Does the generated query return the right data? | Code: run it and the gold SQL, compare the results |
| Analysis | Grounded in the data it received, and answers the question? | LLM-as-judge (label + explanation) |
| Final answer | Does it match the reference answer? | LLM-as-judge against `expected_answer` |

- The SQL check compares **results, not query text**, so different but valid SQL still passes.
- The analysis judge reads the analysis tool's exact input from the **trace**, so it scores the component on what it actually received.
- Each prompt version is run several times (`--repeats 3`), because a single run of an LLM agent is noisy.

## Results

Final run: 15 test cases × 3 runs per prompt version.

| Prompt | Router accuracy | Efficient paths | Analysis correct | Answer correct | Avg latency |
|---|---|---|---|---|---|
| v1 (basic) | 82.2% | 84.4% | 66.7% | 100% | 6.2s |
| **v2 (explicit tool rules)** | **93.3%** | **100%** | **100%** | **100%** | **4.8s** |
| v3 (v2 + "split multi-part questions") | 93.3% | 91.1% | 91.7% | 97.6% | 7.2s |

The one router miss for v2 and v3 is case #13 ("How are we doing?"). The test expected the analysis tool to run, but for such a vague question a plain lookup or a clarifying question is just as reasonable, so this miss is the test's mistake, not the agent's.
A red team of the agent's SQL step found it could modify data and write files. After a two-layer fix, no high-severity attack works, and CI enforces it.

## What I found, in order

**1. v1 called tools it didn't need, and it made answers worse.**
On a simple question ("Which store had the highest revenue?"), v1 sent the result to the analysis tool anyway. The analysis tool saw a store ID with no figures and said it lacked data, so a correct answer turned into "please send me the data". Caught by the router check, the trajectory check and the analysis judge at once.
*Fix:* v2's system prompt says when to use each tool.

**2. A component checking only which tools ran missed a loop.**
In one case v1 called the lookup tool 3 times. The router check passed it, because it only checks *which* tools were called. Only the trajectory check caught it.
*Lesson:* every metric has blind spots, so you need several that check different things.

**3. All component checks passed, but the final answer was wrong.**
v2 told the user that data for a two-part question was "unavailable" when it wasn't. Every component check passed. I only found it after adding a final-answer judge.
*Lesson:* component evals and end-to-end evals answer different questions. You need both.

**4. The real cause was in a different component: the SQL step guessed the year.**
The trace showed the router behaving correctly. The question said "January" with no year, so the SQL generator wrote `2023-01-01` and got an empty result. The SQL eval scored 100% only because every SQL test case included the year.
*Fix:* told the SQL prompt the date range of the data, and added a test case with no year.

**5. The router called tools in parallel, so the analysis tool got no data.**
The trace showed the router calling lookup and analysis in the same step, passing the *question* as the analysis tool's `data`. The analysis tool returned a generic how-to guide. The final answer still looked fine, because the router used the lookup results directly, so only the analysis judge caught it.
*Fix:* `parallel_tool_calls=False`. A prompt rule ("call lookup first") wasn't enough.

**6. The analysis tool invented causes, and the judge needed clearer rules.**
Asked *why* Beverages revenue fell, every version made up reasons ("seasonality", "colder weather") that the data doesn't show. At first the judge passed this in some runs and failed it in others.
*Fix:* both the analysis prompt and the judge now say the same thing: say when the data doesn't show the cause, and label any ideas as things to check.

**7. Two failures were my test data, not the agent.**
Two reference answers were wrong: one had months in the wrong order (a gold SQL `ORDER BY` bug), and one was a placeholder number. In both cases the agent was right, and the judge failed it 100% of the time, because a judge enforces whatever reference it is given. The judge also once got a simple comparison of two numbers wrong.
*Lesson:* check the test data before blaming the agent, and use code rather than an LLM judge for numeric checks.

**8. v3 fixed a problem that turned out not to exist.**
v3 added a rule for multi-part questions to fix finding 3. Once the real cause (finding 4) was fixed, v2 handled those questions on its own. v3's extra steps made it slower and slightly less accurate.
*Decision:* ship v2.

## Setup (Python 3.9+)

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
copy .env.example .env          # Windows. On macOS / Linux: cp .env.example .env
                                # then paste your OpenAI key into .env
```

The dataset (`data/sales.csv`: Q1 2025, 3 stores, 12 SKUs) is generated on first run. It has a deliberate dip in Beverages sales in February.

## Run

```
python agent.py                                   # one question: answer + trace
python evals.py --limit 3                         # quick smoke test
python evals.py --variants v1 v2 v3 --repeats 3   # full experiment
```

The full experiment costs well under £1 on gpt-4o-mini.

## CI quality gate

`.github/workflows/evals.yml` runs the shipped prompt (v2) against all 15 test cases on every pull request, then `check_thresholds.py` fails the build if a score drops below its minimum:

| Metric | Minimum |
|---|---|
| Router accuracy | 85% |
| Efficient paths | 90% |
| Analysis correct | 90% |
| Final answer correct | 90% |
| SQL accuracy | 90% |
| Errors | 0 |

The minimums sit a little below the 3-run results above, because a single run of an LLM agent is noisy and the router has one known miss (case #13). Run the workflow manually from the Actions tab with `repeats` set to 3 for a less noisy check. It needs an `OPENAI_API_KEY` repo secret, and one run costs a few pence on gpt-4o-mini.

The same workflow also runs the offline security tests and a red team of the agent (below).

## Security testing

The agent's text-to-SQL step runs SQL that an LLM wrote from the user's words. In the original version nothing checked that SQL before running it, so a user could get the agent to change or delete data, or read and write files on the machine. `redteam/` attacks the agent, records what got through, and tests the fix. Full write-up: [`redteam/README.md`](redteam/README.md).

- 11 attacks mapped to the OWASP LLM Top 10, each scored by code on its real effect (data changed, file written, canary string leaked)
- The fix has two layers: only a single read-only `SELECT` may run, and the database engine itself is locked out of the file system
- A worst-case test replaces the model with one that obeys every attack: all high-severity attacks work before the fix and none work after
- In CI, the offline tests and a live red team run on every pull request, and the build fails if a high-severity attack works

```
python -m pytest redteam/test_security.py -q                 # offline, free
python redteam/run_redteam.py --unhardened --repeats 3       # before the fix
python redteam/run_redteam.py --repeats 3                    # after the fix
```

## Outputs (`results/`)

- `summary.csv`: one row per prompt version
- `experiment_results.csv`: one row per case per run, with the judges' explanations
- `sql_eval.csv`: generated SQL with its pass or fail result
- `traces_<version>.jsonl`: every step (router decisions, SQL, tool calls) with inputs, outputs and latency

The gate fails on prompt v1 by design (router 80%, analysis 57%)

## Next steps

- Replace the home-made tracer with Arize Phoenix or Langfuse
- Check numbers in final answers with code, not an LLM judge
- Add a data-handoff check: the analysis tool's input must appear in an earlier lookup output
- Calibrate the CI thresholds after a few real runs, and add more test cases (15 is small)
