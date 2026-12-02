# Metric Investigation Agent

An agent that answers *"metric X moved on date Z, why?"* It works out whether the cause is a
**data issue**, a **real change**, or **expected**, and backs the answer with evidence and the SQL
it ran.

Design rule: **calculations happen in code; the model only decides where to look.** Every number
in the agent's report must come from a tool result.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Synthetic warehouse with planted incidents, metric registry, deterministic tools, scenario checks | Done |
| 2 | Claude agent that calls the tools and writes a structured report | Built; first live run pending |
| 3 | Eval: run every scenario, score verdict, segment and evidence; iterate | Next |
| 4 | Productionize: BigQuery + dbt/Dataform, anomaly trigger, Slack output, evals in CI | Planned |

## Layout

```
mia/
  scenarios.py   planted incidents + ground truth (the answer key; never shown to the agent)
  generate.py    seeded synthetic warehouse -> data/warehouse.duckdb
  metrics.py     metric registry (count and ratio metrics, allowed dimensions)
  tools.py       InvestigationTools: data health, change log, anomalies, decomposition, safe SQL
  agent.py       Claude agent: tool wrappers, system prompt, InvestigationReport schema, run loop
notebooks/
  01_data_and_tools.ipynb   phase 1 walkthrough and scenario checks (no API calls)
  02_agent.ipynb            phase 2: run the agent on a scenario (calls the Claude API)
```

## The agent

- Claude Opus 5.5 (`claude-opus-5-5`) at `high` effort, via the Anthropic Python SDK's tool runner.
  The loop and the tools run locally; Claude sees only each tool's JSON output.
- The final reply is a validated `InvestigationReport` (structured outputs): verdict, headline,
  root cause, affected segment, effect type (rate / mix / volume), share of change explained,
  evidence with the tool it came from, alternatives ruled out, confidence, next steps.
- Every tool call is recorded with its inputs, output and timing; each run reports tokens and cost.
- Refusal fallbacks are enabled (`fallbacks="default"`), and runs stop after 25 model replies.

## Planted scenarios

| ID | Question the agent gets | True cause | Verdict |
|---|---|---|---|
| S1 | DAU dropped on 2026-06-17 | Half of macOS rows failed to load; pipeline still reported success | data_issue |
| S2 | Agent conversations per user fell from 2026-08-12 | Release v0.2026.08.12 broke Agent Mode on Linux | real_change |
| S3 | Activation rate collapsed for 2026-09-15 to 09-17 signups | Launch traffic changed the signup mix; per-channel rates unchanged | real_change (mix) |
| S4 | AI credits dropped in early October | Free-plan credit allowance cut on 2026-10-01 | real_change |
| S5 | DAU down the week of 2026-06-29 | US holiday week; broad-based dip, clean data | expected |

## Run it

Needs Python 3.10 or newer (the Anthropic SDK requires it).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
export ANTHROPIC_API_KEY=...   # only needed for notebook 02
.venv/bin/jupyter lab
```

Notebook 01 rebuilds `data/warehouse.duckdb` (seeded, about a second) and asserts that the tools
alone surface each planted cause. Notebook 02 runs the agent; each investigation costs cents and
prints its exact token usage and cost.
