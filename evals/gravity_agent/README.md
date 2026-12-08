# Creator Eval Agent (Local-Only)

This folder is a **local-only** Gravity wrapper that runs `scripts/eval_run.py`'s evaluation harness inside a `gravity run` process so it can reach the Gravity gateway model (`openai/gpt-6-luna`) using the runtime-supplied token.

- **Do NOT push or publish this agent.** It reads local snapshot and human-label files outside the agent bundle (`../labels.csv` and `../snapshots/`) and cannot work in a hosted build.
- Results are written to `evals/results/eval_<timestamp>.md` and `.json`, and verdicts are cached in `evals/results/cache.jsonl` keyed by provider host and model.

## Run Locally

```powershell
cd "evals\gravity_agent"
gravity run --input repeats=1
```
