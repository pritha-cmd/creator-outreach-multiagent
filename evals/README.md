# Evaluation Data Capture & Harness Guide

Use this workflow to build anonymized evaluation snapshots in `evals/snapshots/` (no emails or API keys are ever saved) and measure `EvaluationAgent` agreement & stability against human labels.

> **Privacy notice:** Captured snapshots (`evals/snapshots/*.json`), evaluation outputs (`evals/results/`), and human-labelled `evals/labels.csv` contain real people's public channel text and personal judgments and **must not be published** or committed. Copy `evals/labels.example.csv` to `evals/labels.csv` as a starting template if needed.

> **Important:** Snapshots imported from `out/run_*.json` via `--from-run` lack channel descriptions and per-video titles/stats, so they **cannot be used for evaluation** (`eval_run.py` automatically skips creators with missing descriptions or `recent_content_samples`). Always capture evaluation snapshots directly via `--snapshot-handles`.

## 1. Check Quota First (Zero API Calls)

Each handle uses 3 YouTube Data API v3 quota units (`channels.list` 1 + `playlistItems.list` 1 + `videos.list` 1).

**DermaGlow Botanics (Skincare — 9 handles = 27 units):**
```powershell
python scripts/demo_run.py --brief-file evals/briefs/dermaglow.json --snapshot-handles "beautywithanch,the_skintellectual_girl,oneeyebeauty,kbeautyrx,chandigarhayurved,jasmineflowerable,kiyoko.beauty,kritikatanwar.,apoorwa_vaish" --estimate-quota
```

**Stridewell (Footwear — 4 handles = 12 units):**
```powershell
python scripts/demo_run.py --brief-file evals/briefs/stridewell.json --snapshot-handles "runwithbala,maharashtrakhakidream,dilippcc,bizzavi-br.05" --estimate-quota
```

> Note: Keep trailing dots exact (e.g., `kritikatanwar.`), as handles are passed literally to `channels.list(forHandle=...)`.

## 2. Capture Live Snapshots by Handle

Requires `YOUTUBE_API_KEY` set in `.env` or environment:

```powershell
python scripts/demo_run.py --brief-file evals/briefs/dermaglow.json --snapshot-handles "beautywithanch,the_skintellectual_girl,oneeyebeauty,kbeautyrx,chandigarhayurved,jasmineflowerable,kiyoko.beauty,kritikatanwar.,apoorwa_vaish"

python scripts/demo_run.py --brief-file evals/briefs/stridewell.json --snapshot-handles "runwithbala,maharashtrakhakidream,dilippcc,bizzavi-br.05"
```

Snapshots are written with timestamped non-overwriting names such as `evals/snapshots/dermaglow_botanics_2026-12-06_120000.json`. `scripts/eval_run.py` automatically resolves the `dermaglow_botanics.json` and `stridewell.json` names in `evals/labels.csv` to the newest matching timestamped snapshot file (or you can set the exact filename in `evals/labels.csv`).

## 3. Fill Human Labels (`evals/labels.csv`)

Edit `evals/labels.csv` and set `human_label` (`PASS`, `REVIEW`, or `FAIL`) plus optional `note` for the handles you reviewed. Blank rows are skipped cleanly.

## 4. Run the Evaluation Harness

```powershell
python scripts/eval_run.py --repeats 3 --min-interval 8 --max-calls 40
```

To resume after a rate-limit stop or partial budget stop (reusing cached verdicts in `evals/results/cache.jsonl`):

```powershell
python scripts/eval_run.py --repeats 3 --min-interval 8 --max-calls 40
```

(Pass `--fresh` to ignore the cache, or `--allow-heuristic` only if no LLM credentials are configured locally.)

### Using Another OpenAI-Compatible Provider

You can evaluate using another provider's free quota without editing code by passing `--base-url`, `--model`, and `--api-key-env` (pass the environment variable **name**, never the key itself). Confirm the exact API base URL and model name in that provider's documentation:

```powershell
python scripts/eval_run.py --base-url "<PROVIDER_OPENAI_COMPATIBLE_URL>" --model "<MODEL_ID>" --api-key-env "<ENV_VAR_NAME>" --repeats 1 --min-interval 8 --max-calls 40
```
