# Creator Intelligence & Outreach Agent

LangGraph agent on Gravity (`contract: v1`) that discovers YouTube creators, enforces deterministic follower and views-based engagement gates before calling an LLM, extracts public contact details, drafts grounded pitches, and gates Gmail delivery behind per-draft review and a live-send lock.

```mermaid
flowchart LR
  research --> evaluation
  evaluation -->|qualified > 0| enrichment
  evaluation -->|qualified == 0| finalize
  enrichment --> content_intel
  content_intel -->|unflagged > 0| personalization
  content_intel -->|all flagged| finalize
  personalization --> human_review
  human_review --> outreach
  outreach --> finalize
  finalize --> END
```

## Setup
- Install Python 3.12 and dependencies: `uv venv` then `uv pip install -r requirements.txt` (from the folder containing the `manifest.yaml` being run: project root for the main agent, `evals/gravity_agent` for the eval agent).
- Put `YOUTUBE_API_KEY=...` in a gitignored `.env` next to `manifest.yaml` for local live discovery; hosted runs supply `youtube_api_key` via the manifest `secret` input (never pass API key flags on local commands).
- Authenticate CLI tools before gateway or test Gmail runs: `gravity login` and `gravity connect gmail`.

## How to Run
**Local mock demo (fixture data, `SIMULATED_SENT`, zero emails sent):**
```powershell
gravity run --input brand_name="DermaGlow Botanics" --input brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides" --input product_category="Skincare" --input target_niche="Indian skincare & clean beauty" --input data_source=fixture --input delivery_mode=mock --answer "Approve outreach drafts?=approve_all"
```

**Test-recipient safe send (redirects Gmail sends to your own inbox as `TEST_SENT`):**
```powershell
gravity run --input brand_name="DermaGlow Botanics" --input brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides" --input product_category="Skincare" --input target_niche="Indian skincare & clean beauty" --input data_source=live --input delivery_mode=gravity --input test_recipient_email="you@yourdomain.com" --answer "Approve outreach drafts?=approve_all"
```

**Real outreach to creators:** Real outreach to creators is off by default (`allow_real_outreach=no`). Enabling it requires `delivery_mode=gravity`, `allow_real_outreach="yes-send-to-creators"`, a per-draft approval, and Gravity's `gmail.send` tool approval; otherwise approved live drafts stop as `BLOCKED_REAL_SEND_NOT_ENABLED`. Live creator outreach has never been run.

**Scripts & evaluation agent (`evals/gravity_agent`):** Dry-run quota estimate (`python scripts/demo_run.py --source live --estimate-quota`) and validator demo (`python scripts/grounding_demo.py`). The `evals/gravity_agent` folder runs evaluation against local snapshots and labels via the gateway model (`cd evals/gravity_agent; gravity run --input repeats=1`), is strictly local-only, and must never be pushed or published.

## Verification & Data Reliability
| Check / Signal | Status | Notes |
|---|---|---|
| Offline unit tests with fakes | 278 passed | Mocked HTTP, fake LLM, fake Gmail tools, fake memory |
| Local `gravity run` with gateway LLM (fixture & live data) | Done | Saved runs in `out/run_*.json` |
| Real Gmail send to own inbox (`test_recipient_email`) | Done | Observed `TEST_SENT` and gateway decline -> `gmail.draft` |
| Real creators contacted | Never | Blocked unless `allow_real_outreach="yes-send-to-creators"` |
| Hosted `gravity push`, `gravity.ask`, `gravity.memory` | Not run (fake tests only) | Persists approvals/feedback: designed to persist in gravity.memory when hosted; not yet run hosted |
| Own-brand flag on real data | Not observed | Tested with fakes in offline suite |
| Reviewer feedback loop | Fake memory only | Tested with offline stub memory |
| Evaluation against own human labels | Done | See Evaluation section (`evals/results/`) |
| Subscriber counts, video stats, anchor titles & URLs | Retrieved from API | Deterministic math; YouTube publicly rounds subscriber counts |
| Extracted emails & `Name (model-inferred)` | Unverified (`FOUND_PUBLIC`) | Regex-extracted (`null` name -> `"Hi there,"`); no SMTP check |

## Observed Results (Saved Live Runs)
Aggregate counts from saved `LIVE_API` runs in `out/run_*.json` (range `10k-100k` subs, views ER >= `2.0%`):
- **Skincare (`Indian skincare clean beauty`, initial channel search):** 15 examined -> 0 qualified, 0 review, 15 rejected.
- **Skincare (`Indian skincare`, run 1):** 47 found, 10 in range, 10 examined -> 2 qualified, 3 review, 5 rejected (shortfall: 25 below min subs, 12 above max, 3 low ER, 2 brand, 1 low relevance).
- **Footwear (`Indian running and fitness`):** 61 found, 17 in range, 15 examined -> 1 qualified, 1 review, 13 rejected (shortfall: 26 below min subs, 18 above max, 11 low ER, 2 low relevance).
- **Skincare (`Indian skincare`, run 2):** 96 found, 25 in range, 15 examined -> 1 qualified, 1 review, 13 rejected, 2 emails found (shortfall: 44 below min subs, 27 above max, 12 low ER, 2 low relevance).

## Evaluation (`evals/results/eval_20261207_120300.json`)
- **Run config:** `openai/gpt-6-luna` on `gateway.nonprod.gravity.fast`, `temperature = default (0.3)`, `repeats = 3`, `13` creators labelled by one person (`12` model-judged, `1` deterministic rule-decided).
- **Agreement & stability:** majority-vote agreement `75.0%` (`0` unclear ties), per-repeat agreement `91.7%` (`11/12`), `66.7%` (`8/12`), `66.7%` (`8/12`), stability `66.7%`, flips `REVIEW<->FAIL=2`, `PASS<->REVIEW=2`, `PASS<->FAIL=0`, largest score spread `1.5` (mean pairwise abs diff `0.528`). Rule-decided (`1` creator, ER `1.87%` < `2.0%`) is excluded from model agreement as a policy question.
- Thresholds (`7.0`/`4.0`) were not tuned on this set, and 12 model-judged creators is too small a sample to call an accuracy. No `temperature=0` evaluation run has been saved yet in `evals/results/`.

## Known Limitations & References
- Queries YouTube Data API v3 only; reads descriptions rather than About-tab external links; never bypasses reCAPTCHA email gates; hosted state uses `gravity.memory` when hosted while local state uses SQLite (`data/creators.db`).
- See [docs/DECISIONS.md](docs/DECISIONS.md), [LIMITATIONS.md](LIMITATIONS.md), and [docs/LESSONS.md](docs/LESSONS.md).
