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
- To run the tests, also install `uv pip install pytest pytest-asyncio`, then run `python -m pytest -q`.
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

**Scripts & evaluation agent (`evals/gravity_agent`):** Dry-run quota estimate (`python scripts/demo_run.py --source live --estimate-quota`) and validator demo (`python scripts/grounding_demo.py`). The `evals/gravity_agent` folder runs evaluation against local snapshots and labels via the gateway model (`cd evals/gravity_agent; gravity run --input repeats=1`). It is meant to run locally only and must not be hosted with `gravity push`; its source is included here for reference, but the snapshots, labels and results it reads are private and not part of this repository.

## Verification & Data Reliability
| Check / Signal | Status | Notes |
|---|---|---|
| Offline unit tests with fakes | 292 tests | Mocked HTTP, fake LLM, fake Gmail tools, fake memory. On a fresh clone 290 run and 2 are skipped because they need the private `evals/labels.csv` |
| Local `gravity run` with gateway LLM (fixture & live data) | Done | Saved runs in `out/run_*.json` (local, not committed) |
| Real Gmail send to own inbox (`test_recipient_email`) | Done | Observed `TEST_SENT` and gateway decline -> `gmail.draft` |
| Real creators contacted | Never | Blocked unless `allow_real_outreach="yes-send-to-creators"` |
| Hosted `gravity push`, `gravity.ask`, `gravity.memory` | Built once, never run hosted | Version 1.0.2 built on Gravity (secrets scan passed); later pushes failed at the build step with a manifest-mismatch error, under investigation. Persists approvals/feedback: designed to persist in gravity.memory when hosted; not yet run hosted |
| Own-brand flag on real data | Not observed | Tested with fakes in offline suite |
| Reviewer feedback loop | Fake memory only | Tested with offline stub memory |
| Evaluation against own human labels | Done | See Evaluation section (local results, not committed) |
| Subscriber counts, video stats, anchor titles & URLs | Retrieved from API | Deterministic math; YouTube publicly rounds subscriber counts |
| Extracted emails & `Name (model-inferred)` | Unverified (`FOUND_PUBLIC`) | Regex-extracted (`null` name -> `"Hi there,"`); no SMTP check |

## Observed Results (Saved Live Runs)
Aggregate counts from saved `LIVE_API` runs in `out/run_*.json` (local, not committed; range `10k-100k` subs, views ER >= `2.0%`):
- **Skincare (`Indian skincare clean beauty`, initial channel search):** 15 examined -> 0 qualified, 0 review, 15 rejected.
- **Skincare (`Indian skincare`, run 1):** 47 found, 10 in range, 10 examined -> 2 qualified, 3 review, 5 rejected (shortfall: 25 below min subs, 12 above max, 3 low ER, 2 brand, 1 low relevance).
- **Footwear (`Indian running and fitness`):** 61 found, 17 in range, 15 examined -> 1 qualified, 1 review, 13 rejected (shortfall: 26 below min subs, 18 above max, 11 low ER, 2 low relevance).
- **Skincare, multi-round (`max_search_rounds` 3, one run):** 157 found, 47 in range, 34 evaluated -> 3 qualified; stopped at the round limit using 1,173 of 1,500 YouTube quota units. None of the 3 qualified creators had a public email, so all 3 drafts are manual-DM.
- **Skincare (`Indian skincare`, run 2):** 96 found, 25 in range, 15 examined -> 1 qualified, 1 review, 13 rejected, 2 emails found (shortfall: 44 below min subs, 27 above max, 12 low ER, 2 low relevance).

## Evaluation (local runs; `evals/results/` is gitignored)
Model `openai/gpt-6-luna` via the Gravity gateway, `repeats = 3`, `13` creators labelled by one person (`12` model-judged, `1` deterministic rule-decided). The rule-decided creator (ER `1.87%` < `2.0%`) is excluded from model agreement as a policy question.

| Run | Temperature | Majority-vote agreement | Per-repeat agreement | Stability | Flips |
|---|---|---|---|---|---|
| `eval_20261207_120300` | default (0.3) | 75.0% (0 unclear ties) | 91.7% (11/12), 66.7% (8/12), 66.7% (8/12) | 66.7% | REVIEW<->FAIL 2, PASS<->REVIEW 2, PASS<->FAIL 0 |
| `eval_20261207_123009` | 0 | 75.0% (0 unclear ties) | 75.0% (9/12), 75.0% (9/12), 66.7% (8/12) | 91.7% | REVIEW<->FAIL 1, PASS<->REVIEW 0, PASS<->FAIL 0 |

- Setting temperature to 0 raised decision stability from 66.7% to 91.7% and lowered the mean pairwise score difference from `0.528` to `0.428`. Agreement with the human labels did not change.
- The same 3 creators disagree in both runs: the human label is REVIEW and the model decides PASS. No PASS<->FAIL flips occurred, and all 5 human FAIL labels were matched.
- Thresholds (`7.0`/`4.0`) were not tuned on this set, and 12 model-judged creators labelled by one person is too small a sample to call an accuracy.

## Known Limitations & References
- Queries YouTube Data API v3 only; reads descriptions rather than About-tab external links; never bypasses reCAPTCHA email gates; hosted state uses `gravity.memory` when hosted while local state uses SQLite (`data/creators.db`).
- Live search loops at most `max_search_rounds` (`1`–`3`, default `2` in `manifest.yaml`; `MAX_SEARCH_ROUNDS = 3`) and stops early if `QUOTA_GUARD_LIMIT` would be exceeded or a round yields no new unseen channels; multi-round behavior is tested with mocks and was run live once (see Observed Results).
- See [docs/DECISIONS.md](docs/DECISIONS.md), [LIMITATIONS.md](LIMITATIONS.md), and [docs/LESSONS.md](docs/LESSONS.md).
