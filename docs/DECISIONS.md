# Architecture & Policy Decisions

## Evaluation Decision Policy
1. **Deterministic hard gates first:** Creators outside `[min_followers, max_followers]` or with measured views-based engagement rate below `min_engagement_rate` are classified `FAIL` regardless of the LLM score.
2. **Missing stats gate:** When views-based ER is `None` (hidden subscribers or insufficient public video stats), the creator is held as `REVIEW` with the reason stated — never silently marked `PASS` or `FAIL`.
3. **LLM niche relevance bands (only after deterministic gates pass):** `>= 7.0` -> `PASS`, `4.0` to `6.99` -> `REVIEW`, `< 4.0` -> `FAIL` (`LLM_PASS_MIN_SCORE = 7.0`, `LLM_REVIEW_MIN_SCORE = 4.0` in `src/agents/evaluation_agent.py`).
4. **Why deterministic gates run before the LLM:** Follower bounds and views-based ER cut API cost, eliminate latency on disqualified channels, and keep threshold rejections 100% reproducible (`DETERMINISTIC_RULE`).
5. **LLM-outage policy (intentional):** When an evaluation LLM call fails, heuristic fallback sets `channel_type="unclear"` (`src/agents/evaluation_agent.py`), so every gate-passing candidate goes to `REVIEW` and nobody is pitched. This fail-closed policy is intentional.

## Discovery & Evaluation Design
- **Why discovery uses video search with a follower prefilter:** Initial `search.list` (`type=channel`) calls returned tiny or brand-owned channels (`0/15` qualified in early live runs). Switching to `search.list` (`type=video`, 90-day window, country-mapped `regionCode`), ranking unique channels by matching video count, and batch-filtering `channels.list` follower bounds before fetching recent uploads cut wasted LLM and video calls.
- **Why evaluation reports majority vote and repeat stability:** On saved gateway runs (`evals/results/eval_20261206_194643.json`, `evals/results/eval_20261207_120300.json`), single repeat 1 overstated agreement (`91.7%`), whereas majority vote across 3 repeats gave `75.0%` agreement (`66.7%` stability, `largest_score_spread = 1.5`, `mean_abs_score_diff = 0.528`). Reporting per-repeat agreement, majority vote (ties toward `REVIEW`), threshold proximity, and score spreads makes boundary instability visible.
- **Why thresholds are not tuned on the labelled set:** Tuning `7.0` / `4.0` on a 13-creator human-labelled set would be circular overfitting; thresholds remain fixed as declared policy until a larger out-of-sample benchmark exists.
- **Why evaluation runs on the gateway model (`evals/gravity_agent/`):** Free-tier OpenRouter models failed with upstream rate limits and a `403` during development. Wrapping `scripts/eval_run.py` inside local-only `evals/gravity_agent/` lets `gravity run` supply `GRAVITY_LLM_URL` and `GRAVITY_RUN_TOKEN` for `openai/gpt-6-luna`.
- **Why the search-until-target loop is bounded (`MAX_SEARCH_ROUNDS = 3`, `QUOTA_GUARD_LIMIT = 1500`):** Unbounded retries risk exhausting the daily YouTube Data API v3 quota (`100` units per `search.list` call), inflating LLM evaluation token cost, and hitting diminishing returns when a narrow niche only surfaces already-seen channels. Bounding live discovery to at most `max_search_rounds` (1–3, manifest default `2`), stopping early on `target_met`, `quota_budget`, `no_new_candidates`, or `search_error`, and skipping already-seen `channel_id`s caps worst-case API and LLM spend.

## Native Gravity Approvals, Live-Send Lock & Gateway Refusals
Per Gravity documentation ([docs/reference/Gravity.agent.md](docs/reference/Gravity.agent.md)):
> "Each person sets how much they want to be asked (`important`, the default, `always` or `never`), and can stop being asked about one tool for one agent after approving it three times in a row."
> "in `gravity run` you are asked (`y` approves, anything else rejects)... (locally every `required_for` tool is asked, so local and hosted differ)"

- **Guaranteed code controls:** Because hosted gateway prompts depend on the user's Gravity approval setting (`important`, `always`, `never`, or three-in-a-row trust), **our per-draft review (`human_review_node`) and the live-send lock (`allow_real_outreach`) are the controls the code guarantees**.
- **Live-send lock (`allow_real_outreach`):** When `delivery_mode=gravity`, `test_recipient_email` is empty, and `data_source=LIVE_API`, `ApprovalAndOutreachAgent` refuses every draft (`BLOCKED_REAL_SEND_NOT_ENABLED`) unless `allow_real_outreach` is explicitly `"yes-send-to-creators"`.
- **Extra gateway layer:** `approvals.required_for: [gmail.send]` provides an additional platform prompt (`y`/`n` on every call locally in `gravity run`; governed by user settings when hosted).
- **Gateway declines & ID confirmation:** `APPROVAL_REJECTED` and `APPROVAL_TIMEOUT` map to `NOT_APPROVED_AT_GATEWAY` / `APPROVAL_TIMEOUT`, increment `gateway_not_approved` (never `failed`), and trigger a fallback `gmail.draft` save. The success-ID rule in `parse_gmail_send_result` (`id`, `threadId`, `messageId`) is based on response shapes observed in real test sends; responses without an explicit ID fail as ambiguous.

## Provenance Labels
- Every LLM-backed stage tracks `reasoning_source` (`"LLM"`, `"HEURISTIC_FALLBACK"`, or `"DETERMINISTIC_RULE"`) and `fallback_reason`.
- If a personalization draft fails any validator (offer terms, catalog title/URL grounding, balanced delimiters, hook grammar, or numeric claims) after one retry and falls back to the template, `reasoning_source` is set to `"HEURISTIC_FALLBACK"`, `draft_label` renders `"TEMPLATE DRAFT (no LLM used)"`, and `heuristic_decisions_count` increments instead of `llm_decisions_count`.

## Grounding Validators
- **No invented commercial terms (`validate_no_invented_offer_terms`):** Rejects standalone whole words/phrases `"complimentary"`, `"free"`, `"paid"`, `"fee"`, and `"creative freedom"` unless present in `collaboration_offer`. Hyphenated clean-beauty compounds (e.g., `"cruelty-free"`, `"paraben-free"`) and non-payment idioms (`"paid attention to"`) are excluded so valid copy is not falsely rejected.
- **Catalog & delimiter checks (`validate_draft_structure`):** Accepts cleaned titles up to 90 characters; for longer titles, requires a non-prefix topic phrase and the exact catalog URL on its own line; rejects invented URLs, off-catalog video titles, and unbalanced `()`, `[]`, or quotation marks.
- **Numeric stats check (`validate_numeric_claims`):** Requires view, subscriber, like, and comment counts mentioned in pitches to match retrieved stats within rounding (`13.5K` matches `13,500`).

## Own-Brand & Competitor Signals
- Content analysis extracts `own_brand_signal` (`none | possible | likely`) and `promotes_competitors` (`none | possible | likely`) with supporting evidence (`tested with fakes; not yet observed on real data`).
- Creators with `own_brand_signal` of `possible` or `likely` are moved to `REVIEW` before pitch generation; `promotes_competitors` stays in `PASS` and surfaces as a reviewer note.

## Test-Recipient Safety Mode
- Optional manifest input `test_recipient_email` (`type: email`) redirects all approved `gravity` sends and `gmail.draft` fallbacks exclusively to the test address, prefixes subjects with `[TEST - would go to <redacted>]`, prepends a `[TEST MODE | Source: ...]` banner, records `TEST_SENT`, counts `test_sent` (`sent=0`), and never marks creators as contacted. Raw creator emails never appear in Gmail tool arguments in test-recipient mode.
