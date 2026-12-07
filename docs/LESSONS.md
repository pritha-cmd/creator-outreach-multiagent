# Lessons Learned

## What real data changed

1. **Discovery moved from channel search to video search with follower prefilter**
   - What happened in a real run: Initial channel-name discovery returned 15 channels with `0` qualified (`out/run_20261205_172859_969357.json`), dominated by tiny or brand channels.
   - What changed: Discovery switched to `search.list` (`type=video`, 90-day active window, mapped `regionCode`), ranking channels by matching video count and prefiltering follower bounds before fetching recent uploads (`out/run_20261205_174800_278708.json` reached `10` in range from `47` candidates, qualifying `2`).
   - Guarded by: `src/tools/youtube_search.py` and `tests/test_phase5_7.py`.

2. **Every stage reports `reasoning_source` and masked `fallback_reason`**
   - What happened in a real run: Early LLM failures (such as `401` auth errors and client signature mismatches) fell back silently without surfacing why heuristic scoring ran.
   - What changed: Added explicit `reasoning_source` (`"LLM"`, `"HEURISTIC_FALLBACK"`, `"DETERMINISTIC_RULE"`) and masked `fallback_reason` across evaluation, content intelligence, personalization, query expansion, and run reports (`src/services/llm_service.py`, `src/models/schemas.py`).
   - Guarded by: `tests/test_phase4_5_llm_and_safety.py`.

3. **Mock and test deliveries are separated from real `SENT` counts**
   - What happened in a real run: Simulated mock sends and test-recipient redirects previously risked conflating dry-run/test activity with real creator outreach.
   - What changed: Delivery tracking separates `SIMULATED_SENT` (`mock`), `TEST_SENT` (`test_recipient_email` safety redirect), and real `SENT` (`allow_real_outreach="yes-send-to-creators"`), never marking creators as contacted in mock or test modes (`src/agents/outreach_agent.py`, `src/orchestrator/graph.py`).
   - Guarded by: `tests/test_phase5_9_1.py` and `tests/test_phase6_2.py`.

4. **Regex-extracted emails use `FOUND_PUBLIC` instead of "verified"**
   - What happened in a real run: Emails scraped via regex from YouTube descriptions were labelled as "verified", overstating unconfirmed text extraction.
   - What changed: Renamed email status to `EmailStatus.FOUND_PUBLIC` (`src/models/schemas.py`), relabelled inferred names to `Name (model-inferred)`, and separated contact links from non-contact website links (`other_links`).
   - Guarded by: `tests/test_phase5_9.py`.

5. **Creator names are model-inferred and `null` falls back to `"Hi there,"`**
   - What happened in a real run: Using the first word of a channel title produced awkward salutations (`"Hi Beauty,"`) when channel titles were brand names or decorated with emoji.
   - What changed: `ContentIntelligenceAgent` extracts a nullable `display_name` (`name_source="LLM"`) only when a real person's name is clear; otherwise outreach greetings fall back to `"Hi there,"` (`src/agents/personalization_agent.py`).
   - Guarded by: `tests/test_phase5_8.py`.

6. **Deterministic follower and ER gates run first and cannot be overridden**
   - What happened in a real run: Unchecked LLM scores could push borderline or low-engagement candidates across `REVIEW` / `FAIL` boundaries.
   - What changed: `EvaluationAgent.check_deterministic_gates` executes follower-bound and views-based ER checks first (`src/agents/evaluation_agent.py`), locking disqualifications before any LLM call runs.
   - Guarded by: `tests/test_phase5_5.py`.

7. **Draft provenance labels always follow the final text**
   - What happened in a real run: When a draft failed a grounding validator and fell back to the template, report metadata still carried an `[LLM DRAFT]` label for template wording.
   - What changed: `PersonalizationAgent` sets `reasoning_source="HEURISTIC_FALLBACK"` and `draft_label="TEMPLATE DRAFT (no LLM used)"` whenever the final text comes from template fallback (`src/agents/personalization_agent.py`).
   - Guarded by: `tests/test_phase6.py`.

8. **Repeat runs report majority vote and score spreads across thresholds**
   - What happened in a real run: Single-repeat gateway evaluation reported `91.7%` agreement (`evals/results/eval_20261206_194643.json`), while 3 repeats revealed `66.7%` stability (`4` unstable creators within `0.5` of `4.0` or `7.0`), `75.0%` majority-vote agreement, `largest_score_spread = 1.5`, and `mean_abs_score_diff = 0.528` (`evals/results/eval_20261207_120300.json`).
   - What changed: `scripts/eval_run.py` reports per-repeat agreement, majority vote (ties toward `REVIEW`), threshold proximity, flip classes, and score spread, wrapped in local-only `evals/gravity_agent/`.
   - Guarded by: `tests/test_phase6_6.py` and `tests/test_phase6_7.py`.

9. **Evaluation harness classifies errors, stops early, and excludes fallbacks**
   - What happened during development: Free-tier OpenRouter models failed with upstream `429` rate limits and then a provider `403` (observed during development; saved JSONs in `evals/results/` are gateway runs).
   - What changed: `LLMService` classifies HTTP status/metadata (`DAILY_LIMIT`, `MINUTE_LIMIT`, `PROVIDER_ERROR`, `AUTH_ERROR`, `UNSUPPORTED_PARAMETER`, `PARSE_ERROR`), applies class-specific retry caps, and `scripts/eval_run.py` adds preflight, a 3-failure circuit breaker, resume caching, and refuses to count `HEURISTIC_FALLBACK` results in `agreement_pct`.
   - Guarded by: `tests/test_phase6_3.py` and `tests/test_phase6_4.py`.
