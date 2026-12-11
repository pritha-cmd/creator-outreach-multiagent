# LIMITATIONS.md — Known Constraints & Architectural Boundaries
## Creator Intelligence & Outreach Multi-Agent System

This document provides transparent technical documentation of external platform constraints, API boundaries, and intentional architectural safeguards.

---

## 1. Social Platform API Constraints

### 1.1 YouTube Data API v3
- **Quota Usage & Guard:** A `search.list` (`type=video`) call consumes 100 quota units; `channels.list`, `playlistItems.list`, and `videos.list` each consume 1 unit per call. By default, live discovery and handle capture are capped by `QUOTA_GUARD_LIMIT = 1500` units unless `--allow-high-quota` is passed.
  * *Fallback:* Fixture mode (`data_source=fixture`) uses the clearly labelled `FIXTURE_DATA` sample catalog for offline demos and tests; live mode never falls back silently to fixture data.
- **Rounded Subscriber Counts:** YouTube publicly rounds subscriber counts (for example, `45.2K`). Engagement metrics in this system compute views-based engagement across retrieved videos so subscriber rounding does not distort engagement gating, though `min_followers` / `max_followers` gates still read the API-reported subscriber count.
- **Hidden Subscriber Counts:** Channels with `hiddenSubscriberCount: true` return `None` for `follower_count`. Deterministic rules route hidden-subscriber channels to `REVIEW` rather than guessing.
- **Deprecated Dislike Counts:** YouTube deprecated public dislike counts in 2021. Engagement calculations use views, likes, and comments only (with `None` preserved when likes/comments are hidden).
- **No About-Tab External Links:** `channels.list` (`part=snippet,statistics,contentDetails`) exposes `snippet.description` and `statistics`, not About-tab external links. Link and public email extraction reads channel and recent video descriptions only, with zero HTML scraping.

### 1.2 YouTube-Only Discovery
- **Single Discovery Platform:** Only YouTube Data API v3 is queried. Instagram and other social platforms are not queried or scraped.
- **Linked Handles as Manual Options:** If a YouTube description lists an Instagram, X, Linktree, Beacons, or contact page URL, it is classified as a contact-type link in `manual_contact_options` (separate from non-contact website links in `other_links`) for human review.

---

## 2. Creator Contact & Email Discovery

### 2.1 ReCAPTCHA Barriers & Public Emails
- **Channel "View Email Address" Button:** YouTube gates its interactive email reveal button behind Google reCAPTCHA. This system never automates CAPTCHA solving or scrapes channel pages.
- **Description-Only Email Extraction:** Public emails are regex-extracted strictly from retrieved YouTube descriptions and marked `FOUND_PUBLIC` (not verified by deliverability or mail-server checks). When no email is present, `email_status` is set to `UNAVAILABLE` and `email` is `None`.

### 2.2 Manual Direct Message (DM) Boundary
- Creators without a public email are queued as `MANUAL_DM_REQUIRED` with `manual_contact_options` surfaced in the report; no automated email is ever attempted.

---

## 3. Large Language Model (LLM) Inference & Grounding

### 3.1 Rate Limits, Errors & Outage Policy
- **Fail-Closed Outage Behavior:** Temporary LLM outages or errors cause `EvaluationAgent` to invoke deterministic keyword fallback with `channel_type="unclear"`, intentionally routing all gate-passing candidates to `REVIEW` so nobody is pitched without semantic verification. `ContentIntelligenceAgent` and `PersonalizationAgent` likewise record `reasoning_source="HEURISTIC_FALLBACK"` and template labels (`TEMPLATE DRAFT (no LLM used)`) when falling back.
- **Deterministic Math Ownership:** LLMs never compute follower fit or engagement rates; deterministic Python gates run first and cannot be overridden by model scores.
- **Anchor Relevance Not Checked:** Grounding verifies that an anchor video exists, not that it fits the brand's category. In one live run a qualified creator's anchor was a hair-care video pitched to a skincare brief, so reviewers should read each draft.
- **Catalog & Offer Grounding:** `PersonalizationAgent` verifies anchor video titles/URLs, numeric counts, delimiters, and unbacked commercial terms (`validate_no_invented_offer_terms`) against retrieved evidence before staging any draft.

---

## 4. Human-in-the-Loop & Outreach Dispatch Safety

### 4.1 Multi-Layer Send Controls
- **Per-Draft Approval Gate:** Every draft requires `ApprovalStatus.APPROVED` from `human_review_node` (`gravity.ask()` when hosted, CLI review/answers locally); unapproved sends raise `UnauthorizedOutreachError`.
- **Simulated Mock Default:** `delivery_mode=mock` defaults to `MockSender`, recording `SIMULATED_SENT` without calling Gmail or any mail transport.
- **Live-Send Lock (`allow_real_outreach`):** In `delivery_mode=gravity` on `LIVE_API` data with `test_recipient_email` empty, `ApprovalAndOutreachAgent` refuses every draft (`BLOCKED_REAL_SEND_NOT_ENABLED`) unless `allow_real_outreach` is explicitly set to `"yes-send-to-creators"`. Fixture data is always blocked from live Gmail dispatch (`BLOCKED_FIXTURE_DATA`) unless redirected via `test_recipient_email` (`TEST_SENT`).
- **Gateway Tool Approval & Fallbacks:** Gmail delivery uses Gravity's MCP `gmail.send` and `gmail.draft` tools (no SMTP). Gateway declines or timeouts map to `NOT_APPROVED_AT_GATEWAY` / `APPROVAL_TIMEOUT` with `gmail.draft` fallback.
- **Duplicate Prevention:** Cross-campaign sends check SQLite (`is_creator_contacted`) before dispatch (`test_recipient_email` mode does not mark creators as contacted).

---

## 5. Runtime Storage Boundaries

### 5.1 Local vs Hosted Persistence
- **Local Runs:** Approvals, creator records, and outreach history persist in local SQLite (`data/creators.db`), alongside JSON/Markdown reports in `out/`.
- **Hosted Runs:** Designed to persist approvals and reviewer feedback in `gravity.memory` when hosted; version 1.0.2 was built on Gravity but no hosted run has happened, and later pushes failed at the build step (manifest-mismatch error, under investigation).
- **Local-Only Evaluation Agent:** `evals/gravity_agent/` reads external local files (`evals/labels.csv`, `evals/snapshots/`) and writes `evals/results/`; it is strictly local-only and cannot run hosted.
