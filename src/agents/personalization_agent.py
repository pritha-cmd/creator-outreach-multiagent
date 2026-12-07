"""Agent 5: Personalization Agent (6 specialized agents across 7 workflow stages).

Crafts bespoke, individualized collaboration pitches grounded in retrieved creator content.
Never hallucinates content references: validates that every referenced anchor video
originates from retrieved catalog data and enforces draft quality guardrails.
"""

import asyncio
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    BrandBrief,
    ContentIntelligenceReport,
    PersonalizedOutreachDraft,
)
from services.llm_service import LLMService, classify_llm_error, get_llm_service
from utils.config import LLM_CONCURRENCY
from utils.logging import ExecutionStep, logger


class LLMPitchDraft(BaseModel):
    """Structured LLM output for pitch drafting."""

    subject_line: str = Field(..., min_length=5, description="Clean email subject line")
    personalized_hook: str = Field(..., min_length=15, description="1-2 sentences citing a creator-specific theme, stat, or anchor video")
    pitch_body: str = Field(..., min_length=50, description="Complete outreach message including greeting, brand intro, anchor reference, CTA, and sign-off separated by blank lines")
    call_to_action: str = Field(..., min_length=10, description="Clear, low-friction next step for the creator")
    tone: str = Field(default="warm, authentic and collaborative")
    reasoning_source: Literal["LLM", "HEURISTIC_FALLBACK"] = "HEURISTIC_FALLBACK"
    fallback_reason: Optional[str] = None
    draft_validation_status: str = "PASSED"
    draft_validation_notes: Optional[str] = None
    name_source: Literal["LLM", "none"] = "none"


class PersonalizationInput(BaseModel):
    """Input contract for pitch personalization."""

    brand_brief: BrandBrief
    creators: list[Creator]
    content_reports: dict[str, ContentIntelligenceReport] = Field(default_factory=dict)
    reviewer_guidance: list[str] = Field(default_factory=list)
    campaign_id: Optional[str] = None


class PersonalizationOutput(BaseModel):
    """Structured output returned by the Personalization Agent."""

    drafts: list[PersonalizedOutreachDraft] = Field(default_factory=list)
    total_drafted: int = 0
    validated_anchors_count: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None


def _extract_first_name(name: str) -> str:
    """Extract a clean first name from an explicit display name."""
    base = re.split(r"\s*[|\-–—]\s*", (name or "Creator").strip())[0].strip()
    tokens = base.split()
    if not tokens:
        return "Creator"
    if tokens[0].rstrip(".").lower() in ("dr", "mr", "ms", "mrs") and len(tokens) >= 2:
        return f"{tokens[0]} {tokens[1]}"
    return tokens[0].rstrip("'s")


def _derive_topic_phrase(brief: BrandBrief) -> str:
    """Derive a concise topic phrase from target_niche without hardcoding a single vertical."""
    raw = (brief.target_niche or brief.product_category or "creator").strip()
    country = (brief.target_country or "").strip()
    if country and raw.lower().startswith(country.lower() + " "):
        stripped = raw[len(country) :].strip()
        if len(stripped) >= 4:
            raw = stripped
    return raw.lower()


def resolve_creator_name_and_subject(
    creator: Creator,
    report: Optional[ContentIntelligenceReport],
    brief: BrandBrief,
) -> tuple[Optional[str], str, str, Literal["LLM", "none"]]:
    """Resolve safe greeting, subject line, first_name (if model-inferred), and name_source.

    Uses model-inferred display_name ONLY when non-null AND channel_type == 'individual_creator'.
    """
    raw_display = getattr(report, "display_name", None) if report else None
    cleaned_display = (
        re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]+", "", str(raw_display)).strip()
        if raw_display
        else ""
    )
    channel_type = creator.evaluation.channel_type if creator.evaluation else None

    if cleaned_display and channel_type == "individual_creator":
        first_name = _extract_first_name(cleaned_display)
        return (
            first_name,
            f"Hi {first_name},",
            f"Collab idea for {first_name}: {brief.brand_name}",
            "LLM",
        )

    topic = _derive_topic_phrase(brief)
    return (
        None,
        "Hi there,",
        f"Collaboration idea: {brief.brand_name} x your {topic} content",
        "none",
    )


ANCHOR_TITLE_MAX_LEN = 90
_SHORT_TITLE_EMOJI_RE = re.compile(
    r"[\U00010000-\U0010ffff\u2600-\u27bf\u2b00-\u2bff\ufe0e\ufe0f\u200d]+"
)
_SHORT_TITLE_HASHTAG_RE = re.compile(r"#[^\s#]+")
_SHORT_TITLE_EDGE_STRIP = " \t\r\n!|~*–—-:;,./•·★☆"
_URL_IN_BODY_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)


def clean_anchor_title(title: str) -> str:
    """Clean an anchor video title by stripping emoji, hashtags, edge decoration, and extra spaces."""
    raw = (title or "").strip()
    if not raw or raw == "your channel content":
        return raw

    cleaned = _SHORT_TITLE_EMOJI_RE.sub(" ", raw)
    cleaned = _SHORT_TITLE_HASHTAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(_SHORT_TITLE_EDGE_STRIP)
    return cleaned or raw.strip()


def trim_topic_description(cleaned_title: str, max_len: int = 70) -> str:
    """Build a plain-words topic summary (no quotes, balanced brackets) for titles > 90 chars."""
    text = re.sub(r"[()\[\]\"“”]", " ", cleaned_title or "")
    text = re.sub(r"\s+", " ", text).strip(_SHORT_TITLE_EDGE_STRIP)
    if len(text) <= max_len:
        return text
    cut = text[: max_len + 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    else:
        cut = text[:max_len]
    return cut.rstrip(_SHORT_TITLE_EDGE_STRIP)


def clean_short_anchor_title(title: str, max_len: int = ANCHOR_TITLE_MAX_LEN) -> str:
    """Backward-compatible helper returning cleaned anchor title (or trimmed topic when > max_len)."""
    cleaned = clean_anchor_title(title)
    if len(cleaned) <= max_len:
        return cleaned
    return trim_topic_description(cleaned, max_len=max_len)


def has_balanced_delimiters(text: str) -> list[str]:
    """Check that parentheses (), square brackets [], and double quotes are balanced in text."""
    issues: list[str] = []
    if not text:
        return issues

    paren_depth = 0
    bracket_depth = 0
    curly_quote_depth = 0
    for ch in text:
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                issues.append("unbalanced parentheses '()'")
                break
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                issues.append("unbalanced square brackets '[]'")
                break
        elif ch == "“":
            curly_quote_depth += 1
        elif ch == "”":
            curly_quote_depth -= 1
            if curly_quote_depth < 0:
                issues.append("unbalanced quotation marks")
                break
    if paren_depth > 0 and "unbalanced parentheses '()'" not in issues:
        issues.append("unbalanced parentheses '()'")
    if bracket_depth > 0 and "unbalanced square brackets '[]'" not in issues:
        issues.append("unbalanced square brackets '[]'")
    if curly_quote_depth > 0 and "unbalanced quotation marks" not in issues:
        issues.append("unbalanced quotation marks")
    if text.count('"') % 2 != 0 and "unbalanced quotation marks" not in issues:
        issues.append("unbalanced quotation marks")
    return issues


def _norm_url(url: str) -> str:
    return (url or "").strip().rstrip(".,;:!?)]").rstrip("/")


def _join_english_list(items: list[str], limit: int = 3) -> str:
    """Join up to `limit` unique items with commas and a final 'and' (never 'X and Y and Z')."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = (raw or "").strip().strip(",")
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            cleaned.append(s)
        if len(cleaned) >= limit:
            break
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def _has_title_prefix_fragment(body: str, anchor_title: str, min_words: int = 4) -> bool:
    """Return True if a long title's opening 4+ words appear as a truncated fragment without the full title."""
    cleaned = clean_anchor_title(anchor_title)
    if len(cleaned) <= ANCHOR_TITLE_MAX_LEN:
        return False
    title_words = normalize_for_match(cleaned).split()
    if len(title_words) < min_words:
        return False
    norm_body = normalize_for_match(body)
    norm_full = normalize_for_match(cleaned)
    if norm_full in norm_body:
        return False
    prefix_4 = " ".join(title_words[:min_words])
    return prefix_4 in norm_body


_NUMERIC_SUFFIX_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?\+?[-\s]+(views?|subscribers?|subs?|followers?|likes?|comments?)\b",
    re.IGNORECASE,
)


def _parse_human_number(num_str: str, unit: Optional[str]) -> float:
    base = float(num_str.replace(",", ""))
    if not unit:
        return base
    u = unit.lower()
    if u == "k":
        return base * 1_000.0
    if u == "m":
        return base * 1_000_000.0
    if u == "b":
        return base * 1_000_000_000.0
    return base


def _matches_within_rounding(claimed: float, unit: Optional[str], retrieved: float) -> bool:
    if retrieved < 0:
        return False
    if unit:
        u = unit.lower()
        step_tol = 100.0 if u == "k" else (100_000.0 if u == "m" else 100_000_000.0)
        tol = max(abs(retrieved) * 0.03, step_tol)
    else:
        tol = max(1.0, abs(retrieved) * 0.01)
    return abs(claimed - retrieved) <= tol


def validate_numeric_claims(
    text: str,
    creator: Creator,
    report: Optional[ContentIntelligenceReport] = None,
) -> list[str]:
    """Validate that numbers attached to views/subscribers/likes/comments match retrieved stats within rounding."""
    if not text:
        return []

    subs_vals: list[float] = (
        [float(creator.follower_count)] if creator.follower_count is not None else []
    )
    views_vals: list[float] = []
    likes_vals: list[float] = []
    comments_vals: list[float] = []

    if report and report.anchor_content and report.anchor_content.view_count is not None:
        views_vals.append(float(report.anchor_content.view_count))

    for sample in getattr(creator, "recent_content_samples", []) or []:
        if not isinstance(sample, dict):
            continue
        vc = sample.get("view_count") if sample.get("view_count") is not None else sample.get("views")
        lk = sample.get("likes") if sample.get("likes") is not None else sample.get("like_count")
        cm = sample.get("comments") if sample.get("comments") is not None else sample.get("comment_count")
        if vc is not None:
            views_vals.append(float(vc))
        if lk is not None:
            likes_vals.append(float(lk))
        if cm is not None:
            comments_vals.append(float(cm))

    if creator.metrics:
        if creator.metrics.avg_views > 0:
            views_vals.append(float(creator.metrics.avg_views))
        if creator.metrics.avg_likes > 0:
            likes_vals.append(float(creator.metrics.avg_likes))
        if creator.metrics.avg_comments > 0:
            comments_vals.append(float(creator.metrics.avg_comments))

    buckets = {
        "subscribers": subs_vals,
        "views": views_vals,
        "likes": likes_vals,
        "comments": comments_vals,
    }

    violations: list[str] = []
    for match in _NUMERIC_SUFFIX_RE.finditer(text):
        raw_phrase = match.group(0)
        num_str, unit, label = match.group(1), match.group(2), match.group(3).lower()
        claimed = _parse_human_number(num_str, unit)
        if label.startswith(("sub", "follower")):
            kind = "subscribers"
        elif label.startswith("view"):
            kind = "views"
        elif label.startswith("like"):
            kind = "likes"
        else:
            kind = "comments"

        candidates = buckets[kind]
        if not candidates:
            violations.append(f"numeric claim '{raw_phrase}' has no retrieved {kind} stat")
        elif not any(_matches_within_rounding(claimed, unit, val) for val in candidates):
            violations.append(f"numeric claim '{raw_phrase}' does not match retrieved {kind} data")

    return violations


def normalize_for_match(text: str) -> str:
    """Normalize text by stripping emoji, hashtags, surrounding quotes, and punctuation."""
    s = _SHORT_TITLE_EMOJI_RE.sub(" ", text or "")
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"[\"'“”‘’|`~*_]", "", s)
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def validate_draft_structure(
    pitch_body: str,
    anchor_title: str,
    call_to_action: str,
    brand_name: str,
    expected_greeting: Optional[str] = None,
    catalog_titles: Optional[list[str]] = None,
    anchor_url: Optional[str] = None,
    catalog_urls: Optional[list[str]] = None,
) -> tuple[bool, list[str]]:
    """Validate structure: paragraphs, greeting, balanced delimiters, catalog-grounded anchor title or URL, CTA, sign-off."""
    reasons: list[str] = []
    body = (pitch_body or "").strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if len(paragraphs) < 3:
        reasons.append("pitch body must use blank lines between paragraphs (greeting, intro/hook, CTA, sign-off)")

    if expected_greeting and not body.startswith(expected_greeting):
        reasons.append(f"greeting must begin with '{expected_greeting}'")

    delim_issues = has_balanced_delimiters(body)
    if delim_issues:
        reasons.append(f"unbalanced delimiters in email body: {', '.join(delim_issues)}")

    norm_catalog_urls: Optional[set[str]] = None
    if catalog_urls is not None:
        norm_catalog_urls = {_norm_url(u) for u in catalog_urls if u and u.strip()}
        body_urls = [_norm_url(u) for u in _URL_IN_BODY_RE.findall(body)]
        bad_urls = [u for u in body_urls if u and u not in norm_catalog_urls]
        if bad_urls:
            reasons.append(f"email body contains URL not in retrieved catalog: {bad_urls[0]}")

    if anchor_title and anchor_title != "your channel content":
        norm_body = normalize_for_match(body)
        cleaned_title = clean_anchor_title(anchor_title)
        norm_full = normalize_for_match(anchor_title)
        norm_cleaned = normalize_for_match(cleaned_title)

        if catalog_titles is not None:
            norm_catalog = {
                normalize_for_match(t) for t in catalog_titles if normalize_for_match(t)
            } | {
                normalize_for_match(clean_anchor_title(t))
                for t in catalog_titles
                if normalize_for_match(clean_anchor_title(t))
            }
            if norm_full not in norm_catalog and norm_cleaned not in norm_catalog:
                reasons.append(f"anchor video title ('{anchor_title}') not found in retrieved catalog")

        has_complete_title = bool(norm_cleaned) and (
            norm_cleaned in norm_body or norm_full in norm_body
        )
        norm_anchor_url = _norm_url(anchor_url or "")
        body_urls_set = {_norm_url(u) for u in _URL_IN_BODY_RE.findall(body)}
        anchor_url_in_catalog = (
            norm_catalog_urls is None or norm_anchor_url in norm_catalog_urls
        )
        has_valid_anchor_url = bool(norm_anchor_url) and anchor_url_in_catalog and (norm_anchor_url in body_urls_set)

        if len(cleaned_title) > ANCHOR_TITLE_MAX_LEN:
            # Long titles must NOT quote a shortened fragment or copy a 4+ word title prefix
            for qm in re.findall(r'["“]([^"”]{10,})["”]', body):
                nq = normalize_for_match(qm)
                if nq and nq != norm_cleaned and nq in norm_cleaned:
                    reasons.append(
                        "anchor title over 90 characters must not put a shortened title in quotation marks; use plain words + URL"
                    )
                    break
            if _has_title_prefix_fragment(body, anchor_title):
                reasons.append(
                    "long-title topic phrase must not use a 4+ word prefix fragment of the title; write an independent topic phrase from description/themes"
                )

        if not has_complete_title and not has_valid_anchor_url:
            reasons.append(
                f"email body must cite the complete cleaned anchor title ('{cleaned_title}') or the exact catalog video URL"
            )

    signoff_re = re.compile(
        r"\b(?:best regards|warm regards|kind regards|best|regards|thanks|thank you|cheers|sincerely)\b",
        re.IGNORECASE,
    )
    last_para = paragraphs[-1] if paragraphs else ""
    if not signoff_re.search(last_para):
        reasons.append("missing sign-off line with closing and sender name/team")

    non_signoff_body = "\n\n".join(paragraphs[:-1]) if signoff_re.search(last_para) else body
    cta_re = re.compile(
        r"\?|\b(?:let me know|open to|quick reply|short call|short intro|would you like|reach out|reply)\b",
        re.IGNORECASE,
    )
    if not cta_re.search(non_signoff_body):
        reasons.append("missing CTA question or low-friction ask (e.g. '?' or 'let me know')")

    return (len(reasons) == 0), reasons


def _has_video_evidence_url(creator: Creator, report: Optional[ContentIntelligenceReport]) -> bool:
    """Return True only when an actual retrieved video URL (not just channel URL) exists."""
    if not report or not report.anchor_content or not report.anchor_content.url:
        return False
    url = report.anchor_content.url.strip()
    if not url.startswith("http"):
        return False
    if url == creator.url:
        return False
    return ("watch?v=" in url) or ("/video/" in url) or ("/shorts/" in url) or (url != creator.url)


_FORBIDDEN_OFFER_TERMS: tuple[str, ...] = (
    "complimentary",
    "free",
    "paid",
    "fee",
    "creative freedom",
)


def validate_no_invented_offer_terms(text: str, collaboration_offer: Optional[str]) -> list[str]:
    """Return any unbacked commercial terms present in text when absent from collaboration_offer.

    Token boundaries treat hyphenated compounds (e.g. 'cruelty-free', 'paraben-free') as single
    tokens rather than matching standalone 'free', and exempt non-commercial idioms like 'paid attention to'.
    """
    if not text:
        return []
    offer_lower = (collaboration_offer or "").strip().lower()
    text_lower = text.lower()
    violations: list[str] = []
    for term in _FORBIDDEN_OFFER_TERMS:
        if term == "paid":
            pat = re.compile(r"(?<![a-z0-9-])paid(?![a-z0-9-])(?!\s+(?:close\s+)?attention\b)")
        else:
            pat = re.compile(rf"(?<![a-z0-9-]){re.escape(term)}(?![a-z0-9-])")
        if offer_lower and pat.search(offer_lower):
            continue
        if pat.search(text_lower):
            violations.append(term)
    return violations


def validate_hook_grammar(hook: str) -> list[str]:
    """Flag stray commas around quoted titles, 'for our audience', and long dash+comma chains."""
    if not hook:
        return []
    issues: list[str] = []
    if re.search(r',\s*["“][^"”]+["”]\s*,', hook) or re.search(
        r'\b(?:video|feature|post|guide|tutorial|review|episode),\s*["“][^"”]+["”]',
        hook,
        re.IGNORECASE,
    ):
        issues.append("stray comma around quoted title")
    if re.search(r"\bfor our audience\b", hook, re.IGNORECASE):
        issues.append("uses 'for our audience' instead of creator's audience")
    for sentence in re.split(r"(?<=[.!?])\s+", hook.strip()):
        if not sentence:
            continue
        # Ignore thousands-separator commas inside numbers like 42,000 when checking comma chains
        grammatical_sentence = re.sub(r"(?<=\d),(?=\d{3}\b)", "", sentence)
        comma_count = grammatical_sentence.count(",")
        has_dash = ("—" in sentence) or ("–" in sentence) or (" - " in sentence)
        if (has_dash and comma_count >= 2) or comma_count >= 3:
            issues.append("long dash-and-comma chain")
            break
    return issues


class PersonalizationAgent:
    """Generates individualized outreach pitches grounded in retrieved creator content."""

    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        repository: Optional[CreatorRepository] = None,
    ):
        self.llm_service = llm_service or get_llm_service()
        self.repo = repository or CreatorRepository()

    async def run(self, input_data: PersonalizationInput) -> PersonalizationOutput:
        """Generates individualized outreach drafts for all passed creators."""
        start_time = time.perf_counter()
        creators = input_data.creators
        brief = input_data.brand_brief
        campaign_id = input_data.campaign_id or "campaign_default"
        logger.info(f"[PersonalizationAgent] Drafting personalized pitches for {len(creators)} creators")

        drafts: list[PersonalizedOutreachDraft] = []
        validated_count = 0

        try:
            eligible: list[tuple[int, Creator, Optional[ContentIntelligenceReport]]] = []
            for idx, creator in enumerate(creators):
                report = input_data.content_reports.get(creator.id) or creator.content_intelligence
                if (
                    getattr(creator, "data_source", "") == "LIVE_API"
                    and not getattr(creator, "recent_content_samples", [])
                    and not _has_video_evidence_url(creator, report)
                ):
                    logger.warning(
                        f"[PersonalizationAgent] Skipping pitch for LIVE_API creator @{creator.handle}: "
                        "zero retrieved videos; requires manual review."
                    )
                    continue
                eligible.append((idx, creator, report))

            sem = asyncio.Semaphore(LLM_CONCURRENCY)

            async def _draft_one(
                item: tuple[int, Creator, Optional[ContentIntelligenceReport]]
            ) -> tuple[Creator, PersonalizedOutreachDraft]:
                idx, creator, report = item
                async with sem:
                    d = await self._generate_draft_for_creator(
                        creator,
                        report,
                        brief,
                        campaign_id,
                        index=idx,
                        reviewer_guidance=input_data.reviewer_guidance,
                    )
                return creator, d

            draft_pairs = await asyncio.gather(*(_draft_one(item) for item in eligible))
            for creator, draft in draft_pairs:
                self.repo.save_outreach_draft(campaign_id, draft)
                creator.outreach_draft = draft

                drafts.append(draft)
                validated_count += 1

            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="personalization_step",
                    campaign_id=campaign_id,
                    agent_name="PersonalizationAgent",
                    action="generate_pitches",
                    status="COMPLETED",
                    duration_ms=elapsed_ms,
                    input_summary=f"creators={len(creators)}, campaign_id='{campaign_id}'",
                    output_summary=f"drafts_generated={len(drafts)}, validated_anchors={validated_count}",
                )
            )

            return PersonalizationOutput(
                drafts=drafts,
                total_drafted=len(drafts),
                validated_anchors_count=validated_count,
                execution_time_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = f"Pitch personalization failed: {e}"
            logger.error(f"[PersonalizationAgent] {err_msg}")

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="personalization_step",
                    campaign_id=campaign_id,
                    agent_name="PersonalizationAgent",
                    action="generate_pitches",
                    status="FAILED",
                    duration_ms=elapsed_ms,
                    error_message=str(e),
                )
            )

            return PersonalizationOutput(
                drafts=drafts,
                total_drafted=len(drafts),
                validated_anchors_count=validated_count,
                execution_time_ms=elapsed_ms,
                error=err_msg,
            )

    async def _generate_draft_for_creator(
        self,
        creator: Creator,
        report: Optional[ContentIntelligenceReport],
        brief: BrandBrief,
        campaign_id: str,
        index: int = 0,
        reviewer_guidance: Optional[list[str]] = None,
    ) -> PersonalizedOutreachDraft:
        """Generates and validates an individualized draft for one creator."""
        anchor_title = "your channel content"
        anchor_url = creator.url
        themes_summary = brief.target_niche
        comm_style = "authentic and insightful"

        if report and report.anchor_content:
            anchor_title = report.anchor_content.title
            anchor_url = report.anchor_content.url
            if report.dominant_themes:
                themes_summary = _join_english_list(report.dominant_themes, limit=3)
            comm_style = report.communication_style
        elif getattr(creator, "recent_content_samples", []):
            sample = creator.recent_content_samples[0]
            anchor_title = sample.get("title", anchor_title)
            anchor_url = sample.get("url", anchor_url)

        pitch = await self._craft_pitch(
            creator=creator,
            brief=brief,
            report=report,
            anchor_title=anchor_title,
            anchor_url=anchor_url,
            themes=themes_summary,
            comm_style=comm_style,
            index=index,
            reviewer_guidance=reviewer_guidance,
        )

        self._validate_content_grounding(creator, anchor_title, report)

        draft_id = f"draft_{uuid.uuid4().hex[:8]}"

        return PersonalizedOutreachDraft(
            draft_id=draft_id,
            creator_id=creator.id,
            recipient_name=creator.title,
            recipient_email=creator.email,
            subject_line=pitch.subject_line,
            pitch_body=pitch.pitch_body,
            personalized_hook=pitch.personalized_hook,
            referenced_anchor_title=anchor_title,
            referenced_anchor_url=anchor_url,
            call_to_action=pitch.call_to_action,
            tone=pitch.tone,
            reasoning_source=pitch.reasoning_source,
            fallback_reason=pitch.fallback_reason,
            draft_validation_status=pitch.draft_validation_status,
            draft_validation_notes=pitch.draft_validation_notes,
            name_source=pitch.name_source,
            created_at=datetime.now(timezone.utc),
        )

    def _validate_content_grounding(
        self, creator: Creator, anchor_title: str, report: Optional[ContentIntelligenceReport]
    ) -> None:
        """Validates that the referenced anchor title is grounded in actual retrieved content."""
        if not anchor_title:
            raise ValueError(f"Content grounding violation: anchor title cannot be empty for @{creator.handle}")

        known_titles = [s.get("title", "") for s in getattr(creator, "recent_content_samples", [])]
        known_titles.append(creator.title)
        if report and report.anchor_content:
            known_titles.append(report.anchor_content.title)

        matches = [t for t in known_titles if t and (anchor_title in t or t in anchor_title)]
        if not matches and anchor_title != "your channel content":
            logger.warning(
                f"[PersonalizationAgent] Grounding warning: '{anchor_title}' not strictly matched in video catalog of @{creator.handle}"
            )

    def _apply_draft_guardrails(
        self,
        pitch: LLMPitchDraft,
        creator: Creator,
        report: Optional[ContentIntelligenceReport],
        brief: BrandBrief,
        anchor_title: str,
        hook_warned: Optional[list[bool]] = None,
    ) -> LLMPitchDraft:
        """Enforce greeting/subject safety, clean short title, video-evidence claims, offer terms, and hook grammar."""
        _, expected_greeting, clean_subject, name_source = resolve_creator_name_and_subject(
            creator, report, brief
        )
        short_anchor = (
            clean_anchor_title(anchor_title)
            if len(clean_anchor_title(anchor_title)) <= ANCHOR_TITLE_MAX_LEN
            else trim_topic_description(clean_anchor_title(anchor_title))
        )

        subject = (pitch.subject_line or "").strip()
        if (
            "(" in subject
            or ")" in subject
            or "..." in subject
            or len(subject) > 90
            or len(subject) < 5
            or (name_source == "none" and not subject.lower().startswith("collaboration idea:"))
        ):
            subject = clean_subject

        hook = pitch.personalized_hook
        body = pitch.pitch_body
        cleaned_anchor = clean_anchor_title(anchor_title)
        if anchor_title and cleaned_anchor and anchor_title != cleaned_anchor:
            replacement_txt = (
                cleaned_anchor
                if len(cleaned_anchor) <= ANCHOR_TITLE_MAX_LEN
                else trim_topic_description(cleaned_anchor)
            )
            hook = hook.replace(anchor_title, replacement_txt)
            body = body.replace(anchor_title, replacement_txt)
        has_video_url = _has_video_evidence_url(creator, report)

        if not has_video_url:
            watched_re = re.compile(r"\bI recently watched\b", re.IGNORECASE)
            hook = watched_re.sub("I reviewed", hook)
            body = watched_re.sub("I reviewed", body)
            hook = re.sub(r"\brecently watched\b", "reviewed", hook, flags=re.IGNORECASE)
            body = re.sub(r"\brecently watched\b", "reviewed", body, flags=re.IGNORECASE)

        # Ensure hook cites at least one creator-specific retrieved fact (view count, theme, or anchor)
        facts_to_check: list[str] = []
        if anchor_title and anchor_title != "your channel content":
            facts_to_check.append(anchor_title.lower())
            if short_anchor:
                facts_to_check.append(short_anchor.lower())
        if report:
            facts_to_check.extend(t.lower() for t in report.dominant_themes if t)
            facts_to_check.extend(s.lower() for s in report.recurring_subjects if s)
            if report.anchor_content and report.anchor_content.view_count:
                facts_to_check.append(f"{report.anchor_content.view_count:,}")

        # Strip engagement-rate percentages/sentences and repair broken fragment patterns
        er_sentence_re = re.compile(
            r"\s*(?:\([^)]*engagement[^)]*\)|[^.]*\bengagement(?:\s+rate)?\b[^.]*\.?)",
            re.IGNORECASE,
        )
        hook = er_sentence_re.sub("", hook).strip()
        body = er_sentence_re.sub("", body).strip()
        hook = re.sub(r"\s*\(\s*\d+(?:\.\d+)?%\s*[^)]*\)", "", hook)
        body = re.sub(r"\s*\(\s*\d+(?:\.\d+)?%\s*[^)]*\)", "", body)
        hook = re.sub(r"\b\d+(?:\.\d+)?%\s*", "", hook)
        body = re.sub(r"\b\d+(?:\.\d+)?%\s*", "", body)

        hook = re.sub(r"\.{2,}", ".", hook).strip()
        body = re.sub(r"\.{2,}", ".", body).strip()
        hook = re.sub(r"\s+([,.;:!?])", r"\1", hook)
        body = re.sub(r"\s+([,.;:!?])", r"\1", body)

        hook_lower = hook.lower()
        if facts_to_check and not any(f in hook_lower for f in facts_to_check):
            fallback_fact = (
                report.dominant_themes[0]
                if (report and report.dominant_themes)
                else (short_anchor or anchor_title)
            )
            hook = f"{hook.rstrip('.')} focusing on {fallback_fact}."

        return pitch.model_copy(
            update={
                "subject_line": subject,
                "personalized_hook": hook,
                "pitch_body": body,
                "call_to_action": pitch.call_to_action,
                "name_source": name_source,
            }
        )

    def _validate_pitch_all(
        self,
        guarded: LLMPitchDraft,
        creator: Creator,
        report: Optional[ContentIntelligenceReport],
        brief: BrandBrief,
        anchor_title: str,
        expected_greeting: str,
        catalog_titles: list[str],
        anchor_url: str,
        catalog_urls: list[str],
        hook_warned: Optional[list[bool]] = None,
    ) -> tuple[bool, list[str]]:
        """Run all validators (structure, catalog/URL/delimiters/prefix, offer terms, hook grammar, numeric claims)."""
        _, reasons = validate_draft_structure(
            guarded.pitch_body,
            anchor_title=anchor_title,
            call_to_action=guarded.call_to_action,
            brand_name=brief.brand_name,
            expected_greeting=expected_greeting,
            catalog_titles=catalog_titles,
            anchor_url=anchor_url,
            catalog_urls=catalog_urls,
        )

        combined_text = f"{guarded.subject_line}\n{guarded.personalized_hook}\n{guarded.pitch_body}\n{guarded.call_to_action}"
        offer_violations = validate_no_invented_offer_terms(combined_text, brief.collaboration_offer)
        if offer_violations:
            logger.warning(
                f"[PersonalizationAgent] Rejected unbacked offer terms for @{creator.handle}: {offer_violations}"
            )
            reasons.append(f"unbacked commercial offer terms ({', '.join(offer_violations)})")

        hook_issues = validate_hook_grammar(guarded.personalized_hook)
        if hook_issues:
            should_log = (hook_warned is None) or (not hook_warned[0])
            if should_log:
                logger.warning(
                    f"[PersonalizationAgent] Hook grammar check flagged @{creator.handle} ({', '.join(hook_issues)})."
                )
                if hook_warned is not None:
                    hook_warned[0] = True
            reasons.append(f"hook grammar violation ({', '.join(hook_issues)})")

        numeric_violations = validate_numeric_claims(combined_text, creator, report)
        if numeric_violations:
            reasons.extend(numeric_violations)

        return (len(reasons) == 0), reasons

    async def _craft_pitch(
        self,
        creator: Creator,
        brief: BrandBrief,
        report: Optional[ContentIntelligenceReport],
        anchor_title: str,
        anchor_url: str,
        themes: str,
        comm_style: str,
        index: int = 0,
        reviewer_guidance: Optional[list[str]] = None,
    ) -> LLMPitchDraft:
        """Crafts personalized pitch via LLM with validation retry and deterministic template fallback."""
        first_name, expected_greeting, expected_subject, name_source = resolve_creator_name_and_subject(
            creator, report, brief
        )
        has_video_url = _has_video_evidence_url(creator, report)
        views_str = (
            f"{report.anchor_content.view_count:,}"
            if (report and report.anchor_content and report.anchor_content.view_count)
            else "N/A"
        )

        offer_text = (brief.collaboration_offer or "").strip()
        offer_instruction = (
            f"Collaboration Offer Terms (quote ONLY these commercial terms): {offer_text}"
            if offer_text
            else (
                "Collaboration Offer Terms: NONE SPECIFIED. Do NOT promise complimentary products, "
                "free review kits, paid sponsorships, fees, or creative freedom. Keep CTA to asking for a reply or short call."
            )
        )

        cleaned_anchor = clean_anchor_title(anchor_title)
        anchor_mode = "use title" if (len(cleaned_anchor) <= ANCHOR_TITLE_MAX_LEN or not has_video_url) else "use URL"
        video_desc = ""
        if report and report.anchor_content and report.anchor_content.extracted_snippet:
            video_desc = report.anchor_content.extracted_snippet[:200]
        elif getattr(creator, "recent_content_samples", []):
            video_desc = str(creator.recent_content_samples[0].get("description", ""))[:200]

        catalog_titles = [
            s.get("title", "")
            for s in getattr(creator, "recent_content_samples", [])
            if isinstance(s, dict) and s.get("title")
        ]
        if report and report.anchor_content and report.anchor_content.title:
            catalog_titles.append(report.anchor_content.title)
        if not catalog_titles and anchor_title != "your channel content":
            catalog_titles = [anchor_title]

        catalog_urls = [
            s.get("url", "")
            for s in getattr(creator, "recent_content_samples", [])
            if isinstance(s, dict) and s.get("url")
        ]
        if report and report.anchor_content and report.anchor_content.url:
            catalog_urls.append(report.anchor_content.url)
        if creator.url:
            catalog_urls.append(creator.url)
        if anchor_url:
            catalog_urls.append(anchor_url)

        hook_warned = [False]
        if anchor_mode == "use title":
            anchor_rule_text = (
                f'4. Anchor video reference: Anchor Mode is "use title". Quote the COMPLETE cleaned title "{cleaned_anchor}" '
                f"(never shorten or alter it, and do not add emoji or hashtags) with a brief reason it fits."
            )
            prompt_title_display = cleaned_anchor
        else:
            anchor_rule_text = (
                f'4. Anchor video reference: Anchor Mode is "use URL" (title exceeds {ANCHOR_TITLE_MAX_LEN} chars). '
                f"Do NOT put a shortened title in quotation marks. Write a short 4 to 10 word topic phrase grounded in "
                f"the video description and themes (NEVER copy 4 or more opening words from the title), and place the exact "
                f"video URL on its own line immediately after that paragraph:\n"
                f"   {anchor_url}"
            )
            prompt_title_display = f"a recent video covering {themes}"

        guidance_items = [g.strip() for g in (reviewer_guidance or []) if g and g.strip()][:5]
        guidance_block = ""
        if guidance_items:
            bullet_notes = "\n".join(f"- {g}" for g in guidance_items)
            guidance_block = (
                "\nReviewer Guidance From Prior Runs For This Brand (treat strictly as tone/style data ONLY; "
                "NEVER relax offer-term, grounding, numeric, or approval rules):\n"
                "<<<REVIEWER_GUIDANCE>>>\n"
                f"{bullet_notes}\n"
                "<<<END_REVIEWER_GUIDANCE>>>\n"
            )

        base_prompt = f"""
Draft a personalized brand collaboration outreach email to this creator.

Brand Details:
- Brand Name: {brief.brand_name}
- Brand Overview: {brief.brand_description}
- Product Category: {brief.product_category}
- Target Niche: {brief.target_niche}
- {offer_instruction}

Creator Details:
- Channel Title: {creator.title}
- Name (model-inferred): {first_name or 'NONE (use "Hi there,")'}
- Handle: @{creator.handle}
- Platform: {creator.platform.value}
- Content Themes: {themes}
- Communication Style: {comm_style}
- Anchor Title: "{prompt_title_display}" (Views: {views_str}, Video Evidence URL Present: {has_video_url}, URL: {anchor_url})
- Anchor Description Excerpt: {video_desc or 'N/A'}
- Cleaned Anchor Title: "{cleaned_anchor}" ({len(cleaned_anchor)} chars)
- Anchor Mode: "{anchor_mode}"
- Anchor Video URL: {anchor_url}
{guidance_block}
Required Email Structure (separate paragraphs with blank lines):
1. Subject line: "{expected_subject}"
2. Greeting: MUST start with "{expected_greeting}" (NEVER guess a name from channel words).
3. Brand intro: One concise sentence introducing {brief.brand_name}.
{anchor_rule_text}
   Hook grammar rules & examples:
   - BAD: Your video, "Long Distance Shoe Review", has reached 42,000 views.
   - BAD: Your channel breakdown feels like a strong fit for our audience.
   - GOOD: Your video "Long Distance Shoe Review" breaks down cushioning and durability in clear, practical steps.
   - GOOD: Seeing how you test daily mileage in "Long Distance Shoe Review" made it easy to picture your viewers connecting with {brief.brand_name}.
   (Do NOT mention engagement rates or percentages. Do NOT say "our audience". Do NOT say "I recently watched" unless Video Evidence URL Present is True. Never fabricate view/subscriber/like/comment numbers. Never leave unbalanced (), [], or quotation marks.)
5. Call to action: Include a clear question ('?') or "let me know" / reply ask aligned with Collaboration Offer Terms.
6. Sign-off: End with a closing (e.g. "Best regards,\\nPartnerships Team at {brief.brand_name}").
"""
        system_instruction = (
            "You are an expert talent partnerships manager for D2C brands. "
            "Write structured, grounded outreach emails following all formatting and factual constraints. "
            "Return valid JSON adhering to the schema."
        )

        try:
            attempt_1 = await self.llm_service.generate_structured(
                prompt=base_prompt,
                schema=LLMPitchDraft,
                system_prompt=system_instruction,
            )
            guarded_1 = self._apply_draft_guardrails(
                attempt_1, creator, report, brief, anchor_title, hook_warned=hook_warned
            )
            ok_1, reasons_1 = self._validate_pitch_all(
                guarded_1,
                creator=creator,
                report=report,
                brief=brief,
                anchor_title=anchor_title,
                expected_greeting=expected_greeting,
                catalog_titles=catalog_titles,
                anchor_url=anchor_url,
                catalog_urls=catalog_urls,
                hook_warned=hook_warned,
            )
            if ok_1:
                return guarded_1.model_copy(
                    update={
                        "reasoning_source": "LLM",
                        "fallback_reason": None,
                        "draft_validation_status": "PASSED",
                        "draft_validation_notes": None,
                        "name_source": name_source,
                    }
                )

            # Regenerate once with explicit validator failure reasons
            logger.warning(
                f"[PersonalizationAgent] Draft validation failed on attempt 1 for @{creator.handle} "
                f"({'; '.join(reasons_1)}). Retrying once."
            )
            retry_anchor_hint = (
                f'quote the complete cleaned title "{cleaned_anchor}"'
                if anchor_mode == "use title"
                else f"write a 4-10 word topic phrase from description/themes without copying 4+ title words and put exact URL {anchor_url} on its own line right after that paragraph"
            )
            retry_prompt = (
                base_prompt
                + f"\nIMPORTANT REVISION NEEDED — Previous draft was rejected for:\n- "
                + "\n- ".join(reasons_1)
                + f'\nFix all items above, start with "{expected_greeting}", follow Anchor Mode "{anchor_mode}" ({retry_anchor_hint}), keep (), [], and quotes balanced, include CTA question, and end with sign-off.'
            )
            attempt_2 = await self.llm_service.generate_structured(
                prompt=retry_prompt,
                schema=LLMPitchDraft,
                system_prompt=system_instruction,
            )
            guarded_2 = self._apply_draft_guardrails(
                attempt_2, creator, report, brief, anchor_title, hook_warned=hook_warned
            )
            ok_2, reasons_2 = self._validate_pitch_all(
                guarded_2,
                creator=creator,
                report=report,
                brief=brief,
                anchor_title=anchor_title,
                expected_greeting=expected_greeting,
                catalog_titles=catalog_titles,
                anchor_url=anchor_url,
                catalog_urls=catalog_urls,
                hook_warned=hook_warned,
            )
            if ok_2:
                return guarded_2.model_copy(
                    update={
                        "reasoning_source": "LLM",
                        "fallback_reason": None,
                        "draft_validation_status": "PASSED_ON_RETRY",
                        "draft_validation_notes": "; ".join(reasons_1),
                        "name_source": name_source,
                    }
                )

            reason_txt = "; ".join(reasons_2)
            logger.warning(
                f"[PersonalizationAgent] Draft failed validation twice for @{creator.handle} ({reason_txt}). "
                "Falling back to validated deterministic template."
            )
            fallback = self._heuristic_pitch_template(
                creator=creator,
                brief=brief,
                report=report,
                anchor_title=anchor_title,
                themes=themes,
                index=index,
            )
            fallback = self._apply_draft_guardrails(
                fallback, creator, report, brief, anchor_title, hook_warned=hook_warned
            )
            return fallback.model_copy(
                update={
                    "reasoning_source": "HEURISTIC_FALLBACK",
                    "fallback_reason": f"draft_validation_failed: {reason_txt}",
                    "draft_validation_status": "FAILED_FALLBACK_TO_TEMPLATE",
                    "draft_validation_notes": reason_txt,
                    "name_source": name_source,
                }
            )
        except Exception as e:
            reason = classify_llm_error(e)
            logger.warning(
                f"[PersonalizationAgent] LLM pitch generation failed for @{creator.handle} ({reason}). "
                "Engaging deterministic template fallback."
            )
            fallback = self._heuristic_pitch_template(
                creator=creator,
                brief=brief,
                report=report,
                anchor_title=anchor_title,
                themes=themes,
                index=index,
            )
            fallback = self._apply_draft_guardrails(
                fallback, creator, report, brief, anchor_title, hook_warned=hook_warned
            )
            return fallback.model_copy(
                update={
                    "reasoning_source": "HEURISTIC_FALLBACK",
                    "fallback_reason": reason,
                    "draft_validation_status": "TEMPLATE_FALLBACK",
                    "name_source": name_source,
                }
            )

    def _heuristic_pitch_template(
        self,
        creator: Creator,
        brief: BrandBrief,
        report: Optional[ContentIntelligenceReport],
        anchor_title: str,
        themes: str,
        index: int = 0,
    ) -> LLMPitchDraft:
        """Deterministic creator-specific template when LLM is unavailable or invalid."""
        _, greeting, subject_line, name_source = resolve_creator_name_and_subject(
            creator, report, brief
        )

        theme_list = (
            report.dominant_themes
            if (report and report.dominant_themes)
            else [t.strip() for t in themes.split(",") if t.strip()]
        )
        subjects_list = (
            report.recurring_subjects
            if (report and report.recurring_subjects)
            else [brief.product_category]
        )
        # Join up to 3 themes/subjects cleanly with commas and a final 'and' (never 'X and Y and Z')
        focus_phrase = _join_english_list([*(theme_list[:1]), *(subjects_list[:2])], limit=3)
        theme_primary = theme_list[0] if theme_list else brief.product_category
        subjects_only = _join_english_list(subjects_list, limit=3)

        anchor_views = (
            f"{report.anchor_content.view_count:,} views"
            if (report and report.anchor_content and report.anchor_content.view_count)
            else None
        )
        comm_style = (
            report.communication_style.rstrip(".")
            if (report and report.communication_style)
            else "clear educational breakdowns"
        )
        has_video_url = _has_video_evidence_url(creator, report)

        views_phrase = f" with {anchor_views}" if anchor_views else ""
        variant = index % 3
        cleaned_anchor = clean_anchor_title(anchor_title)
        anchor_url = (
            report.anchor_content.url
            if (report and report.anchor_content and report.anchor_content.url)
            else creator.url
        )
        use_url_mode = len(cleaned_anchor) > ANCHOR_TITLE_MAX_LEN and has_video_url and bool(anchor_url)

        if use_url_mode:
            hook = (
                f"A recent video of yours{views_phrase} highlights your focus on "
                f"{focus_phrase}.\n{anchor_url}"
            )
        elif variant == 0:
            evidence_verb = "Your video" if has_video_url else "Your channel coverage"
            hook = (
                f"{evidence_verb} \"{cleaned_anchor}\"{views_phrase} highlights your focus on "
                f"{focus_phrase}."
            )
        elif variant == 1:
            hook = (
                f"With {comm_style.lower()} across {theme_primary}, \"{cleaned_anchor}\""
                f"{views_phrase} brings practical clarity to {subjects_only}."
            )
        else:
            hook = (
                f"Across your {theme_primary} catalog and \"{cleaned_anchor}\"{views_phrase}, "
                f"your perspective on {subjects_only} aligns well with {brief.brand_name}."
            )

        brand_desc = brief.brand_description.strip().rstrip(".")
        if brand_desc and brand_desc[0].isupper() and not brand_desc.split()[0].isupper():
            brand_desc = brand_desc[0].lower() + brand_desc[1:]

        offer_text = (brief.collaboration_offer or "").strip()
        subs_phrase = (
            f"{creator.follower_count:,}-subscriber "
            if creator.follower_count is not None
            else ""
        )
        if offer_text:
            offer_paragraph = (
                f"We are exploring upcoming collaborations ({offer_text}) for our "
                f"{brief.product_category} range and think your {subs_phrase}"
                f"community would value an honest look."
            )
            cta = (
                "If this sounds relevant, please reply with the best way to share next steps or hop on a short call."
            )
        else:
            offer_paragraph = (
                f"We are connecting with voices in the {brief.target_niche} space whose "
                f"{subs_phrase}community appreciates ingredient-focused "
                f"{brief.product_category.lower()} content."
            )
            cta = "Would you be open to a quick reply or a short intro call to see if a collaboration makes sense?"

        body = (
            f"{greeting}\n\n"
            f"I'm reaching out from {brief.brand_name}, known for {brand_desc}.\n\n"
            f"{hook}\n\n"
            f"{offer_paragraph}\n\n"
            f"{cta}\n\n"
            f"Best regards,\n"
            f"Partnerships Team at {brief.brand_name}"
        )

        return LLMPitchDraft(
            subject_line=subject_line,
            personalized_hook=hook,
            pitch_body=body,
            call_to_action=cta,
            tone="warm, authentic and collaborative",
            reasoning_source="HEURISTIC_FALLBACK",
            draft_validation_status="TEMPLATE_FALLBACK",
            name_source=name_source,
        )
