"""Agent 4: Content Intelligence Agent (6 specialized agents across 7 workflow stages).

Performs semantic content analysis on recent creator video catalogs, extracting
recurring themes, communication style, brand alignment, and validated anchor videos
suitable for hyper-personalized outreach.
"""

import asyncio
import re
import time
from datetime import datetime, timezone
from typing import Literal, Optional
from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    BrandBrief,
    ContentAnchor,
    ContentIntelligenceReport,
)
from services.llm_service import LLMService, classify_llm_error
from utils.config import LLM_CONCURRENCY
from utils.logging import ExecutionStep, logger


class ContentSemanticAnalysis(BaseModel):
    """Structured LLM output for content analysis."""
    display_name: Optional[str] = Field(
        default=None,
        description="Real creator personal name ONLY if clearly present in channel title/description/videos (strip emoji/decoration); null if absent or uncertain.",
    )
    own_brand_signal: Literal["none", "possible", "likely"] = Field(
        default="none",
        description="Whether creator appears to run, launch, or sell products in the same category ('none' | 'possible' | 'likely').",
    )
    own_brand_evidence: Optional[str] = Field(
        default=None,
        description="Exact video title, URL, or description snippet supporting own_brand_signal when not 'none'.",
    )
    promotes_competitors: Literal["none", "possible", "likely"] = Field(
        default="none",
        description="Whether creator appears to regularly endorse or receive sponsorships from direct competitors in the same category ('none' | 'possible' | 'likely').",
    )
    promotion_evidence: Optional[str] = Field(
        default=None,
        description="Exact video title, URL, or description snippet supporting promotes_competitors when not 'none'.",
    )
    dominant_themes: list[str] = Field(..., description="Top 2-4 overarching themes")
    recurring_subjects: list[str] = Field(..., description="Specific topics frequently covered")
    communication_style: str = Field(..., description="Description of tone, format, and presentation style")
    brand_alignment_score: float = Field(..., ge=0.0, le=10.0, description="Alignment with brand niche from 0 to 10")
    brand_safety_flag: bool = Field(default=False, description="True if content shows brand risk or controversy")
    anchor_reasoning: str = Field(default="", description="Why the selected anchor video is best for collaboration outreach")
    reasoning_source: Literal["LLM", "HEURISTIC_FALLBACK"] = "HEURISTIC_FALLBACK"
    fallback_reason: Optional[str] = None


class ContentIntelligenceInput(BaseModel):
    """Input payload for content intelligence analysis."""
    creators: list[Creator]
    brand_brief: BrandBrief
    campaign_id: Optional[str] = None


class ContentIntelligenceOutput(BaseModel):
    """Structured output returned by the Content Intelligence Agent."""
    reports: dict[str, ContentIntelligenceReport] = Field(default_factory=dict)
    analyzed_count: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None


class ContentIntelligenceAgent:
    """Analyzes creator published video catalogs to unearth outreach hooks and themes."""

    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        repository: Optional[CreatorRepository] = None,
    ):
        self.llm_service = llm_service or LLMService()
        self.repo = repository or CreatorRepository()

    async def run(self, input_data: ContentIntelligenceInput) -> ContentIntelligenceOutput:
        """Analyzes content catalogs for all qualified creators.

        Args:
            input_data: Validated ContentIntelligenceInput.

        Returns:
            ContentIntelligenceOutput containing keyed intelligence reports.
        """
        start_time = time.perf_counter()
        creators = input_data.creators
        brief = input_data.brand_brief
        logger.info(f"[ContentAgent] Analyzing content for {len(creators)} creators against brand '{brief.brand_name}'")

        reports: dict[str, ContentIntelligenceReport] = {}

        try:
            sem = asyncio.Semaphore(LLM_CONCURRENCY)

            async def _analyze_one(creator: Creator) -> tuple[Creator, ContentIntelligenceReport]:
                async with sem:
                    rep = await self._analyze_creator_content(creator, brief)
                return creator, rep

            results = await asyncio.gather(*(_analyze_one(c) for c in creators))
            for creator, report in results:
                # Persist to SQLite in deterministic input order
                self.repo.save_content_intelligence(report)
                creator.content_intelligence = report
                reports[creator.id] = report

            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="content_intel_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="ContentIntelligenceAgent",
                    action="analyze_content",
                    status="COMPLETED",
                    duration_ms=elapsed_ms,
                    input_summary=f"creators={len(creators)}, brand='{brief.brand_name}'",
                    output_summary=f"reports_generated={len(reports)}",
                )
            )

            return ContentIntelligenceOutput(
                reports=reports,
                analyzed_count=len(reports),
                execution_time_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = f"Content intelligence analysis failed: {e}"
            logger.error(f"[ContentAgent] {err_msg}")

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="content_intel_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="ContentIntelligenceAgent",
                    action="analyze_content",
                    status="FAILED",
                    duration_ms=elapsed_ms,
                    error_message=str(e),
                )
            )

            return ContentIntelligenceOutput(
                reports=reports,
                analyzed_count=len(reports),
                execution_time_ms=elapsed_ms,
                error=err_msg,
            )

    async def _analyze_creator_content(
        self, creator: Creator, brief: BrandBrief
    ) -> ContentIntelligenceReport:
        """Analyzes recent videos, extracts anchor content, and generates semantic intelligence."""
        samples = getattr(creator, "recent_content_samples", [])

        # 1. Deterministically select the best Anchor Content from actual video catalog
        anchor = self._select_best_anchor(creator, samples, brief)

        # 2. Extract semantic themes via LLM or deterministic fallback
        analysis = await self._perform_semantic_analysis(creator, samples, brief, anchor)

        clean_display_name: Optional[str] = None
        if analysis.display_name:
            cleaned = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]+", "", analysis.display_name).strip(" \t\r\n|–—-")
            if cleaned and cleaned.lower() not in ("none", "null", "n/a", "unknown", "creator"):
                clean_display_name = cleaned

        return ContentIntelligenceReport(
            creator_id=creator.id,
            display_name=clean_display_name,
            own_brand_signal=analysis.own_brand_signal,
            own_brand_evidence=analysis.own_brand_evidence,
            promotes_competitors=analysis.promotes_competitors,
            promotion_evidence=analysis.promotion_evidence,
            dominant_themes=analysis.dominant_themes,
            recurring_subjects=analysis.recurring_subjects,
            communication_style=analysis.communication_style,
            brand_alignment_score=analysis.brand_alignment_score,
            brand_safety_flag=analysis.brand_safety_flag,
            anchor_content=anchor,
            reasoning_source=analysis.reasoning_source,
            fallback_reason=analysis.fallback_reason,
            analyzed_at=datetime.now(timezone.utc),
        )

    def _select_best_anchor(
        self, creator: Creator, samples: list[dict], brief: BrandBrief
    ) -> Optional[ContentAnchor]:
        """Deterministically selects the most relevant recent video as an anchor for outreach.

        Scores videos based on title keyword match against target niche and view count.
        """
        if not samples:
            # Fallback anchor when no individual video samples are available
            return ContentAnchor(
                content_id=creator.platform_id,
                title=f"{creator.title} Main Channel",
                url=creator.url,
                relevance_reason="Channel-level alignment with target audience",
            )

        niche_terms = set(brief.target_niche.lower().split() + brief.product_category.lower().split())

        best_score = -1.0
        best_sample = samples[0]
        best_reason = "Recent high-performing upload"

        for sample in samples:
            title = sample.get("title", "").lower()
            views = sample.get("view_count") if sample.get("view_count") is not None else sample.get("views", 0)

            # Keyword matching score
            matched_terms = [t for t in niche_terms if len(t) > 3 and t in title]
            keyword_score = len(matched_terms) * 10.0

            # Engagement weight (scaled log-ish)
            view_score = min(views / 10000.0, 5.0) if views else 1.0
            total_score = keyword_score + view_score

            if total_score > best_score:
                best_score = total_score
                best_sample = sample
                if matched_terms:
                    best_reason = f"Relevant video addressing {', '.join(matched_terms)}"
                else:
                    best_reason = "Highest engagement recent video aligned with creator niche"

        content_id = best_sample.get("video_id") or best_sample.get("id") or "unknown_vid"
        url = best_sample.get("url") or f"https://www.youtube.com/watch?v={content_id}"
        view_count = best_sample.get("view_count") if best_sample.get("view_count") is not None else best_sample.get("views")

        return ContentAnchor(
            content_id=content_id,
            title=best_sample.get("title", "Recent Video"),
            url=url,
            published_at=best_sample.get("published_at"),
            view_count=view_count,
            relevance_reason=best_reason,
            extracted_snippet=best_sample.get("description", "")[:200] if best_sample.get("description") else None,
        )

    async def _perform_semantic_analysis(
        self,
        creator: Creator,
        samples: list[dict],
        brief: BrandBrief,
        anchor: Optional[ContentAnchor],
    ) -> ContentSemanticAnalysis:
        """Performs LLM semantic analysis with deterministic heuristic fallback."""
        video_titles = [s.get("title", "") for s in samples[:6]]

        prompt = f"""
Analyze the recent content of this creator for an upcoming collaboration pitch by {brief.brand_name}.

Brand Context:
- Brand Name: {brief.brand_name}
- Category: {brief.product_category}
- Target Niche: {brief.target_niche}
- Description: {brief.brand_description}

Creator Context:
- Creator Title: {creator.title} (@{creator.handle})
- Description: {creator.description}
- Recent Video Titles: {video_titles}
- Selected Anchor Video: {anchor.title if anchor else 'N/A'}

Provide:
1. display_name: The individual creator's real personal name ONLY if the channel title, description, or video titles clearly show one (e.g., "Jordan" for "Run With Jordan", "Meera Nair" for "Meera Nair Gear"). Strip emoji/decoration. NEVER guess or return generic category/channel words; return null if uncertain.
2. own_brand_signal: One of "none", "possible", or "likely" — flag creators who appear to own, be launching, or sell competing products in {brief.product_category}.
3. own_brand_evidence: If own_brand_signal is not "none", cite the exact video title, URL, or description snippet; else null.
4. promotes_competitors: One of "none", "possible", or "likely" — flag creators who appear to sponsor or actively promote direct competitors in {brief.product_category}.
5. promotion_evidence: If promotes_competitors is not "none", cite the exact video title or URL showing competitor sponsorship/promotion; else null.
6. dominant_themes: 2 to 4 major themes/formats.
7. recurring_subjects: 2 to 4 specific topics covered regularly.
8. communication_style: A concise 1-2 sentence description of their communication style.
9. brand_alignment_score: A score from 0.0 to 10.0 reflecting alignment with {brief.brand_name}.
10. brand_safety_flag: True if there are evident brand safety issues, else False.
11. anchor_reasoning: Why the selected anchor is a great personalized conversation starter.
"""
        system_instruction = (
            "You are an expert influencer marketing and content analyst. "
            "Evaluate creator content accurately. Return structured JSON only."
        )

        try:
            analysis = await self.llm_service.generate_structured(
                prompt=prompt,
                schema=ContentSemanticAnalysis,
                system_prompt=system_instruction,
            )
            analysis.reasoning_source = "LLM"
            analysis.fallback_reason = None
            logger.debug(f"[ContentAgent] LLM semantic analysis successful for @{creator.handle}")
            return analysis
        except Exception as e:
            reason = classify_llm_error(e)
            logger.warning(
                f"[ContentAgent] LLM semantic analysis failed for @{creator.handle} ({reason}). "
                "Engaging deterministic heuristic fallback."
            )
            fallback = self._heuristic_content_analysis(creator, samples, brief, anchor)
            fallback.reasoning_source = "HEURISTIC_FALLBACK"
            fallback.fallback_reason = reason
            return fallback

    def _heuristic_content_analysis(
        self,
        creator: Creator,
        samples: list[dict],
        brief: BrandBrief,
        anchor: Optional[ContentAnchor],
    ) -> ContentSemanticAnalysis:
        """Deterministic category-neutral fallback when LLM is unavailable."""
        category = (brief.product_category or "Creator").strip()
        niche_words = [
            w for w in re.findall(r"[A-Za-z0-9]+", f"{category} {brief.target_niche}")
            if len(w) > 3
        ]
        corpus_text = " ".join(
            [creator.title, creator.description] + [s.get("title", "") for s in samples[:6]]
        ).lower()

        format_rules = [
            ("review", f"{category} Reviews & Comparisons"),
            ("comparison", f"{category} Head-to-Head Comparisons"),
            (" vs ", f"{category} Side-by-Side Comparisons"),
            ("tutorial", f"{category} Tutorials & How-To Guides"),
            ("guide", f"Practical {category} Buying Guides"),
            ("unboxing", f"{category} Hands-On Unboxings"),
            ("honest", f"Independent {category} Reviews"),
            ("routine", f"{category} Routine Reviews & Breakdowns"),
        ]
        dominant_themes = [label for kw, label in format_rules if kw in corpus_text][:3]
        if not dominant_themes:
            dominant_themes = [f"{category} Reviews & Guides"]
        if len(dominant_themes) == 1:
            dominant_themes.append(f"{category} Hands-On Walkthroughs")

        recurring_subjects: list[str] = []
        for s in samples[:4]:
            title = str(s.get("title", "")).strip()
            if title and len(recurring_subjects) < 3:
                recurring_subjects.append(title[:50])
        if not recurring_subjects:
            matched_niche = [w.title() for w in niche_words if w.lower() in corpus_text][:3]
            recurring_subjects = matched_niche or [category, "Product Performance"]

        # Communication style based on description length and tone keywords
        desc_lower = creator.description.lower()
        if "honest" in desc_lower or "unfiltered" in desc_lower or "no sponsorships undisclosed" in desc_lower:
            comm_style = "Honest, transparent, and independent product evaluations."
        elif "minimalist" in desc_lower or "easy" in desc_lower or "beginner" in desc_lower:
            comm_style = "Practical, clear, and beginner-friendly creator style."
        elif "deep" in desc_lower or "data" in desc_lower or "test" in desc_lower:
            comm_style = f"Analytical, test-driven {category.lower()} coverage."
        else:
            comm_style = "Informative, visually engaging, and relatable creator tone."

        anchor_title = anchor.title if anchor else "recent videos"
        anchor_reasoning = f"Directly connects with the audience interested in '{anchor_title}'."

        # Keyword check for competing own-brand / brand-launch signals
        coi_keywords = (
            "my brand",
            f"my {category.lower()} brand",
            "launching my",
            "building a brand",
            "my own range",
        )
        own_brand_signal: Literal["none", "possible", "likely"] = "none"
        own_brand_evidence: Optional[str] = None
        evidence_candidates = (
            [("channel_title", creator.title), ("channel_description", creator.description)]
            + [("video_title", s.get("title", "")) for s in samples[:6]]
            + [("video_description", s.get("description", "")) for s in samples[:6]]
        )
        for src_kind, txt in evidence_candidates:
            txt_l = (txt or "").lower()
            hit_kw = next((kw for kw in coi_keywords if kw in txt_l), None)
            if hit_kw:
                own_brand_signal = "possible"
                own_brand_evidence = f"{txt.strip()[:120]} ({src_kind})"
                break

        return ContentSemanticAnalysis(
            display_name=None,
            own_brand_signal=own_brand_signal,
            own_brand_evidence=own_brand_evidence,
            promotes_competitors="none",
            promotion_evidence=None,
            dominant_themes=dominant_themes,
            recurring_subjects=recurring_subjects,
            communication_style=comm_style,
            brand_alignment_score=8.0,
            brand_safety_flag=False,
            anchor_reasoning=anchor_reasoning,
            reasoning_source="HEURISTIC_FALLBACK",
        )
