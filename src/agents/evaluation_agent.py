"""Agent 2: Creator Evaluation Agent (6 specialized agents across 7 workflow stages).

Evaluates discovered creators using deterministic follower bounds and engagement
rate calculations, employing LLM inference strictly for semantic niche relevance.
Classifies creators into PASS, REVIEW, or FAIL categories.
"""

import asyncio
import hashlib
import time
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    BrandBrief,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    QualificationCategory,
)
from services.llm_service import LLMService, classify_llm_error
from tools.engagement_calculator import calculate_youtube_engagement
from utils.config import LLM_CONCURRENCY
from utils.logging import ExecutionStep, logger


LLM_PASS_MIN_SCORE = 7.0
LLM_REVIEW_MIN_SCORE = 4.0

EVALUATION_SYSTEM_PROMPT = (
    "You are an objective influencer marketing analyst. "
    "Never invent facts or video topics. Evaluate strictly based on the provided creator profile."
)

EVALUATION_PROMPT_TEMPLATE = """
Evaluate the brand fit and niche relevance of this creator for a brand collaboration.

Brand Name: {brand_name}
Brand Description: {brand_description}
Product Category: {product_category}
Target Niche: {target_niche}
Target Country: {target_country}

Creator Details:
- Channel Title: {channel_title}
- Channel Handle: @{channel_handle}
- Description: {description}
- Recent Content Titles: {recent_titles}

Provide:
1. relevance_score: Float between 0.0 and 10.0 (where 10.0 is perfect alignment).
2. reasoning: 1-2 sentence evidence-based justification referencing actual channel topic or video titles.
3. is_safe_for_brand: Boolean indicating if content is free of obvious brand-safety hazards.
4. channel_type: One of "individual_creator", "brand_or_business", or "unclear".
   Channel type classification examples:
   - individual_creator:
     * "Sample Runner Diaries" — individual sharing personal training vlogs and independent product tests.
     * "Meera's Tech Lab" — solo reviewer demonstrating hands-on setups and tutorials.
   - brand_or_business:
     * "Acme Gear Official" — brand storefront uploading product commercials and promos.
     * "Studio Craft - Internal" — corporate retailer or D2C company account.
   - unclear:
     * "Daily Top Picks Clips" — generic repost/compilation hub with minimal bio.
     * "Trending Finds IN" — ambiguous aggregator account without clear solo creator identity.
"""


def get_evaluation_prompt_hash(
    prompt_template: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Return the first 8 hex chars of sha256 for the evaluation prompt template."""
    tmpl = EVALUATION_PROMPT_TEMPLATE if prompt_template is None else prompt_template
    sys_p = EVALUATION_SYSTEM_PROMPT if system_prompt is None else system_prompt
    payload = f"{sys_p}\n{tmpl}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def build_shortfall_explanation(
    evaluated_creators: list[Creator],
    qualified_count: int,
    target_creator_count: int,
    prefilter_counts: Optional[dict[str, int]] = None,
    min_engagement_rate: float = 2.0,
) -> Optional[dict[str, Any]]:
    """Return deterministic reason breakdown and 1-3 actionable suggestions when qualified < target."""
    if qualified_count >= target_creator_count:
        return None

    prefilter = prefilter_counts or {}
    counts: dict[str, int] = {
        "below_min_followers": int(prefilter.get("below_min_followers", 0)),
        "above_max_followers": int(prefilter.get("above_max_followers", 0)),
        "low_engagement": 0,
        "brand_channel": 0,
        "low_niche_relevance": 0,
        "hidden_subscribers": 0,
    }

    for creator in evaluated_creators:
        ev = creator.evaluation
        if not ev or ev.classification == QualificationCategory.PASS:
            continue
        reasons_joined = " ".join(ev.rejection_reasons).lower()
        if "below required minimum" in reasons_joined or (
            "follower" in reasons_joined and "below" in reasons_joined
        ):
            counts["below_min_followers"] += 1
        if "exceeds required maximum" in reasons_joined or (
            "follower" in reasons_joined and ("exceed" in reasons_joined or "above" in reasons_joined)
        ):
            counts["above_max_followers"] += 1
        if "failed on engagement" in reasons_joined or "below minimum threshold" in reasons_joined:
            counts["low_engagement"] += 1
        if ev.channel_type == "brand_or_business" or "brand or business" in reasons_joined:
            counts["brand_channel"] += 1
        if "niche relevance score" in reasons_joined:
            counts["low_niche_relevance"] += 1
        if creator.follower_count is None or "subscriber count hidden" in reasons_joined:
            counts["hidden_subscribers"] += 1

    suggestion_templates = {
        "below_min_followers": lambda n: (
            f"Most filtered channels ({n}) were below the minimum follower count; consider lowering min_followers."
        ),
        "above_max_followers": lambda n: (
            f"{n} channel(s) exceeded max_followers; consider raising max_followers."
        ),
        "low_engagement": lambda n: (
            f"{n} channel(s) failed the {min_engagement_rate}% views-based engagement threshold; consider lowering min_engagement_rate."
        ),
        "brand_channel": lambda n: (
            f"{n} discovered channel(s) were brand or business accounts; refine queries toward creator reviews or tutorials."
        ),
        "low_niche_relevance": lambda n: (
            f"{n} channel(s) scored low on niche relevance; clarify or broaden target_niche keywords."
        ),
        "hidden_subscribers": lambda n: (
            f"{n} channel(s) hid subscriber counts and were routed to REVIEW for manual verification."
        ),
    }

    ranked = sorted(
        ((key, val) for key, val in counts.items() if val > 0),
        key=lambda kv: kv[1],
        reverse=True,
    )
    suggestions = [suggestion_templates[key](val) for key, val in ranked[:3]]
    if not suggestions:
        suggestions = [
            "Few matching active creators were retrieved within the recent window; consider broadening target_niche or target_country."
        ]

    return {
        "target_creator_count": target_creator_count,
        "qualified_count": qualified_count,
        "reason_counts": counts,
        "suggestions": suggestions[:3],
    }


class NicheRelevanceAssessment(BaseModel):
    """Semantic niche relevance generated by LLM reasoning."""
    relevance_score: float = Field(..., ge=0.0, le=10.0, description="Niche relevance score from 0 to 10")
    reasoning: str = Field(..., description="Evidence-grounded explanation of alignment or divergence")
    is_safe_for_brand: bool = Field(default=True, description="Brand safety flag")
    channel_type: Literal["individual_creator", "brand_or_business", "unclear"] = Field(
        default="individual_creator",
        description="Whether channel belongs to an individual creator, brand/business, or unclear.",
    )
    reasoning_source: Literal["LLM", "HEURISTIC_FALLBACK"] = "HEURISTIC_FALLBACK"
    parse_mode: Optional[Literal["strict", "json_extract", "lines"]] = None
    fallback_reason: Optional[str] = None


class EvaluationInput(BaseModel):
    """Input contract for creator evaluation."""
    brand_brief: BrandBrief
    candidates: list[DiscoveredCreator]
    campaign_id: Optional[str] = None


class EvaluationOutput(BaseModel):
    """Structured evaluation report."""
    evaluated_creators: list[Creator]
    passed: list[Creator]
    review: list[Creator]
    failed: list[Creator]
    total_evaluated: int
    execution_time_ms: float = 0.0
    error: Optional[str] = None


class EvaluationAgent:
    """Evaluates creator suitability based on deterministic thresholds and semantic alignment."""

    def __init__(self, llm_service: Optional[LLMService] = None, repository: Optional[CreatorRepository] = None):
        self.llm_service = llm_service or LLMService()
        self.repo = repository or CreatorRepository()

    async def run(self, input_data: EvaluationInput) -> EvaluationOutput:
        """Executes multi-factor creator evaluation.

        Args:
            input_data: EvaluationInput containing brand brief and candidate list.

        Returns:
            EvaluationOutput with evaluated creators and PASS/REVIEW/FAIL segmentation.
        """
        start_time = time.perf_counter()
        brief = input_data.brand_brief
        logger.info(f"[EvaluationAgent] Evaluating {len(input_data.candidates)} candidates for '{brief.brand_name}'")

        evaluated_creators: list[Creator] = []
        passed_list: list[Creator] = []
        review_list: list[Creator] = []
        failed_list: list[Creator] = []

        sem = asyncio.Semaphore(LLM_CONCURRENCY)

        async def _eval_task(cand: DiscoveredCreator) -> tuple[Creator, EvaluationResult]:
            return await self._evaluate_single_creator(cand, brief, llm_semaphore=sem)

        results = await asyncio.gather(*(_eval_task(c) for c in input_data.candidates))

        for creator_obj, eval_result in results:
            c_id = self.repo.upsert_creator(creator_obj)
            creator_obj.id = c_id
            self.repo.save_evaluation(c_id, eval_result)

            evaluated_creators.append(creator_obj)
            if eval_result.classification == QualificationCategory.PASS:
                passed_list.append(creator_obj)
            elif eval_result.classification == QualificationCategory.REVIEW:
                review_list.append(creator_obj)
            else:
                failed_list.append(creator_obj)

        passed_list.sort(
            key=lambda c: (
                c.evaluation.niche_relevance_score if c.evaluation else 0.0,
                (c.metrics.views_based_er or 0.0) if c.metrics else 0.0,
                c.follower_count or 0,
            ),
            reverse=True,
        )
        passed_list = passed_list[: brief.target_creator_count]

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Log audit step
        self.repo.log_execution_step(
            ExecutionStep(
                step_id="evaluation_step",
                campaign_id=input_data.campaign_id,
                agent_name="EvaluationAgent",
                action="evaluate_candidates",
                status="COMPLETED",
                duration_ms=elapsed_ms,
                input_summary=f"candidates={len(input_data.candidates)}, niche='{brief.target_niche}'",
                output_summary=f"passed={len(passed_list)}, review={len(review_list)}, failed={len(failed_list)}",
            )
        )

        return EvaluationOutput(
            evaluated_creators=evaluated_creators,
            passed=passed_list,
            review=review_list,
            failed=failed_list,
            total_evaluated=len(evaluated_creators),
            execution_time_ms=elapsed_ms,
        )

    @staticmethod
    def check_deterministic_gates(candidate: DiscoveredCreator, brief: BrandBrief) -> dict[str, Any]:
        """Evaluate follower + engagement deterministic gates without making any LLM call."""
        rejection_reasons: list[str] = []

        # 1. Deterministic Follower Count Fit
        hidden_subs = candidate.follower_count is None
        if hidden_subs:
            follower_count_fit = False
            rejection_reasons.append("Subscriber count hidden; follower range cannot be verified.")
            subs_display = "hidden subs"
        else:
            follower_count_fit = (
                brief.min_followers <= candidate.follower_count <= brief.max_followers
            )
            subs_display = f"{candidate.follower_count:,} subs"
            if not follower_count_fit:
                if candidate.follower_count < brief.min_followers:
                    rejection_reasons.append(
                        f"Follower count ({candidate.follower_count:,}) is below required minimum ({brief.min_followers:,})."
                    )
                else:
                    rejection_reasons.append(
                        f"Follower count ({candidate.follower_count:,}) exceeds required maximum ({brief.max_followers:,})."
                    )

        # 2. Deterministic Engagement Rate Calculation
        metrics = calculate_youtube_engagement(
            video_samples=candidate.recent_content_samples,
            subscriber_count=candidate.follower_count or 0,
            hidden_subscribers=hidden_subs,
        )

        engagement_fit = False
        if metrics.views_based_er is not None:
            if metrics.views_based_er >= brief.min_engagement_rate:
                engagement_fit = True
            else:
                rejection_reasons.append(
                    f"Failed on engagement: views-based ER ({metrics.views_based_er}%) is below minimum threshold ({brief.min_engagement_rate}%)."
                )
        else:
            rejection_reasons.append(
                "Insufficient public video stats or zero retrieved videos; views-based ER unavailable for automatic decision."
            )

        partial_note = (
            " (Note: fewer than 3 recent videos retrieved.)"
            if 0 < metrics.sample_video_count < 3
            else ""
        )

        # 3. Deterministic Gate Short-Circuit BEFORE any LLM call
        deterministic_fail = ((not hidden_subs) and (not follower_count_fit)) or (
            metrics.views_based_er is not None and (not engagement_fit)
        )
        deterministic_review = hidden_subs or (metrics.views_based_er is None)

        return {
            "settled": bool(deterministic_fail or deterministic_review),
            "deterministic_fail": deterministic_fail,
            "deterministic_review": deterministic_review,
            "follower_count_fit": follower_count_fit,
            "engagement_fit": engagement_fit,
            "subs_display": subs_display,
            "metrics": metrics,
            "partial_note": partial_note,
            "rejection_reasons": rejection_reasons,
        }

    async def _evaluate_single_creator(
        self,
        candidate: DiscoveredCreator,
        brief: BrandBrief,
        llm_semaphore: Optional[asyncio.Semaphore] = None,
    ) -> tuple[Creator, EvaluationResult]:
        """Evaluates deterministic gates FIRST; only gate survivors invoke LLM inference."""
        gate = self.check_deterministic_gates(candidate, brief)
        rejection_reasons: list[str] = list(gate["rejection_reasons"])
        follower_count_fit: bool = gate["follower_count_fit"]
        engagement_fit: bool = gate["engagement_fit"]
        subs_display: str = gate["subs_display"]
        metrics = gate["metrics"]
        partial_note: str = gate["partial_note"]

        if gate["settled"]:
            classification = (
                QualificationCategory.FAIL if gate["deterministic_fail"] else QualificationCategory.REVIEW
            )
            outreach_status = (
                OutreachStatus.REJECTED if gate["deterministic_fail"] else OutreachStatus.NEEDS_REVIEW
            )
            niche_relevance_score = 0.0
            channel_type: Optional[Literal["individual_creator", "brand_or_business", "unclear"]] = None
            reasoning_source: Literal["LLM", "HEURISTIC_FALLBACK", "DETERMINISTIC_RULE"] = "DETERMINISTIC_RULE"
            parse_mode: Optional[Literal["strict", "json_extract", "lines"]] = None
            fallback_reason = None
            evidence = (
                f"Follower fit: {follower_count_fit} ({subs_display}). "
                f"ER: {metrics.views_based_er if metrics.views_based_er is not None else metrics.subscriber_based_er}%. "
                f"Videos analysed: {metrics.sample_video_count}{partial_note}. "
                f"Decision settled by deterministic gate ({classification.value}); LLM skipped."
            )
        else:
            # 4. Only gate survivors reach the LLM for niche relevance + channel_type
            if llm_semaphore is not None:
                async with llm_semaphore:
                    relevance_assessment = await self._assess_niche_relevance(candidate, brief)
            else:
                relevance_assessment = await self._assess_niche_relevance(candidate, brief)

            niche_relevance_score = relevance_assessment.relevance_score
            channel_type = relevance_assessment.channel_type
            reasoning_source = relevance_assessment.reasoning_source
            parse_mode = relevance_assessment.parse_mode
            fallback_reason = relevance_assessment.fallback_reason

            if channel_type == "brand_or_business" or niche_relevance_score < LLM_REVIEW_MIN_SCORE:
                classification = QualificationCategory.FAIL
                outreach_status = OutreachStatus.REJECTED
            elif channel_type == "unclear":
                classification = QualificationCategory.REVIEW
                outreach_status = OutreachStatus.NEEDS_REVIEW
            elif niche_relevance_score >= LLM_PASS_MIN_SCORE:
                classification = QualificationCategory.PASS
                outreach_status = OutreachStatus.QUALIFIED
            else:
                classification = QualificationCategory.REVIEW
                outreach_status = OutreachStatus.NEEDS_REVIEW

            # Build reasons strictly from the final decision and its actual causes
            if classification == QualificationCategory.FAIL:
                if channel_type == "brand_or_business":
                    rejection_reasons.append(
                        "Identified as brand or business account (channel_type=brand_or_business)."
                    )
                if niche_relevance_score < LLM_REVIEW_MIN_SCORE:
                    rejection_reasons.append(
                        f"Niche relevance score ({niche_relevance_score}/10) is below review threshold ({LLM_REVIEW_MIN_SCORE}). Reason: {relevance_assessment.reasoning}"
                    )
            elif classification == QualificationCategory.REVIEW:
                if channel_type == "unclear":
                    rejection_reasons.append(
                        "Channel type unclear; requires manual review to confirm individual creator."
                    )
                if niche_relevance_score < LLM_PASS_MIN_SCORE:
                    rejection_reasons.append(
                        f"Niche relevance score ({niche_relevance_score}/10) is in borderline range ({LLM_REVIEW_MIN_SCORE}-{LLM_PASS_MIN_SCORE}); requires manual review. Reason: {relevance_assessment.reasoning}"
                    )

            evidence = (
                f"Follower fit: {follower_count_fit} ({subs_display}). "
                f"ER: {metrics.views_based_er if metrics.views_based_er is not None else metrics.subscriber_based_er}%. "
                f"Videos analysed: {metrics.sample_video_count}{partial_note} "
                f"Channel type: {channel_type}. "
                f"Relevance: {niche_relevance_score}/10. {relevance_assessment.reasoning}"
            )

        eval_result = EvaluationResult(
            classification=classification,
            niche_relevance_score=niche_relevance_score,
            follower_count_fit=follower_count_fit,
            engagement_fit=engagement_fit,
            rejection_reasons=rejection_reasons,
            evidence_summary=evidence,
            channel_type=channel_type,
            reasoning_source=reasoning_source,
            parse_mode=parse_mode,
            fallback_reason=fallback_reason,
        )

        inferred_source = (
            "FIXTURE_DATA"
            if ("FIXTURE_DATA" in (candidate.source_url or "") or candidate.data_source == "FIXTURE_DATA")
            else (candidate.data_source or "LIVE_API")
        )

        creator_obj = Creator(
            platform=candidate.platform,
            platform_id=candidate.platform_id,
            handle=candidate.handle,
            title=candidate.title,
            url=candidate.url,
            follower_count=candidate.follower_count,
            country=candidate.country,
            language=candidate.language,
            description=candidate.description,
            recent_content_samples=candidate.recent_content_samples,
            outreach_status=outreach_status,
            metrics=metrics,
            evaluation=eval_result,
            data_source=inferred_source,
            discovered_at=candidate.discovered_at,
        )

        return creator_obj, eval_result

    async def _assess_niche_relevance(
        self, candidate: DiscoveredCreator, brief: BrandBrief
    ) -> NicheRelevanceAssessment:
        """Invokes LLM for semantic alignment assessment with deterministic keyword fallback."""
        recent_titles = [v.get("title", "") for v in candidate.recent_content_samples[:5]]

        prompt = EVALUATION_PROMPT_TEMPLATE.format(
            brand_name=brief.brand_name,
            brand_description=brief.brand_description,
            product_category=brief.product_category,
            target_niche=brief.target_niche,
            target_country=brief.target_country,
            channel_title=candidate.title,
            channel_handle=candidate.handle,
            description=candidate.description,
            recent_titles=recent_titles,
        )
        system_prompt = EVALUATION_SYSTEM_PROMPT

        try:
            res = await self.llm_service.generate_structured(
                prompt=prompt,
                schema=NicheRelevanceAssessment,
                system_prompt=system_prompt,
            )
            res.reasoning_source = "LLM"
            raw_mode = getattr(res, "parse_mode", None)
            if raw_mode not in ("strict", "json_extract", "lines"):
                svc_mode = getattr(self.llm_service, "last_parse_mode", None)
                raw_mode = svc_mode if svc_mode in ("strict", "json_extract", "lines") else "strict"
            res.parse_mode = raw_mode
            res.fallback_reason = None
            return res
        except Exception as e:
            reason = classify_llm_error(e)
            logger.warning(f"LLM relevance assessment failed ({reason}). Using deterministic keyword fallback.")
            fallback = self._heuristic_relevance_fallback(candidate, brief)
            fallback.reasoning_source = "HEURISTIC_FALLBACK"
            fallback.parse_mode = None
            fallback.fallback_reason = reason
            return fallback

    def _heuristic_relevance_fallback(
        self, candidate: DiscoveredCreator, brief: BrandBrief
    ) -> NicheRelevanceAssessment:
        """Deterministic keyword-based scoring fallback if LLM is unavailable."""
        text = f"{candidate.title} {candidate.description}".lower()
        keywords = [k.lower() for k in brief.target_niche.split() if len(k) > 3]

        matches = sum(1 for k in keywords if k in text)
        if matches >= 2:
            score = 8.0
            reason = f"Channel description matches target niche keywords: {keywords[:3]}"
        elif matches == 1:
            score = 6.0
            reason = "Channel description partially aligns with brand niche keywords."
        else:
            score = 4.0
            reason = "Limited explicit keyword overlap with target niche in channel bio."

        return NicheRelevanceAssessment(
            relevance_score=score,
            reasoning=reason,
            is_safe_for_brand=True,
            channel_type="unclear",
        )
