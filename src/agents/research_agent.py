"""Agent 1: Research and Discovery Agent (6 specialized agents across 7 workflow stages).

Discovers target creators via YouTube Data API v3 (or explicitly requested fixture dataset).
Performs initial deduplication against historical SQLite persistence and preserves strict provenance.
"""

import re
import time
from typing import Any, Literal, Optional, Union
from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import DiscoveredCreator
from models.schemas import Platform
from services.llm_service import LLMService, classify_llm_error, get_llm_service
from tools.youtube_search import (
    QUOTA_GUARD_LIMIT,
    YouTubeSearchAdapter,
    estimate_youtube_quota,
    map_country_to_region_code,
)
from utils.logging import ExecutionStep, logger
from utils.security import mask_secrets

MAX_SEARCH_QUERIES = 3


class ExpandedQueryItem(BaseModel):
    """Single expanded search query with its discovery angle."""

    query: str
    angle: Literal["audience_intent", "concern_or_use_case", "product_or_attribute"] = "audience_intent"


class ExpandedSearchQueries(BaseModel):
    """Structured creator-discovery search phrases expanded from the brand brief."""

    queries: list[Union[ExpandedQueryItem, str]] = Field(..., min_length=1, max_length=MAX_SEARCH_QUERIES)


class ResearchInput(BaseModel):
    """Input parameters for creator discovery."""
    query: str
    brand_name: str = ""
    target_country: str = "India"
    product_category: str = ""
    brand_description: str = ""
    platforms: list[Platform] = Field(default=[Platform.YOUTUBE])
    target_count: int = Field(default=10, ge=1)
    min_followers: Optional[int] = None
    max_followers: Optional[int] = None
    force_fixture: bool = False
    allow_fixture_fallback: bool = False
    allow_high_quota: bool = False
    expand_queries: bool = True
    youtube_api_key: Optional[str] = Field(default=None, exclude=True, repr=False)
    campaign_id: Optional[str] = None


class ResearchOutput(BaseModel):
    """Structured output returned by the Research Agent."""
    creators: list[DiscoveredCreator]
    total_found: int
    source_attribution: str
    data_source: Literal["LIVE_API", "FIXTURE_DATA"] = "FIXTURE_DATA"
    api_results_count: int = 0
    fixture_results_count: int = 0
    search_query: str
    queries_used: list[str] = Field(default_factory=list)
    query_details: list[dict[str, Any]] = Field(default_factory=list)
    query_reasoning_source: Literal["LLM", "HEURISTIC_FALLBACK", "DIRECT"] = "DIRECT"
    query_fallback_reason: Optional[str] = None
    candidates_found: int = 0
    in_follower_range: int = 0
    examined_for_content: int = 0
    prefilter_counts: dict[str, int] = Field(default_factory=dict)
    discovery_strategy: str = "fixture"
    deduplicated_count: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None


class ResearchAgent:
    """Discovers social media creators matching target niche requirements."""

    def __init__(
        self,
        youtube_adapter: Optional[YouTubeSearchAdapter] = None,
        repository: Optional[CreatorRepository] = None,
        llm_service: Optional[LLMService] = None,
    ):
        self.youtube_adapter = youtube_adapter or YouTubeSearchAdapter()
        self.repo = repository or CreatorRepository()
        self.llm_service = llm_service or get_llm_service()

    async def _expand_search_queries(
        self, input_data: ResearchInput
    ) -> tuple[list[dict[str, str]], Literal["LLM", "HEURISTIC_FALLBACK", "DIRECT"], Optional[str]]:
        """Generate up to MAX_SEARCH_QUERIES viewer-intent queries across 3 distinct angles, never naming the brand."""
        base = input_data.query.strip()
        if not input_data.expand_queries:
            return [{"query": base, "angle": "audience_intent"}], "DIRECT", None

        heuristic_specs: list[dict[str, str]] = [
            {"query": base, "angle": "audience_intent"},
            {"query": f"{base} review", "angle": "concern_or_use_case"},
            {"query": f"{base} routine", "angle": "product_or_attribute"},
        ]

        brand_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", (input_data.brand_name or "").lower())
            if len(tok) >= 4
        }
        brand_full = (input_data.brand_name or "").strip().lower()

        def _contains_brand(q_str: str) -> bool:
            ql = q_str.lower()
            if brand_full and brand_full in ql:
                return True
            if brand_tokens and any(re.search(rf"\b{re.escape(t)}\b", ql) for t in brand_tokens):
                return True
            return False

        def _dedupe_specs(specs: list[dict[str, str]]) -> list[dict[str, str]]:
            out: list[dict[str, str]] = []
            seen_sigs: set[tuple[str, ...]] = set()
            seen_angles: set[str] = set()
            for sp in specs:
                q_txt = sp["query"].strip()
                if not q_txt or _contains_brand(q_txt):
                    continue
                sig = tuple(sorted(set(re.findall(r"[a-z0-9]+", q_txt.lower()))))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                seen_angles.add(sp["angle"])
                out.append({"query": q_txt, "angle": sp["angle"]})
                if len(out) >= MAX_SEARCH_QUERIES:
                    break
            return out

        prompt = f"""
Generate {MAX_SEARCH_QUERIES} YouTube video search queries designed to find INDIVIDUAL CREATOR videos (reviews, routines, honest guides), NOT official brand channels.

Return one query for EACH distinct angle:
1. angle="audience_intent": audience-intent topic phrase for the target niche and country (e.g. "indian marathon gear honest review")
2. angle="concern_or_use_case": a specific problem, activity, or use-case phrase matching the category (e.g. "long distance cushion shoe durability test")
3. angle="product_or_attribute": a key attribute, material, or product-format phrase (e.g. "breathable carbon plate shoe review")

Context:
- Target Niche: {base}
- Product Category: {input_data.product_category or base}
- Target Country: {input_data.target_country or 'Global'}
- Brief Overview: {input_data.brand_description or 'N/A'}

STRICT RULES:
- NONE of the queries may contain the brand name ("{input_data.brand_name or ''}").
- Keep all {MAX_SEARCH_QUERIES} queries distinct (do not repeat near-identical phrasing).
"""
        system_prompt = (
            "You are a creator discovery specialist generating diverse, non-branded YouTube search queries."
        )
        default_angles = ("audience_intent", "concern_or_use_case", "product_or_attribute")
        try:
            res = await self.llm_service.generate_structured(
                prompt=prompt,
                schema=ExpandedSearchQueries,
                system_prompt=system_prompt,
            )
            parsed: list[dict[str, str]] = []
            for idx, item in enumerate(res.queries):
                if isinstance(item, ExpandedQueryItem):
                    parsed.append({"query": item.query, "angle": item.angle})
                else:
                    parsed.append({"query": str(item), "angle": default_angles[min(idx, 2)]})
            cleaned = _dedupe_specs(parsed)
            if len(cleaned) < MAX_SEARCH_QUERIES:
                used_sigs = {tuple(sorted(set(re.findall(r"[a-z0-9]+", c["query"].lower())))) for c in cleaned}
                used_angles = {c["angle"] for c in cleaned}
                for fb in heuristic_specs:
                    if len(cleaned) >= MAX_SEARCH_QUERIES:
                        break
                    sig = tuple(sorted(set(re.findall(r"[a-z0-9]+", fb["query"].lower()))))
                    if sig in used_sigs:
                        continue
                    angle = fb["angle"] if fb["angle"] not in used_angles else next(
                        (a for a in default_angles if a not in used_angles), fb["angle"]
                    )
                    cleaned.append({"query": fb["query"], "angle": angle})
                    used_sigs.add(sig)
                    used_angles.add(angle)
            if cleaned:
                return cleaned, "LLM", None
            return heuristic_specs, "HEURISTIC_FALLBACK", "empty_llm_queries"
        except Exception as e:
            reason = classify_llm_error(e)
            logger.warning(f"[ResearchAgent] Query expansion failed ({reason}); using heuristic queries.")
            return heuristic_specs, "HEURISTIC_FALLBACK", reason

    async def run(self, input_data: ResearchInput) -> ResearchOutput:
        """Executes multi-platform creator search and logs execution metrics."""
        start_time = time.perf_counter()
        logger.info(
            f"[ResearchAgent] Starting discovery for query: '{input_data.query}', "
            f"target: {input_data.target_count}, force_fixture={input_data.force_fixture}"
        )

        strict_live = (not input_data.force_fixture) and (not input_data.allow_fixture_fallback)
        query_specs, q_source, q_fallback = await self._expand_search_queries(input_data)
        queries_used = [sp["query"] for sp in query_specs]
        query_details = [
            {"query": sp["query"], "angle": sp["angle"], "new_unique_channels": 0}
            for sp in query_specs
        ]

        try:
            if not input_data.force_fixture:
                est = estimate_youtube_quota(
                    max_creators=input_data.target_count,
                    num_queries=len(queries_used),
                )
                if est["total_units"] > QUOTA_GUARD_LIMIT and not input_data.allow_high_quota:
                    raise RuntimeError(
                        f"Estimated YouTube API quota ({est['total_units']} units) exceeds QUOTA_GUARD_LIMIT "
                        f"({QUOTA_GUARD_LIMIT}). Re-run with --allow-high-quota to override."
                    )
                fetch_count = min(est["candidate_pool_size"], 50)
            else:
                fetch_count = input_data.target_count

            search_kwargs: dict = {
                "query": queries_used[0],
                "queries": queries_used,
                "max_results": fetch_count,
                "region_code": map_country_to_region_code(input_data.target_country),
                "force_fixture": input_data.force_fixture,
                "min_followers": input_data.min_followers,
                "max_followers": input_data.max_followers,
                "target_count": None if input_data.force_fixture else input_data.target_count,
            }
            if input_data.youtube_api_key:
                search_kwargs["api_key_override"] = input_data.youtube_api_key
            if strict_live:
                search_kwargs["strict_live"] = True
            if input_data.allow_high_quota:
                search_kwargs["allow_high_quota"] = True

            creators, attribution = await self.youtube_adapter.search_creators(**search_kwargs)

            resolved_source: Literal["LIVE_API", "FIXTURE_DATA"] = (
                "LIVE_API" if "LIVE_API" in attribution else "FIXTURE_DATA"
            )
            partial_error = attribution if "partial" in attribution.lower() else None
            for c in creators:
                if c.data_source == "UNSPECIFIED":
                    c.data_source = resolved_source

            meta = getattr(self.youtube_adapter, "last_discovery_meta", {}) or {}
            candidates_found = meta.get("candidates_found", len(creators))
            in_follower_range = meta.get("in_follower_range", len(creators))
            examined_for_content = meta.get("examined_for_content", len(creators))
            prefilter_counts = meta.get("prefilter_counts", {})
            discovery_strategy = meta.get("discovery_strategy", "fixture" if resolved_source == "FIXTURE_DATA" else "video_search")
            raw_yields = {y["query"]: y["new_unique_channels"] for y in meta.get("query_yields", [])}
            query_details = [
                {
                    "query": sp["query"],
                    "angle": sp["angle"],
                    "new_unique_channels": raw_yields.get(sp["query"], 0),
                }
                for sp in query_specs
            ]

            api_count = sum(1 for c in creators if c.data_source == "LIVE_API")
            fixture_count = sum(1 for c in creators if c.data_source == "FIXTURE_DATA")

            dedup_count = 0
            for c in creators:
                if self.repo.is_creator_contacted(c.platform.value, c.platform_id):
                    dedup_count += 1
                    logger.debug(f"[ResearchAgent] Creator {c.handle} was already contacted in an earlier campaign.")

            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="discovery_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="ResearchAgent",
                    action="search_creators",
                    status="COMPLETED",
                    duration_ms=elapsed_ms,
                    input_summary=f"queries={queries_used}, count={input_data.target_count}",
                    output_summary=(
                        f"candidates_found={candidates_found}, in_follower_range={in_follower_range}, "
                        f"examined={examined_for_content}, source={resolved_source}"
                    ),
                )
            )

            return ResearchOutput(
                creators=creators,
                total_found=len(creators),
                source_attribution=attribution,
                data_source=resolved_source,
                api_results_count=api_count,
                fixture_results_count=fixture_count,
                search_query=input_data.query,
                queries_used=queries_used,
                query_details=query_details,
                query_reasoning_source=q_source,
                query_fallback_reason=q_fallback,
                candidates_found=candidates_found,
                in_follower_range=in_follower_range,
                examined_for_content=examined_for_content,
                prefilter_counts=prefilter_counts,
                discovery_strategy=discovery_strategy,
                deduplicated_count=dedup_count,
                execution_time_ms=elapsed_ms,
                error=partial_error,
            )

        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = mask_secrets(
                f"Research discovery failed: {e}",
                extra_secrets=[input_data.youtube_api_key or ""],
            )
            logger.error(f"[ResearchAgent] {err_msg}")

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="discovery_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="ResearchAgent",
                    action="search_creators",
                    status="FAILED",
                    duration_ms=elapsed_ms,
                    error_message=err_msg,
                )
            )

            resolved_on_err: Literal["LIVE_API", "FIXTURE_DATA"] = (
                "FIXTURE_DATA" if input_data.force_fixture else "LIVE_API"
            )
            return ResearchOutput(
                creators=[],
                total_found=0,
                source_attribution=f"{resolved_on_err} (Error)",
                data_source=resolved_on_err,
                api_results_count=0,
                fixture_results_count=0,
                search_query=input_data.query,
                queries_used=queries_used,
                query_details=query_details,
                query_reasoning_source=q_source,
                query_fallback_reason=q_fallback,
                execution_time_ms=elapsed_ms,
                error=err_msg,
            )

    def _map_country_to_region_code(self, country: str) -> Optional[str]:
        """Maps human country name to ISO 3166-1 alpha-2 code for YouTube API."""
        return map_country_to_region_code(country)
