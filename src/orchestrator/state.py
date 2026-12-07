"""LangGraph Shared State definition for the Creator Intelligence ecosystem."""

from typing import Any, Optional, TypedDict
from models.creator import Creator, DiscoveredCreator, EnrichedCreator
from models.schemas import (
    ApprovalRecord,
    BrandBrief,
    ContentIntelligenceReport,
    OutreachRecord,
    PersonalizedOutreachDraft,
)


class CreatorState(TypedDict, total=False):
    """Central shared state dictionary passed across LangGraph nodes.
    
    Adheres strictly to the Gravity CLI runtime contract:
    - inputs: Ingests the person's form answers.
    - memory: The platform notebook.
    - result: Mandatory final output consumed by GenUI.
    - corpus: Optional structured multi-format document.
    """
    # Gravity runtime conventions
    inputs: dict[str, Any]
    memory: dict[str, Any]
    actions: list[str]
    action: Optional[str]
    action_inputs: dict[str, Any]
    result: dict[str, Any]
    corpus: dict[str, Any]

    # Core business state
    campaign_id: str
    brand_brief: BrandBrief
    data_source: str
    api_results_count: int
    fixture_results_count: int
    queries_used: list[str]
    query_details: list[dict[str, Any]]
    query_reasoning_source: str
    query_fallback_reason: Optional[str]
    candidates_found: int
    in_follower_range: int
    examined_for_content: int
    prefilter_counts: dict[str, int]
    discovery_strategy: str
    discovery_error: Optional[str]
    discovered_creators: list[DiscoveredCreator]
    evaluated_creators: list[Creator]
    qualified_creators: list[Creator]
    review_creators: list[Creator]
    rejected_creators: list[Creator]
    enriched_creators: list[Creator]
    enriched_review_creators: list[Creator]
    content_reports: dict[str, ContentIntelligenceReport]
    outreach_drafts: list[PersonalizedOutreachDraft]
    approval_batch: list[ApprovalRecord]
    outreach_history: list[OutreachRecord]
    outreach_batches: list[dict[str, Any]]
    reviewer_guidance_applied: list[str]

    # Diagnostics & Tracing
    execution_trace: list[dict[str, Any]]
    errors: list[str]
    warnings: list[str]
    current_step: str
