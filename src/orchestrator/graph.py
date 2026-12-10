"""Complete Multi-Agent LangGraph Orchestration Flow.

Coordinates 6 specialized agents across 7 workflow stages:
Brand Brief -> Research -> Evaluation -> [Conditional Router] ->
Enrichment -> Content Intelligence -> Personalization -> Human Approval / Outreach -> Finalize
"""

import json
import os
from pathlib import Path
from typing import Any, Optional
from langgraph.graph import END, StateGraph

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput
from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, build_shortfall_explanation
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import PersonalizationAgent, PersonalizationInput
from agents.research_agent import MAX_SEARCH_QUERIES, MAX_SEARCH_ROUNDS, ResearchAgent, ResearchInput
from database.repository import CreatorRepository
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    EmailStatus,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from orchestrator.state import CreatorState
from outreach.feedback_memory import get_feedback_memory
from outreach.senders import get_sender_for_mode
from tools.youtube_search import QUOTA_GUARD_LIMIT, estimate_youtube_quota
from utils.config import get_config
from utils.logging import logger
from utils.reporting import write_run_reports
from utils.security import mask_secrets

try:
    import gravity  # preinstalled on hosted Gravity platform; not on PyPI
except ImportError:
    gravity = None

ASK_OUTREACH_QUESTION = "Approve outreach drafts?"


def _read_gravity_answers_env(question: str) -> Optional[str]:
    """Read local `gravity run --answer` overrides from GRAVITY_ANSWERS env var."""
    raw = os.getenv("GRAVITY_ANSWERS", "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not parsed:
        return None
    for key in (question, "review", "approve", "outreach"):
        if key in parsed and parsed[key] is not None:
            return str(parsed[key])
    if len(parsed) == 1:
        return str(next(iter(parsed.values())))
    return None


def interactive_review_prompt(
    drafts: list[PersonalizedOutreachDraft],
) -> tuple[list[ApprovalRecord], list[PersonalizedOutreachDraft]]:
    """Interactive CLI reviewer prompt for --interactive local runs."""
    records: list[ApprovalRecord] = []
    updated_drafts: list[PersonalizedOutreachDraft] = []
    batch_decision: Optional[ApprovalStatus] = None

    print("\n--- Interactive Human Review ---")
    for idx, draft in enumerate(drafts, start=1):
        if batch_decision is not None:
            records.append(
                ApprovalRecord(
                    draft_id=draft.draft_id,
                    creator_id=draft.creator_id,
                    status=batch_decision,
                    reviewed_by="Interactive CLI Reviewer",
                    feedback_or_edits=f"Batch decision: {batch_decision.value}",
                )
            )
            updated_drafts.append(draft)
            continue

        print(f"\n[{idx}/{len(drafts)}] To: {draft.recipient_name} <{draft.recipient_email or 'NO EMAIL'}>")
        print(f"Subject: {draft.subject_line}")
        print(f"Anchor:  {draft.referenced_anchor_title} ({draft.referenced_anchor_url})")
        print(f"Body:\n{draft.pitch_body}\n")
        choice = input("Action ([a]pprove / [e]dit / [r]eject / [p]ending / [A]pprove all / [R]eject all): ").strip()

        if choice == "A":
            batch_decision = ApprovalStatus.APPROVED
            status, notes = ApprovalStatus.APPROVED, "Approved all via CLI"
        elif choice == "R":
            batch_decision = ApprovalStatus.REJECTED
            status, notes = ApprovalStatus.REJECTED, "Rejected all via CLI"
        elif choice.lower() == "a":
            status, notes = ApprovalStatus.APPROVED, None
        elif choice.lower() == "r":
            status = ApprovalStatus.REJECTED
            notes = input("Rejection note (optional): ").strip() or "Rejected via CLI"
        elif choice.lower() == "e":
            new_subject = input(f"New subject (Enter to keep): ").strip()
            new_body = input(f"New pitch body (Enter to keep): ").strip()
            notes = input("Edit note (optional): ").strip() or "Edited via CLI"
            draft = draft.model_copy(
                update={
                    "subject_line": new_subject or draft.subject_line,
                    "pitch_body": new_body or draft.pitch_body,
                }
            )
            confirm = input("Approve edited draft now? [y/N]: ").strip().lower()
            status = ApprovalStatus.APPROVED if confirm == "y" else ApprovalStatus.PENDING
        else:
            status, notes = ApprovalStatus.PENDING, "Left pending via CLI"

        records.append(
            ApprovalRecord(
                draft_id=draft.draft_id,
                creator_id=draft.creator_id,
                status=status,
                reviewed_by="Interactive CLI Reviewer",
                feedback_or_edits=notes,
            )
        )
        updated_drafts.append(draft)

    return records, updated_drafts


def create_multiagent_workflow(
    research_agent: Optional[ResearchAgent] = None,
    evaluation_agent: Optional[EvaluationAgent] = None,
    enrichment_agent: Optional[CreatorEnrichmentAgent] = None,
    content_agent: Optional[ContentIntelligenceAgent] = None,
    personalization_agent: Optional[PersonalizationAgent] = None,
    outreach_agent: Optional[ApprovalAndOutreachAgent] = None,
    repository: Optional[CreatorRepository] = None,
    report_out_dir: Optional[str | Path] = None,
):
    """Constructs the complete LangGraph workflow (6 specialized agents across 7 workflow stages)."""
    repo = repository or CreatorRepository()
    r_agent = research_agent or ResearchAgent(repository=repo)
    e_agent = evaluation_agent or EvaluationAgent(repository=repo)
    en_agent = enrichment_agent or CreatorEnrichmentAgent(repository=repo)
    ci_agent = content_agent or ContentIntelligenceAgent(repository=repo)
    p_agent = personalization_agent or PersonalizationAgent(repository=repo)
    o_agent = outreach_agent or ApprovalAndOutreachAgent(repository=repo)

    def _decide_next_search_step(state: CreatorState) -> tuple[str, Optional[str]]:
        """Determine whether to replan another search round or exit to enrichment/finalize."""
        brief = state.get("brand_brief")
        target = brief.target_creator_count if brief else 5
        qualified = state.get("qualified_creators", [])
        raw_inputs = state.get("inputs", {})
        requested_live = str(raw_inputs.get("data_source", "fixture")).strip().lower() == "live"
        actual_live = state.get("data_source") == "LIVE_API"
        rounds_used = int(state.get("rounds_used") or len(state.get("search_rounds") or []) or 1)
        max_rounds = int(state.get("max_search_rounds") or MAX_SEARCH_ROUNDS)
        allow_high_quota = bool(raw_inputs.get("allow_high_quota", False))
        total_quota = int(state.get("total_quota_units_used") or 0)
        latest_new = int(state.get("latest_round_new_count") or 0)
        discovery_error = state.get("discovery_error")

        if len(qualified) >= target:
            return "enrichment", "target_met"
        if not (requested_live and actual_live):
            return ("enrichment" if qualified else "finalize"), "fixture_source"
        if discovery_error:
            return ("enrichment" if qualified else "finalize"), "search_error"
        if latest_new <= 0:
            return ("enrichment" if qualified else "finalize"), "no_new_candidates"
        if rounds_used >= max_rounds:
            return ("enrichment" if qualified else "finalize"), "max_rounds"

        consumed_tokens = set(state.get("consumed_page_tokens") or [])
        has_next_page = any(
            d.get("next_page_token") and str(d["next_page_token"]) not in consumed_tokens
            for d in (state.get("query_details") or [])
        )
        next_est = estimate_youtube_quota(
            max_creators=target,
            num_queries=MAX_SEARCH_QUERIES + (1 if has_next_page else 0),
        )
        if (not allow_high_quota) and (total_quota + next_est["total_units"] > QUOTA_GUARD_LIMIT):
            return ("enrichment" if qualified else "finalize"), "quota_budget"

        return "replan", None

    # --------------------------------------------------------------------------
    # Node 1: Research and Discovery
    # --------------------------------------------------------------------------
    async def research_node(state: CreatorState) -> dict[str, Any]:
        """Discovers creators matching brand niche requirements (round-aware & resume-safe)."""
        logger.info("[GraphNode: research_node] Executing creator discovery...")

        raw_inputs = state.get("inputs", {})
        sanitized_inputs = {k: v for k, v in raw_inputs.items() if k != "youtube_api_key"}

        # Idempotent re-entry guard when search loop already finished
        if state.get("stop_reason") is not None and not state.get("next_round_query_specs"):
            return {
                "inputs": sanitized_inputs,
                "latest_round_creators": [],
                "latest_round_new_count": 0,
                "current_step": "research_completed",
            }

        brief = state.get("brand_brief")
        if not brief:
            brief = BrandBrief(
                brand_name=raw_inputs.get("brand_name", "Demo Brand"),
                brand_description=raw_inputs.get("brand_description", "Direct-to-consumer consumer goods brand"),
                product_category=raw_inputs.get("product_category", "Consumer Goods"),
                target_niche=raw_inputs.get("target_niche", "Product reviews & lifestyle"),
                target_country=raw_inputs.get("target_country", "India"),
                min_followers=int(raw_inputs.get("min_followers", 10000)),
                max_followers=int(raw_inputs.get("max_followers", 100000)),
                min_engagement_rate=float(raw_inputs.get("min_engagement_rate", 2.0)),
                target_creator_count=int(raw_inputs.get("target_creator_count", 5)),
                collaboration_offer=(raw_inputs.get("collaboration_offer") or None),
            )

        # Register campaign once in SQLite across all rounds
        campaign_id = state.get("campaign_id") or repo.create_campaign(brief)

        data_source_in = str(raw_inputs.get("data_source", "fixture")).strip().lower()
        force_fixture = data_source_in != "live"
        youtube_api_key = raw_inputs.get("youtube_api_key") or None

        raw_max_rounds = raw_inputs.get("max_search_rounds")
        if raw_max_rounds not in (None, ""):
            max_search_rounds = max(1, min(MAX_SEARCH_ROUNDS, int(raw_max_rounds)))
        else:
            max_search_rounds = int(state.get("max_search_rounds") or MAX_SEARCH_ROUNDS)

        prior_rounds = list(state.get("search_rounds") or [])
        round_num = len(prior_rounds) + 1
        seen_ids = list(dict.fromkeys(state.get("seen_channel_ids") or []))
        seen_set = set(seen_ids)
        consumed_tokens = list(dict.fromkeys(state.get("consumed_page_tokens") or []))
        query_specs_override = state.get("next_round_query_specs") or None
        page_requests = list(state.get("next_round_page_requests") or [])

        research_out = await r_agent.run(
            ResearchInput(
                query=brief.target_niche,
                brand_name=brief.brand_name,
                target_country=brief.target_country,
                product_category=brief.product_category,
                brand_description=brief.brand_description,
                target_count=brief.target_creator_count,
                min_followers=brief.min_followers,
                max_followers=brief.max_followers,
                force_fixture=force_fixture,
                expand_queries=(not force_fixture),
                allow_high_quota=bool(raw_inputs.get("allow_high_quota", False)),
                youtube_api_key=youtube_api_key,
                campaign_id=campaign_id,
                query_specs_override=query_specs_override,
                query_reasoning_source_override=state.get("next_round_query_source"),
                query_fallback_reason_override=state.get("next_round_query_fallback"),
                seen_channel_ids=seen_ids,
                page_requests=page_requests,
            )
        )

        # Deduplicate against previously seen channel IDs (protects stubbed adapters too)
        new_creators = [c for c in research_out.creators if c.platform_id not in seen_set]
        updated_seen = seen_ids + [c.platform_id for c in new_creators]
        for req in page_requests:
            tok = str(req.get("page_token") or "").strip()
            if tok and tok not in consumed_tokens:
                consumed_tokens.append(tok)

        prior_discovered = list(state.get("discovered_creators") or [])
        merged_discovered = prior_discovered + new_creators
        prior_queries_used = list(state.get("queries_used") or [])
        merged_queries_used = prior_queries_used + [
            q for q in research_out.queries_used if q not in prior_queries_used
        ]
        prior_query_details = list(state.get("query_details") or [])
        merged_query_details = prior_query_details + list(research_out.query_details)

        prior_prefilter = dict(state.get("prefilter_counts") or {})
        merged_prefilter = {
            "below_min_followers": int(prior_prefilter.get("below_min_followers", 0))
            + int((research_out.prefilter_counts or {}).get("below_min_followers", 0)),
            "above_max_followers": int(prior_prefilter.get("above_max_followers", 0))
            + int((research_out.prefilter_counts or {}).get("above_max_followers", 0)),
        }

        round_entry = {
            "round": round_num,
            "queries": list(research_out.query_details),
            "page_tokens_used": [req.get("page_token") for req in page_requests if req.get("page_token")],
            "candidates_found": research_out.candidates_found,
            "in_follower_range": research_out.in_follower_range,
            "examined_for_content": research_out.examined_for_content,
            "evaluated": 0,
            "qualified_added": 0,
            "review_added": 0,
            "rejected_added": 0,
            "api_results_count": research_out.api_results_count,
            "fixture_results_count": research_out.fixture_results_count,
            "quota_units_used": research_out.quota_units_used,
            "query_reasoning_source": research_out.query_reasoning_source,
            "query_fallback_reason": research_out.query_fallback_reason,
        }
        updated_rounds = prior_rounds + [round_entry]

        prov_hist = list(state.get("query_provenance_history") or [])
        if research_out.query_reasoning_source in ("LLM", "HEURISTIC_FALLBACK"):
            prov_hist.append(
                {
                    "stage": "query_expansion" if round_num == 1 else f"query_replan_r{round_num}",
                    "creator": brief.target_niche,
                    "source": research_out.query_reasoning_source,
                    "reason": research_out.query_fallback_reason,
                }
            )

        return {
            "inputs": sanitized_inputs,
            "campaign_id": campaign_id,
            "brand_brief": brief,
            "data_source": research_out.data_source,
            "api_results_count": sum(int(r.get("api_results_count", 0)) for r in updated_rounds),
            "fixture_results_count": sum(int(r.get("fixture_results_count", 0)) for r in updated_rounds),
            "queries_used": merged_queries_used,
            "query_details": merged_query_details,
            "query_reasoning_source": research_out.query_reasoning_source,
            "query_fallback_reason": research_out.query_fallback_reason,
            "query_provenance_history": prov_hist,
            "candidates_found": sum(int(r.get("candidates_found", 0)) for r in updated_rounds),
            "in_follower_range": sum(int(r.get("in_follower_range", 0)) for r in updated_rounds),
            "examined_for_content": sum(int(r.get("examined_for_content", 0)) for r in updated_rounds),
            "prefilter_counts": merged_prefilter,
            "discovery_strategy": research_out.discovery_strategy,
            "discovery_error": research_out.error,
            "discovered_creators": merged_discovered,
            "latest_round_creators": new_creators,
            "latest_round_new_count": len(new_creators),
            "seen_channel_ids": updated_seen,
            "consumed_page_tokens": consumed_tokens,
            "search_rounds": updated_rounds,
            "rounds_used": len(updated_rounds),
            "max_search_rounds": max_search_rounds,
            "total_quota_units_used": sum(int(r.get("quota_units_used", 0)) for r in updated_rounds),
            "next_round_query_specs": [],
            "next_round_page_requests": [],
            "next_round_query_source": None,
            "next_round_query_fallback": None,
            "stop_reason": None,
            "current_step": "research_completed",
        }

    # --------------------------------------------------------------------------
    # Node 2: Creator Evaluation
    # --------------------------------------------------------------------------
    async def evaluation_node(state: CreatorState) -> dict[str, Any]:
        """Evaluates new candidates in this round and accumulates PASS/REVIEW/FAIL across rounds."""
        logger.info("[GraphNode: evaluation_node] Executing multi-factor qualification...")
        brief = state["brand_brief"]

        # Idempotent re-entry guard when search already finished
        if state.get("stop_reason") is not None and not state.get("latest_round_creators") and state.get("evaluated_creators"):
            return {"current_step": "evaluation_completed"}

        prior_evaluated = list(state.get("evaluated_creators") or [])
        prior_qualified = list(state.get("qualified_creators") or [])
        prior_review = list(state.get("review_creators") or [])
        prior_rejected = list(state.get("rejected_creators") or [])
        already_eval_ids = {c.platform_id for c in prior_evaluated}

        round_candidates = state.get("latest_round_creators")
        if round_candidates is None:
            round_candidates = state.get("discovered_creators", [])
        to_eval = [c for c in round_candidates if c.platform_id not in already_eval_ids]

        rounds = [dict(r) for r in (state.get("search_rounds") or [])]

        if not to_eval:
            if not prior_evaluated:
                logger.warning("[GraphNode: evaluation_node] No candidates discovered.")
            next_state = {**state, "latest_round_new_count": len(to_eval)}
            _route, stop_reason = _decide_next_search_step(next_state)
            return {
                "evaluated_creators": prior_evaluated,
                "qualified_creators": prior_qualified,
                "review_creators": prior_review,
                "enriched_review_creators": state.get("enriched_review_creators") or [],
                "rejected_creators": prior_rejected,
                "stop_reason": stop_reason,
                "current_step": "evaluation_completed_empty" if not prior_evaluated else "evaluation_completed",
            }

        eval_out = await e_agent.run(
            EvaluationInput(
                brand_brief=brief,
                candidates=to_eval,
                campaign_id=state.get("campaign_id"),
            )
        )

        # Accumulate across rounds (deduplicated by platform_id) and rank top-K once over accumulated qualified
        def _merge_by_pid(existing: list[Any], incoming: list[Any]) -> list[Any]:
            seen_p = {c.platform_id for c in existing}
            return existing + [c for c in incoming if c.platform_id not in seen_p]

        merged_evaluated = _merge_by_pid(prior_evaluated, eval_out.evaluated_creators)
        merged_qualified = _merge_by_pid(prior_qualified, eval_out.passed)
        merged_qualified.sort(
            key=lambda c: (
                c.evaluation.niche_relevance_score if c.evaluation else 0.0,
                (c.metrics.views_based_er or 0.0) if c.metrics else 0.0,
                c.follower_count or 0,
            ),
            reverse=True,
        )
        merged_qualified = merged_qualified[: brief.target_creator_count]
        merged_review = _merge_by_pid(prior_review, eval_out.review)
        merged_rejected = _merge_by_pid(prior_rejected, eval_out.failed)

        if rounds:
            rounds[-1]["evaluated"] = len(eval_out.evaluated_creators)
            rounds[-1]["qualified_added"] = len(eval_out.passed)
            rounds[-1]["review_added"] = len(eval_out.review)
            rounds[-1]["rejected_added"] = len(eval_out.failed)

        post_state: CreatorState = {
            **state,
            "evaluated_creators": merged_evaluated,
            "qualified_creators": merged_qualified,
            "review_creators": merged_review,
            "rejected_creators": merged_rejected,
            "search_rounds": rounds,
        }
        _route, stop_reason = _decide_next_search_step(post_state)

        return {
            "evaluated_creators": merged_evaluated,
            "qualified_creators": merged_qualified,
            "review_creators": merged_review,
            "rejected_creators": merged_rejected,
            "search_rounds": rounds,
            "stop_reason": stop_reason,
            "current_step": "evaluation_completed",
        }

    # --------------------------------------------------------------------------
    # Replan Node (builds next round's queries + highest-yield nextPageToken)
    # --------------------------------------------------------------------------
    async def replan_node(state: CreatorState) -> dict[str, Any]:
        """Builds new non-branded queries and selects highest-yield nextPageToken for the next search round."""
        logger.info("[GraphNode: replan_node] Replanning search queries after shortfall...")
        brief = state["brand_brief"]
        evaluated = state.get("evaluated_creators", [])
        qualified = state.get("qualified_creators", [])
        shortfall = build_shortfall_explanation(
            evaluated_creators=evaluated,
            qualified_count=len(qualified),
            target_creator_count=brief.target_creator_count,
            prefilter_counts=state.get("prefilter_counts"),
            min_engagement_rate=brief.min_engagement_rate,
        )
        reason_counts = (shortfall or {}).get("reason_counts") or {}
        specs, q_source, q_fallback, page_reqs = await r_agent.replan_search_queries(
            brief=brief,
            previous_query_details=state.get("query_details", []),
            shortfall_reason_counts=reason_counts,
            consumed_page_tokens=set(state.get("consumed_page_tokens") or []),
        )
        return {
            "next_round_query_specs": specs,
            "next_round_page_requests": page_reqs,
            "next_round_query_source": q_source,
            "next_round_query_fallback": q_fallback,
            "current_step": "replan_completed",
        }

    # --------------------------------------------------------------------------
    # Conditional Router after Evaluation
    # --------------------------------------------------------------------------
    def route_after_evaluation(state: CreatorState) -> str:
        """Routes to replan when shortfall + budget/rounds remain; else enrichment or finalize."""
        next_step, stop_reason = _decide_next_search_step(state)
        if next_step == "replan":
            logger.info("[GraphRouter] Shortfall with budget remaining. Routing to replan.")
        elif next_step == "enrichment":
            logger.info(
                f"[GraphRouter] {len(state.get('qualified_creators', []))} creators qualified "
                f"(stop_reason={stop_reason}). Routing to enrichment."
            )
        else:
            logger.warning(f"[GraphRouter] Zero creators passed evaluation (stop_reason={stop_reason}). Routing to finalize.")
        return next_step

    # --------------------------------------------------------------------------
    # Node 3: Creator Enrichment
    # --------------------------------------------------------------------------
    async def enrichment_node(state: CreatorState) -> dict[str, Any]:
        """Extracts public business emails and linked social handles."""
        if state.get("stop_reason") is not None and state.get("enriched_creators") and state.get("outreach_drafts"):
            return {"current_step": "enrichment_completed"}
        logger.info("[GraphNode: enrichment_node] Extracting contact intelligence...")
        qualified = state.get("qualified_creators", [])
        campaign_id = state.get("campaign_id")

        enrich_out = await en_agent.run(
            EnrichmentInput(creators=qualified, include_review=False, campaign_id=campaign_id)
        )

        # Also enrich review creators if available, keeping them separate from qualified
        review = state.get("review_creators", [])
        enriched_review = []
        if review:
            review_enrich_out = await en_agent.run(
                EnrichmentInput(creators=review, include_review=True, campaign_id=campaign_id)
            )
            enriched_review = review_enrich_out.enriched_creators

        return {
            "enriched_creators": enrich_out.enriched_creators,
            "qualified_creators": enrich_out.enriched_creators,
            "enriched_review_creators": enriched_review,
            "current_step": "enrichment_completed",
        }

    # --------------------------------------------------------------------------
    # Node 4: Content Intelligence
    # --------------------------------------------------------------------------
    async def content_intel_node(state: CreatorState) -> dict[str, Any]:
        """Analyzes recent videos, extracts recurring themes, checks own-brand conflict, and selects anchor content."""
        if state.get("stop_reason") is not None and state.get("content_reports") and state.get("outreach_drafts"):
            return {"current_step": "content_intel_completed"}
        logger.info("[GraphNode: content_intel_node] Analyzing content catalogs...")
        brief = state["brand_brief"]
        qualified = list(state.get("qualified_creators", []))
        review_existing = list(state.get("review_creators", []))
        enriched_review_existing = list(state.get("enriched_review_creators", []))

        ci_out = await ci_agent.run(
            ContentIntelligenceInput(
                creators=qualified,
                brand_brief=brief,
                campaign_id=state.get("campaign_id"),
            )
        )

        clean_qualified = []
        moved_to_review = []
        for creator in qualified:
            rep = ci_out.reports.get(creator.id)
            if rep and rep.own_brand_signal in ("possible", "likely"):
                evidence = rep.own_brand_evidence or rep.own_brand_signal
                reason = f"possible competing/own brand: {evidence}"
                logger.warning(f"[GraphNode: content_intel_node] Moving @{creator.handle} to REVIEW ({reason})")
                creator.outreach_status = OutreachStatus.NEEDS_REVIEW
                if creator.evaluation:
                    creator.evaluation.classification = QualificationCategory.REVIEW
                    if reason not in creator.evaluation.rejection_reasons:
                        creator.evaluation.rejection_reasons.append(reason)
                    repo.save_evaluation(creator.id, creator.evaluation)
                repo.upsert_creator(creator)
                moved_to_review.append(creator)
            else:
                clean_qualified.append(creator)

        return {
            "content_reports": ci_out.reports,
            "qualified_creators": clean_qualified,
            "enriched_creators": clean_qualified,
            "review_creators": review_existing + moved_to_review,
            "enriched_review_creators": enriched_review_existing + moved_to_review,
            "current_step": "content_intel_completed",
        }

    def route_after_content_intel(state: CreatorState) -> str:
        """Skip personalization when own-brand conflict filtering leaves zero clean qualified creators."""
        if state.get("qualified_creators"):
            return "personalization"
        logger.warning("[GraphRouter] Zero unflagged qualified creators remain after content_intel. Routing to finalize.")
        return "finalize"

    # --------------------------------------------------------------------------
    # Node 5: Personalization
    # --------------------------------------------------------------------------
    async def personalization_node(state: CreatorState) -> dict[str, Any]:
        """Drafts bespoke, evidence-grounded collaboration pitches."""
        if state.get("stop_reason") is not None and state.get("outreach_drafts"):
            return {"current_step": "personalization_completed"}
        logger.info("[GraphNode: personalization_node] Drafting individualized pitches...")
        brief = state["brand_brief"]
        qualified = state.get("qualified_creators", [])
        reports = state.get("content_reports", {})
        campaign_id = state.get("campaign_id", "default_campaign")
        feedback_mem = get_feedback_memory(repo)
        guidance_rows = feedback_mem.get_recent_rejection_feedback(brief.brand_name, limit=5)
        reviewer_guidance = [r["reason"] for r in guidance_rows if r.get("reason")]

        p_out = await p_agent.run(
            PersonalizationInput(
                brand_brief=brief,
                creators=qualified,
                content_reports=reports,
                reviewer_guidance=reviewer_guidance,
                campaign_id=campaign_id,
            )
        )

        return {
            "outreach_drafts": p_out.drafts,
            "reviewer_guidance_applied": reviewer_guidance,
            "current_step": "personalization_completed",
        }

    # --------------------------------------------------------------------------
    # Node 6a: Human Review (gravity.ask / inputs["approvals"] / CLI interactive)
    # --------------------------------------------------------------------------
    async def human_review_node(state: CreatorState) -> dict[str, Any]:
        """Collects and persists human approval decisions before any outreach dispatch.

        Runs gravity.ask() early in its own node because hosted runs re-run the node
        from its start on resume.
        """
        logger.info("[GraphNode: human_review_node] Collecting human approval decisions...")
        campaign_id = state.get("campaign_id", "default_campaign")
        drafts = list(state.get("outreach_drafts", []))
        inputs = state.get("inputs", {})

        for draft in drafts:
            repo.save_outreach_draft(campaign_id, draft)

        approval_records: list[ApprovalRecord] = list(state.get("approval_batch") or [])
        if (not approval_records or inputs.get("approvals")) and drafts:
            raw_approvals = inputs.get("approvals", [])
            if raw_approvals:
                approval_records = [
                    ApprovalRecord(
                        draft_id=a["draft_id"],
                        creator_id=a.get("creator_id", ""),
                        status=ApprovalStatus(a.get("status", "PENDING")),
                        reviewed_by=a.get("reviewed_by", "Human Reviewer"),
                        feedback_or_edits=a.get("feedback_or_edits"),
                    )
                    for a in raw_approvals
                ]
            elif (gravity is not None and hasattr(gravity, "ask")) or _read_gravity_answers_env(ASK_OUTREACH_QUESTION) is not None:
                reports_map = state.get("content_reports", {})
                creators_map = {c.id: c for c in state.get("qualified_creators", [])}
                has_hosted_ask = gravity is not None and hasattr(gravity, "ask")
                # GRAVITY_ANSWERS / batch shortcut is honored ONLY locally when gravity SDK is absent;
                # hosted runs ignore env shortcuts and always invoke per-draft gravity.ask().
                shortcut_answer = None if has_hosted_ask else _read_gravity_answers_env(ASK_OUTREACH_QUESTION)
                approval_records = []

                if shortcut_answer is not None:
                    ans_norm = str(shortcut_answer or "keep_pending").strip().lower()
                    if ans_norm in ("approve_all", "approve", "yes"):
                        chosen_status = ApprovalStatus.APPROVED
                    elif ans_norm in ("reject_all", "reject", "no"):
                        chosen_status = ApprovalStatus.REJECTED
                    else:
                        chosen_status = ApprovalStatus.PENDING
                    for d in drafts:
                        existing_status, existing_by, existing_notes = repo.get_outreach_approval_details(d.draft_id)
                        if chosen_status == ApprovalStatus.APPROVED and existing_status == ApprovalStatus.REJECTED:
                            approval_records.append(
                                ApprovalRecord(
                                    draft_id=d.draft_id,
                                    creator_id=d.creator_id,
                                    status=ApprovalStatus.REJECTED,
                                    reviewed_by=existing_by or "Prior Rejection Preserved",
                                    feedback_or_edits=existing_notes or "Preserved prior per-draft REJECTED status",
                                )
                            )
                        else:
                            approval_records.append(
                                ApprovalRecord(
                                    draft_id=d.draft_id,
                                    creator_id=d.creator_id,
                                    status=chosen_status,
                                    reviewed_by="Gravity Reviewer (gravity.ask)",
                                    feedback_or_edits=f"gravity.ask={shortcut_answer}",
                                )
                            )
                else:
                    batch_override: Optional[ApprovalStatus] = None
                    batch_raw_answer: Optional[str] = None
                    for idx, d in enumerate(drafts):
                        existing_status, existing_by, existing_notes = repo.get_outreach_approval_details(d.draft_id)
                        if existing_status in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED):
                            # Idempotent on resume: skip already-decided drafts without re-asking.
                            approval_records.append(
                                ApprovalRecord(
                                    draft_id=d.draft_id,
                                    creator_id=d.creator_id,
                                    status=existing_status,
                                    reviewed_by=existing_by or "Prior Decision Preserved",
                                    feedback_or_edits=existing_notes,
                                )
                            )
                            continue

                        if batch_override is not None:
                            rec = ApprovalRecord(
                                draft_id=d.draft_id,
                                creator_id=d.creator_id,
                                status=batch_override,
                                reviewed_by="Gravity Reviewer (gravity.ask)",
                                feedback_or_edits=f"gravity.ask={batch_raw_answer}",
                            )
                            repo.update_outreach_approval(
                                message_id=d.draft_id,
                                status=rec.status,
                                reviewed_by=rec.reviewed_by or "Gravity Reviewer (gravity.ask)",
                                notes=rec.feedback_or_edits,
                            )
                            approval_records.append(rec)
                            continue

                        cr = creators_map.get(d.creator_id)
                        rep = reports_map.get(d.creator_id) or (cr.content_intelligence if cr else None)
                        inferred_name = (getattr(rep, "display_name", None) if rep else None) or "None"
                        own_brand_sig = getattr(rep, "own_brand_signal", "none") if rep else "none"
                        own_brand_ev = getattr(rep, "own_brand_evidence", None) if rep else None
                        promo_sig = getattr(rep, "promotes_competitors", "none") if rep else "none"
                        promo_ev = getattr(rep, "promotion_evidence", None) if rep else None

                        note_lines: list[str] = []
                        if own_brand_sig != "none" or own_brand_ev:
                            note_lines.append(f"Own-brand signal: {own_brand_sig} ({own_brand_ev or '-'})")
                        if promo_sig != "none" or promo_ev:
                            note_lines.append(f"Promotes competitors: {promo_sig} ({promo_ev or '-'})")
                        notes_block = ("\nReview Notes:\n- " + "\n- ".join(note_lines)) if note_lines else ""

                        ask_prompt = (
                            f"Review outreach draft {idx + 1}/{len(drafts)} ({d.draft_id}):\n"
                            f"Creator: {d.recipient_name}\n"
                            f"Name (model-inferred): {inferred_name}\n"
                            f"Subject: {d.subject_line}"
                            f"{notes_block}\n\n"
                            f"Pitch Body:\n{d.pitch_body}"
                        )

                        answer = gravity.ask(
                            ask_prompt,
                            options=["approve", "reject", "keep_pending"],
                            default="keep_pending",
                        )
                        ans_norm = str(answer or "keep_pending").strip().lower()
                        reason_text: Optional[str] = f"gravity.ask={answer}"

                        if ans_norm == "approve_all":
                            chosen_status = ApprovalStatus.APPROVED
                            batch_override = ApprovalStatus.APPROVED
                            batch_raw_answer = str(answer)
                        elif ans_norm == "reject_all":
                            chosen_status = ApprovalStatus.REJECTED
                            batch_override = ApprovalStatus.REJECTED
                            batch_raw_answer = str(answer)
                        elif ans_norm in ("approve", "yes"):
                            chosen_status = ApprovalStatus.APPROVED
                        elif ans_norm in ("reject", "no"):
                            chosen_status = ApprovalStatus.REJECTED
                            reason_prompt = f"Optional rejection reason for {d.recipient_name} ({d.draft_id}):"
                            reason_ans = gravity.ask(reason_prompt)
                            reason_clean = str(reason_ans or "").strip()
                            reason_text = reason_clean or "Rejected via gravity.ask"
                            if reason_clean:
                                brand_obj = state.get("brand_brief")
                                b_name = brand_obj.brand_name if brand_obj else str(inputs.get("brand_name", "Demo Brand"))
                                get_feedback_memory(repo).record_rejection_feedback(
                                    brand_name=b_name,
                                    draft_id=d.draft_id,
                                    creator_id=d.creator_id,
                                    reason=reason_clean,
                                    campaign_id=campaign_id,
                                )
                        else:
                            chosen_status = ApprovalStatus.PENDING

                        repo.update_outreach_approval(
                            message_id=d.draft_id,
                            status=chosen_status,
                            reviewed_by="Gravity Reviewer (gravity.ask)",
                            notes=reason_text,
                        )
                        approval_records.append(
                            ApprovalRecord(
                                draft_id=d.draft_id,
                                creator_id=d.creator_id,
                                status=chosen_status,
                                reviewed_by="Gravity Reviewer (gravity.ask)",
                                feedback_or_edits=reason_text,
                            )
                        )
            elif inputs.get("interactive"):
                approval_records, drafts = interactive_review_prompt(drafts)
            else:
                approval_records = [
                    ApprovalRecord(
                        draft_id=d.draft_id,
                        creator_id=d.creator_id,
                        status=ApprovalStatus.PENDING,
                        reviewed_by="Unreviewed",
                    )
                    for d in drafts
                ]

        for rec in approval_records:
            repo.update_outreach_approval(
                message_id=rec.draft_id,
                status=rec.status,
                reviewed_by=rec.reviewed_by or "Human Reviewer",
                notes=rec.feedback_or_edits,
            )

        for d in drafts:
            repo.update_outreach_draft_content(d.draft_id, d.subject_line, d.pitch_body)

        return {
            "approval_batch": approval_records,
            "outreach_drafts": drafts,
            "current_step": "human_review_completed",
        }

    # --------------------------------------------------------------------------
    # Node 6b: Outreach Gate & Delivery
    # --------------------------------------------------------------------------
    async def outreach_node(state: CreatorState) -> dict[str, Any]:
        """Enforces human-in-the-loop approval gate and manages safe dispatch."""
        logger.info("[GraphNode: outreach_node] Enforcing approval gates and batch staging...")
        campaign_id = state.get("campaign_id", "default_campaign")
        drafts = state.get("outreach_drafts", [])
        qualified = state.get("qualified_creators", [])

        # Ingest human approval decisions from human_review_node or inputs
        approval_actions = state.get("approval_batch")
        if not approval_actions:
            raw_approvals = state.get("inputs", {}).get("approvals", [])
            if raw_approvals:
                approval_actions = [
                    ApprovalRecord(
                        draft_id=a["draft_id"],
                        creator_id=a.get("creator_id", ""),
                        status=ApprovalStatus(a.get("status", "PENDING")),
                        reviewed_by=a.get("reviewed_by", "Human Reviewer"),
                        feedback_or_edits=a.get("feedback_or_edits"),
                    )
                    for a in raw_approvals
                ]

        delivery_mode = state.get("inputs", {}).get("delivery_mode")
        active_outreach_agent = o_agent
        if outreach_agent is None and delivery_mode:
            active_outreach_agent = ApprovalAndOutreachAgent(
                email_sender=get_sender_for_mode(str(delivery_mode)),
                repository=repo,
            )

        o_out = await active_outreach_agent.run(
            OutreachInput(
                campaign_id=campaign_id,
                drafts=drafts,
                creators=qualified,
                approval_actions=approval_actions,
                test_recipient_email=(state.get("inputs", {}).get("test_recipient_email") or None),
                data_source=state.get("data_source"),
                allow_real_outreach=(state.get("inputs", {}).get("allow_real_outreach") or "no"),
            )
        )
        brand_obj = state.get("brand_brief")
        b_name = brand_obj.brand_name if brand_obj else str(state.get("inputs", {}).get("brand_name", "Demo Brand"))
        fb_mem = get_feedback_memory(repo)
        for item in o_out.batches:
            if item.delivery_status in ("NOT_APPROVED_AT_GATEWAY", "APPROVAL_TIMEOUT"):
                fb_mem.record_gateway_decline_event(
                    brand_name=b_name,
                    draft_id=item.draft_id,
                    creator_id=item.creator_id,
                    status=item.delivery_status,
                    campaign_id=campaign_id,
                )

        return {
            "outreach_batches": [b.model_dump(mode="json") for b in o_out.batches],
            "current_step": "outreach_completed",
        }

    # --------------------------------------------------------------------------
    # Node 7: Finalize & GenUI Contract Assembly
    # --------------------------------------------------------------------------
    async def finalize_node(state: CreatorState) -> dict[str, Any]:
        """Assembles GenUI-compliant result dictionary and rich report corpus."""
        logger.info("[GraphNode: finalize_node] Assembling GenUI campaign report...")
        brief = state["brand_brief"]
        discovered = state.get("discovered_creators", [])
        evaluated = state.get("evaluated_creators", [])
        qualified = state.get("qualified_creators", [])
        review = state.get("enriched_review_creators") or state.get("review_creators", [])
        rejected = state.get("rejected_creators", [])
        drafts = state.get("outreach_drafts", [])
        batches = state.get("outreach_batches", [])
        reports = state.get("content_reports", {})
        run_data_source = state.get("data_source") or (
            discovered[0].data_source if discovered and discovered[0].data_source != "UNSPECIFIED" else "FIXTURE_DATA"
        )
        api_results_count = (
            state["api_results_count"]
            if "api_results_count" in state
            else sum(1 for c in discovered if c.data_source == "LIVE_API")
        )
        fixture_results_count = (
            state["fixture_results_count"]
            if "fixture_results_count" in state
            else sum(1 for c in discovered if c.data_source == "FIXTURE_DATA")
        )
        discovery_error = state.get("discovery_error")
        source_banner = (
            "FIXTURE DEMO - NOT REAL CREATORS"
            if run_data_source == "FIXTURE_DATA"
            else "LIVE YOUTUBE API DISCOVERY"
        )
        delivery_mode_used = str(
            state.get("inputs", {}).get("delivery_mode") or get_config().outreach_email_mode or "mock"
        ).lower()

        # Build lead rows with enriched contacts, data provenance, and LLM provenance
        lead_rows = []
        creators_by_id = {c.id: c for c in qualified}
        for c in qualified:
            metrics = c.metrics
            intel = reports.get(c.id) or c.content_intelligence
            anchor_title = intel.anchor_content.title if (intel and intel.anchor_content) else "N/A"
            eval_src = c.evaluation.reasoning_source if c.evaluation else "HEURISTIC_FALLBACK"
            ci_src = intel.reasoning_source if intel else "HEURISTIC_FALLBACK"
            reasons = [
                r
                for r in (
                    c.evaluation.fallback_reason if c.evaluation else None,
                    intel.fallback_reason if intel else None,
                )
                if r
            ]
            evidence_urls = [
                s.get("url")
                for s in getattr(c, "recent_content_samples", [])
                if isinstance(s, dict) and s.get("url")
            ]
            videos_analysed = (
                metrics.sample_video_count
                if metrics
                else len(getattr(c, "recent_content_samples", []))
            )
            lead_rows.append({
                "creator": c.title,
                "handle": f"@{c.handle}",
                "platform": c.platform.value,
                "followers": f"{c.follower_count:,}" if c.follower_count is not None else "Hidden",
                "views_er": f"{metrics.views_based_er}%" if (metrics and metrics.views_based_er is not None) else "N/A",
                "videos_analysed": videos_analysed,
                "evidence_urls": evidence_urls,
                "email": c.email or "UNAVAILABLE",
                "email_status": c.email_status.value,
                "email_source": c.email_source,
                "manual_contact_options": list(getattr(c, "manual_contact_options", [])),
                "other_links": list(getattr(c, "other_links", [])),
                "promotes_competitors": getattr(intel, "promotes_competitors", "none") if intel else "none",
                "promotion_evidence": getattr(intel, "promotion_evidence", None) if intel else None,
                "anchor_video": anchor_title,
                "url": c.url,
                "data_source": c.data_source if c.data_source != "UNSPECIFIED" else run_data_source,
                "eval_reasoning_source": eval_src,
                "content_reasoning_source": ci_src,
                "fallback_reasons": reasons,
            })

        # Build drafts display
        draft_cards = []
        for d in drafts:
            matching_batch = next((b for b in batches if b.get("draft_id") == d.draft_id), {})
            creator_obj = creators_by_id.get(d.creator_id)
            draft_source = (
                creator_obj.data_source
                if (creator_obj and creator_obj.data_source != "UNSPECIFIED")
                else run_data_source
            )
            creator_evidence = [
                s.get("url")
                for s in (getattr(creator_obj, "recent_content_samples", []) if creator_obj else [])
                if isinstance(s, dict) and s.get("url")
            ]
            if d.referenced_anchor_url and d.referenced_anchor_url not in creator_evidence:
                creator_evidence.insert(0, d.referenced_anchor_url)
            creator_vids_analysed = (
                creator_obj.metrics.sample_video_count
                if (creator_obj and creator_obj.metrics)
                else len(getattr(creator_obj, "recent_content_samples", []) if creator_obj else [])
            )
            draft_cards.append({
                "draft_id": d.draft_id,
                "recipient_name": d.recipient_name,
                "recipient_email": d.recipient_email or "UNAVAILABLE (Manual DM Required)",
                "manual_contact_options": (
                    list(getattr(creator_obj, "manual_contact_options", []))
                    if (creator_obj and not d.recipient_email)
                    else []
                ),
                "other_links": list(getattr(creator_obj, "other_links", [])) if creator_obj else [],
                "subject_line": d.subject_line,
                "personalized_hook": d.personalized_hook,
                "referenced_anchor_title": d.referenced_anchor_title,
                "referenced_anchor_url": d.referenced_anchor_url,
                "videos_analysed": creator_vids_analysed,
                "evidence_urls": creator_evidence,
                "pitch_body": d.pitch_body,
                "call_to_action": d.call_to_action,
                "data_source": draft_source,
                "reasoning_source": d.reasoning_source,
                "fallback_reason": d.fallback_reason,
                "draft_validation_status": getattr(d, "draft_validation_status", "PASSED"),
                "draft_validation_notes": getattr(d, "draft_validation_notes", None),
                "name_source": getattr(d, "name_source", "none"),
                "draft_label": d.draft_label,
                "approval_status": getattr(
                    matching_batch.get("approval_status", "PENDING"),
                    "value",
                    str(matching_batch.get("approval_status", "PENDING")),
                ),
                "delivery_status": matching_batch.get("delivery_status", "PENDING_APPROVAL"),
                "delivery_note": matching_batch.get("delivery_note", "Awaiting human review."),
                "draft_saved": bool(matching_batch.get("draft_saved", False)),
                "gateway_result_excerpt": matching_batch.get("gateway_result_excerpt"),
            })

        # Calculate counts directly from batch records
        approved_count = sum(1 for b in batches if b.get("approval_status") == "APPROVED")
        sent_count = sum(1 for b in batches if b.get("delivery_status") == "SENT")
        test_sent_count = sum(1 for b in batches if b.get("delivery_status") == "TEST_SENT")
        simulated_sent_count = sum(1 for b in batches if b.get("delivery_status") == "SIMULATED_SENT")
        gateway_not_approved_count = sum(
            1
            for b in batches
            if b.get("delivery_status")
            in ("NOT_APPROVED_AT_GATEWAY", "APPROVAL_REJECTED", "APPROVAL_TIMEOUT")
        )
        drafts_saved_in_gmail_count = sum(1 for b in batches if b.get("draft_saved"))
        blocked_fixture_count = sum(
            1 for b in batches if b.get("delivery_status") == "BLOCKED_FIXTURE_DATA"
        )
        blocked_real_send_count = sum(
            1 for b in batches if b.get("delivery_status") == "BLOCKED_REAL_SEND_NOT_ENABLED"
        )
        blocked_unauth_count = sum(
            1 for b in batches if b.get("delivery_status") == "BLOCKED_UNAUTHORIZED"
        )
        unapproved_sent_count = sum(
            1
            for b in batches
            if b.get("delivery_status") in ("SENT", "SIMULATED_SENT", "TEST_SENT")
            and b.get("approval_status") != "APPROVED"
        )
        failed_count = sum(
            1 for b in batches
            if b.get("delivery_status") not in (
                None,
                "SENT",
                "TEST_SENT",
                "SIMULATED_SENT",
                "PENDING_APPROVAL",
                "MANUAL_DM_REQUIRED",
                "REJECTED",
                "SKIPPED_DUPLICATE",
                "NOT_APPROVED_AT_GATEWAY",
                "APPROVAL_REJECTED",
                "APPROVAL_TIMEOUT",
                "BLOCKED_UNAUTHORIZED",
                "BLOCKED_FIXTURE_DATA",
                "BLOCKED_REAL_SEND_NOT_ENABLED",
            )
        )
        pending_count = sum(1 for b in batches if b.get("delivery_status") == "PENDING_APPROVAL")
        manual_dm_count = sum(1 for b in batches if b.get("delivery_status") == "MANUAL_DM_REQUIRED")
        with_email_qualified_count = sum(
            1 for c in qualified if c.email_status == EmailStatus.FOUND_PUBLIC
        )
        all_candidates_seen: dict[str, Any] = {}
        for c in (list(qualified) + list(review)):
            all_candidates_seen[c.id] = c
        with_email_count = sum(
            1 for c in all_candidates_seen.values() if c.email_status == EmailStatus.FOUND_PUBLIC
        )

        # Provenance totals across Query Expansion/Replan, Evaluation, Content Intelligence, and Personalization
        provenance_sources: list[str] = []
        fallback_reason_notes: list[str] = []
        compact_provenance: list[dict[str, Any]] = []
        prov_hist = list(state.get("query_provenance_history") or [])
        if prov_hist:
            for qp in prov_hist:
                q_src = qp.get("source")
                q_fallback = qp.get("reason")
                if q_src in ("LLM", "HEURISTIC_FALLBACK"):
                    provenance_sources.append(q_src)
                    if q_fallback:
                        fallback_reason_notes.append(q_fallback)
                    compact_provenance.append(qp)
        else:
            q_src = state.get("query_reasoning_source")
            q_fallback = state.get("query_fallback_reason")
            if q_src in ("LLM", "HEURISTIC_FALLBACK"):
                provenance_sources.append(q_src)
                if q_fallback:
                    fallback_reason_notes.append(q_fallback)
                compact_provenance.append({
                    "stage": "query_expansion",
                    "creator": brief.target_niche,
                    "source": q_src,
                    "reason": q_fallback,
                })
        for c in evaluated:
            if c.evaluation:
                provenance_sources.append(c.evaluation.reasoning_source)
                if c.evaluation.fallback_reason:
                    fallback_reason_notes.append(c.evaluation.fallback_reason)
                compact_provenance.append({
                    "stage": "eval",
                    "creator": c.handle,
                    "source": c.evaluation.reasoning_source,
                    "reason": c.evaluation.fallback_reason,
                })
        for rep in reports.values():
            provenance_sources.append(rep.reasoning_source)
            if rep.fallback_reason:
                fallback_reason_notes.append(rep.fallback_reason)
            compact_provenance.append({
                "stage": "content",
                "creator": rep.creator_id,
                "source": rep.reasoning_source,
                "reason": rep.fallback_reason,
            })
        for d in drafts:
            provenance_sources.append(d.reasoning_source)
            if d.fallback_reason:
                fallback_reason_notes.append(d.fallback_reason)
            compact_provenance.append({
                "stage": "pitch",
                "creator": d.recipient_name,
                "source": d.reasoning_source,
                "reason": d.fallback_reason,
            })

        deterministic_decisions_count = sum(1 for s in provenance_sources if s == "DETERMINISTIC_RULE")
        llm_decisions_count = sum(1 for s in provenance_sources if s == "LLM")
        heuristic_decisions_count = sum(1 for s in provenance_sources if s == "HEURISTIC_FALLBACK")
        distinct_fallback_reasons = list(dict.fromkeys(fallback_reason_notes))

        shortfall_explanation = build_shortfall_explanation(
            evaluated_creators=evaluated,
            qualified_count=len(qualified),
            target_creator_count=brief.target_creator_count,
            prefilter_counts=state.get("prefilter_counts"),
            min_engagement_rate=brief.min_engagement_rate,
        )

        rejection_rows = []
        for c in rejected:
            rejection_rows.append({
                "creator": c.title,
                "handle": f"@{c.handle}",
                "reasons": "; ".join(c.evaluation.rejection_reasons if c.evaluation else []),
            })

        review_rows = []
        for c in review:
            rep = reports.get(c.id) or c.content_intelligence
            review_rows.append({
                "creator": c.title,
                "handle": f"@{c.handle}",
                "followers": f"{c.follower_count:,}" if c.follower_count is not None else "Hidden",
                "email": c.email or "UNAVAILABLE",
                "email_status": c.email_status.value,
                "own_brand_signal": rep.own_brand_signal if rep else "none",
                "own_brand_evidence": rep.own_brand_evidence if rep else None,
                "promotes_competitors": getattr(rep, "promotes_competitors", "none") if rep else "none",
                "promotion_evidence": getattr(rep, "promotion_evidence", None) if rep else None,
                "manual_contact_options": list(getattr(c, "manual_contact_options", [])),
                "other_links": list(getattr(c, "other_links", [])),
                "social_links": c.social_links,
                "notes": (
                    "; ".join(c.evaluation.rejection_reasons)
                    if (c.evaluation and c.evaluation.rejection_reasons)
                    else (c.evaluation.evidence_summary if c.evaluation else "Needs human check.")
                ),
            })

        headline = (
            f"Campaign '{brief.brand_name}': Discovered {len(discovered)}, "
            f"Qualified {len(qualified)}, {len(drafts)} Outreach Drafts Staged"
        )
        sim_notice = (
            " Delivery mode is mock: SIMULATED, no email left this machine."
            if delivery_mode_used == "mock"
            else ""
        )
        err_notice = f" Discovery error: {mask_secrets(discovery_error)}." if discovery_error else ""
        fallback_notice = ""
        if heuristic_decisions_count > 0:
            reasons_txt = "; ".join(distinct_fallback_reasons[:3]) if distinct_fallback_reasons else "LLM unavailable"
            fallback_notice = (
                f" Heuristic/template fallback was used for {heuristic_decisions_count} of "
                f"{llm_decisions_count + heuristic_decisions_count} reasoning step(s) ({reasons_txt})."
            )

        summary = (
            f"[{source_banner}] Completed multi-agent analysis for '{brief.brand_name}' in target niche '{brief.target_niche}'. "
            f"Discovered {len(discovered)} creators (api={api_results_count}, fixture={fixture_results_count}), "
            f"qualified {len(qualified)}, held {len(review)} for manual review, "
            f"and rejected {len(rejected)}. {with_email_count} public email(s) found across all candidates, "
            f"{with_email_qualified_count} for qualified creators (unverified). "
            f"Prepared {len(drafts)} personalized pitches ({sent_count} sent, {test_sent_count} test_sent, {simulated_sent_count} simulated_sent, "
            f"{gateway_not_approved_count} not approved at gateway ({drafts_saved_in_gmail_count} saved as Gmail draft), "
            f"{pending_count} pending approval, {failed_count} failed, {manual_dm_count} manual DM required, "
            f"{blocked_fixture_count} fixture blocked, {blocked_unauth_count} unauthorized blocked, "
            f"{unapproved_sent_count} unapproved sent)."
            f"{sim_notice}{fallback_notice}{err_notice}"
        )

        result = {
            "headline": headline,
            "summary": summary,
            "source_banner": source_banner,
            "data_source": run_data_source,
            "delivery_mode": delivery_mode_used,
            "brand": brief.brand_name,
            "niche": brief.target_niche,
            "stats": {
                "api_results_count": api_results_count,
                "fixture_results_count": fixture_results_count,
                "candidates_found": state.get("candidates_found", len(discovered)),
                "in_follower_range": state.get("in_follower_range", len(discovered)),
                "examined_for_content": state.get("examined_for_content", len(discovered)),
                "rounds_used": state.get("rounds_used", len(state.get("search_rounds") or []) or 1),
                "stop_reason": state.get("stop_reason") or ("fixture_source" if run_data_source == "FIXTURE_DATA" else "target_met"),
                "total_quota_units_used": state.get("total_quota_units_used", 0),
                "discovered": len(discovered),
                "candidates_examined": len(evaluated),
                "evaluated": len(evaluated),
                "qualified": len(qualified),
                "review": len(review),
                "rejected": len(rejected),
                "emails_found": with_email_count,
                "emails_found_qualified": with_email_qualified_count,
                "content_profiles": len(reports),
                "drafts": len(drafts),
                # Aliases preserved for existing tests:
                # drafts_generated -> tests/test_milestone3.py:600
                # pending_approval -> tests/test_phase2_fixes.py:532, test_phase4_5_llm_and_safety.py:427, test_phase4_manifest_runtime.py:122
                # manual_dm_required -> tests/test_phase2_fixes.py:533
                "drafts_generated": len(drafts),
                "approved": approved_count,
                "simulated_sent": simulated_sent_count,
                "test_sent": test_sent_count,
                "sent": sent_count,
                "gateway_not_approved": gateway_not_approved_count,
                "drafts_saved_in_gmail": drafts_saved_in_gmail_count,
                "failed": failed_count,
                "pending": pending_count,
                "pending_approval": pending_count,
                "manual_dm": manual_dm_count,
                "manual_dm_required": manual_dm_count,
                "blocked_fixture_data": blocked_fixture_count,
                "blocked_real_send_not_enabled": blocked_real_send_count,
                "blocked_unauthorized": blocked_unauth_count,
                "deterministic_decisions_count": deterministic_decisions_count,
                "llm_decisions_count": llm_decisions_count,
                "heuristic_decisions_count": heuristic_decisions_count,
            },
            "queries_used": state.get("queries_used", []),
            "query_details": state.get("query_details", []),
            "query_reasoning_source": state.get("query_reasoning_source", "DIRECT"),
            "rounds": state.get("search_rounds", []),
            "rounds_used": state.get("rounds_used", len(state.get("search_rounds") or []) or 1),
            "total_quota_units_used": state.get("total_quota_units_used", 0),
            "stop_reason": state.get("stop_reason") or ("fixture_source" if run_data_source == "FIXTURE_DATA" else "target_met"),
            "discovery_strategy": state.get("discovery_strategy", ""),
            "shortfall_explanation": shortfall_explanation,
            "llm_provenance": compact_provenance,
            "reviewer_guidance_applied": state.get("reviewer_guidance_applied", []),
            "qualified_leads": lead_rows,
            "outreach_drafts": draft_cards,
            "review_candidates": review_rows,
            "rejected_candidates": rejection_rows,
        }

        corpus = {
            "title": f"Creator Intelligence & Outreach Report: {brief.brand_name}",
            "subtitle": f"[{source_banner}] Target: {brief.target_niche} ({brief.target_country})",
            "summary": summary,
            "source": "stub" if run_data_source == "FIXTURE_DATA" else "live",
            "sections": [
                {
                    "heading": "1. Qualified Creators & Content Anchors",
                    "body": "Creators meeting follower, engagement, and semantic criteria with public contact channels (unverified).",
                    "table": {
                        "columns": ["Creator", "Handle", "Followers", "Views ER", "Email", "Anchor Video"],
                        "rows": [
                            [r["creator"], r["handle"], r["followers"], r["views_er"], r["email"], r["anchor_video"]]
                            for r in lead_rows
                        ],
                    },
                },
                {
                    "heading": "2. Personalized Collaboration Pitches",
                    "body": "Pitches crafted using retrieved video anchors. Staged in database awaiting explicit human approval.",
                    "cards": [
                        {
                            "title": f"{d['recipient_name']} — {d['subject_line']} [{d['draft_label']}]",
                            "status": d["delivery_status"],
                            "hook": d["personalized_hook"],
                            "anchor": d["referenced_anchor_title"],
                        }
                        for d in draft_cards
                    ],
                },
                {
                    "heading": "3. Human Review & Disqualified Candidates",
                    "body": "Candidates outside target bounds or requiring manual intervention.",
                    "table": {
                        "columns": ["Disqualified Creator", "Reasons"],
                        "rows": [[r["creator"], r["reasons"]] for r in rejection_rows],
                    },
                },
            ],
            "sources": [
                {"id": "s1", "title": "YouTube Data API v3", "url": "https://developers.google.com/youtube/v3"},
                {"id": "s2", "title": "Brand Brief Ingestion", "url": "local://brand_brief"},
            ],
        }

        effective_out_dir = report_out_dir or state.get("inputs", {}).get("_report_out_dir")
        if effective_out_dir:
            report_state = {**state, "result": result, "corpus": corpus}
            try:
                json_p, md_p = write_run_reports(report_state, repo=repo, out_dir=effective_out_dir)
                logger.info(f"[finalize_node] Saved run reports: {json_p} and {md_p}")
            except Exception as exc:
                logger.info(f"[finalize_node] Skipped writing run reports to {effective_out_dir}: {exc}")

        if state.get("inputs", {}).get("save_snapshot"):
            try:
                from evals.snapshot_utils import save_eval_snapshot

                snap_p = save_eval_snapshot({**state, "result": result})
                logger.info(f"[finalize_node] Saved eval snapshot: {snap_p}")
            except Exception as snap_exc:
                logger.info(f"[finalize_node] Skipped saving eval snapshot: {snap_exc}")

        return {
            "result": result,
            "corpus": corpus,
            "current_step": "completed",
        }

    # --------------------------------------------------------------------------
    # Wire LangGraph StateGraph
    # --------------------------------------------------------------------------
    workflow = StateGraph(CreatorState)

    workflow.add_node("research", research_node)
    workflow.add_node("evaluation", evaluation_node)
    workflow.add_node("replan", replan_node)
    workflow.add_node("enrichment", enrichment_node)
    workflow.add_node("content_intel", content_intel_node)
    workflow.add_node("personalization", personalization_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("outreach", outreach_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("research")
    workflow.add_edge("research", "evaluation")
    workflow.add_edge("replan", "research")
    workflow.add_conditional_edges(
        "evaluation",
        route_after_evaluation,
        {
            "replan": "replan",
            "enrichment": "enrichment",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("enrichment", "content_intel")
    workflow.add_conditional_edges(
        "content_intel",
        route_after_content_intel,
        {
            "personalization": "personalization",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("personalization", "human_review")
    workflow.add_edge("human_review", "outreach")
    workflow.add_edge("outreach", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


# Aliases for backwards compatibility with earlier milestones
create_initial_workflow = create_multiagent_workflow
create_full_workflow = create_multiagent_workflow
