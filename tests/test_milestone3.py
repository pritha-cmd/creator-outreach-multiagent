"""Milestone 3 comprehensive test suite.

Tests all four new agents, edge cases, error handling, human-in-the-loop gates,
and complete 7-agent LangGraph workflow execution.
"""

import os
import tempfile
import pytest
from unittest.mock import AsyncMock, MagicMock

from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    ContentAnchor,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput
from agents.personalization_agent import PersonalizationAgent, PersonalizationInput
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from tools.email_sender import EmailSender, UnauthorizedOutreachError
from orchestrator.graph import create_multiagent_workflow
from orchestrator.state import CreatorState
from services.llm_service import LLMService


@pytest.fixture
def temp_repo():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    db_conn = DatabaseConnection(db_path=db_path)
    init_database(db_conn)
    repo = CreatorRepository(db_conn=db_conn)
    yield repo
    if os.path.exists(db_path):
        os.remove(db_path)


@pytest.fixture
def sample_brief():
    return BrandBrief(
        brand_name="Aura Botanica",
        brand_description="Clean ayurvedic skincare and hair care made with active botanicals",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
        target_creator_count=5,
    )


@pytest.fixture
def sample_qualified_creators():
    """Returns two sample qualified creators: one with email, one without."""
    c1 = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_sample_with_email",
        handle="priyaskincare",
        title="Priya's Clean Beauty",
        url="https://youtube.com/@priyaskincare",
        follower_count=45000,
        description="Dermat-approved routines. Inquiries: partnerships@priyaskincare.in. Instagram: https://instagram.com/priyaskincare",
        recent_content_samples=[
            {
                "video_id": "vid_101",
                "title": "Top 5 Clean Sunscreens for Indian Summers",
                "url": "https://www.youtube.com/watch?v=vid_101",
                "view_count": 85000,
                "like_count": 4200,
                "comment_count": 310,
                "description": "My honest review of clean sunscreens. Collabs: partnerships@priyaskincare.in",
            }
        ],
        outreach_status=OutreachStatus.QUALIFIED,
        metrics=EngagementMetrics(
            views_based_er=5.3,
            subscriber_based_er=10.0,
            avg_views=85000,
            avg_likes=4200,
            avg_comments=310,
        ),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=9.2,
            follower_count_fit=True,
            engagement_fit=True,
            evidence_summary="Strong match for clean skincare",
        ),
    )

    c2 = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_sample_no_email",
        handle="ananyaroutines",
        title="Ananya Glow",
        url="https://youtube.com/@ananyaroutines",
        follower_count=28000,
        description="Just sharing my personal skin journey! No brand emails here, DM me on https://instagram.com/ananyaglow",
        recent_content_samples=[
            {
                "video_id": "vid_202",
                "title": "Evening Glass Skin Routine with Botanicals",
                "url": "https://www.youtube.com/watch?v=vid_202",
                "view_count": 35000,
                "like_count": 1800,
                "comment_count": 95,
                "description": "Products used listed in comments! Follow on insta.",
            }
        ],
        outreach_status=OutreachStatus.QUALIFIED,
        metrics=EngagementMetrics(
            views_based_er=5.4,
            subscriber_based_er=6.8,
            avg_views=35000,
            avg_likes=1800,
            avg_comments=95,
        ),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=8.5,
            follower_count_fit=True,
            engagement_fit=True,
            evidence_summary="Great botanical routine alignment",
        ),
    )
    return [c1, c2]


# ==============================================================================
# 1. Creator Enrichment Agent Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_enrichment_extracts_email_and_socials(temp_repo, sample_qualified_creators):
    """Verifies that enrichment discovers public business emails and instagram handles."""
    agent = CreatorEnrichmentAgent(repository=temp_repo)
    c1, c2 = sample_qualified_creators

    out = await agent.run(EnrichmentInput(creators=[c1, c2]))

    assert out.error is None
    assert out.with_email_count == 1
    assert out.missing_email_count == 1

    # First creator: Email discovered and verified
    enriched_c1 = next(c for c in out.enriched_creators if c.handle == "priyaskincare")
    assert enriched_c1.email == "partnerships@priyaskincare.in"
    assert enriched_c1.email_status == EmailStatus.FOUND_PUBLIC
    assert any("instagram.com/priyaskincare" in s for s in enriched_c1.social_links)

    # Second creator: No email in bio, explicitly marked UNAVAILABLE
    enriched_c2 = next(c for c in out.enriched_creators if c.handle == "ananyaroutines")
    assert enriched_c2.email is None
    assert enriched_c2.email_status == EmailStatus.UNAVAILABLE
    assert any("instagram.com/ananyaglow" in s for s in enriched_c2.social_links)

    # Verify persistence in SQLite
    db_c1 = temp_repo.get_creator_by_id(enriched_c1.id)
    assert db_c1 is not None
    assert db_c1.email == "partnerships@priyaskincare.in"


@pytest.mark.asyncio
async def test_enrichment_never_invents_email(temp_repo):
    """Ensures anti-hallucination: empty or contact-free bios never produce fabricated emails."""
    agent = CreatorEnrichmentAgent(repository=temp_repo)
    c = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_no_info",
        handle="secretcreator",
        title="Secret Creator",
        url="https://youtube.com/@secretcreator",
        description="Just videos.",
    )
    out = await agent.run(EnrichmentInput(creators=[c]))
    res = out.enriched_creators[0]
    assert res.email is None
    assert res.email_status == EmailStatus.UNAVAILABLE


# ==============================================================================
# 2. Content Intelligence Agent Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_content_intelligence_with_samples(temp_repo, sample_brief, sample_qualified_creators):
    """Verifies anchor selection and theme extraction from video samples."""
    agent = ContentIntelligenceAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]

    out = await agent.run(ContentIntelligenceInput(creators=[c1], brand_brief=sample_brief))

    assert out.error is None
    assert c1.id in out.reports
    report = out.reports[c1.id]

    assert report.anchor_content is not None
    assert report.anchor_content.title == "Top 5 Clean Sunscreens for Indian Summers"
    assert report.anchor_content.url == "https://www.youtube.com/watch?v=vid_101"
    assert len(report.dominant_themes) > 0
    assert report.brand_alignment_score > 0.0


@pytest.mark.asyncio
async def test_content_intelligence_missing_content(temp_repo, sample_brief):
    """Verifies graceful fallback when creator has no video samples."""
    agent = ContentIntelligenceAgent(repository=temp_repo)
    c = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_empty_content",
        handle="nocontent",
        title="No Content Creator",
        url="https://youtube.com/@nocontent",
        description="Channel with zero public videos.",
        recent_content_samples=[],
    )

    out = await agent.run(ContentIntelligenceInput(creators=[c], brand_brief=sample_brief))

    assert out.error is None
    report = out.reports[c.id]
    assert report.anchor_content is not None
    assert "No Content Creator" in report.anchor_content.title
    assert report.anchor_content.url == c.url


@pytest.mark.asyncio
async def test_content_intelligence_llm_failure_fallback(temp_repo, sample_brief, sample_qualified_creators):
    """Verifies that LLM failures engage deterministic heuristic analysis safely."""
    failing_llm = MagicMock(spec=LLMService)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("LLM API unavailable 503"))

    agent = ContentIntelligenceAgent(llm_service=failing_llm, repository=temp_repo)
    c1 = sample_qualified_creators[0]

    out = await agent.run(ContentIntelligenceInput(creators=[c1], brand_brief=sample_brief))

    assert out.error is None
    report = out.reports[c1.id]
    assert report.anchor_content.title == "Top 5 Clean Sunscreens for Indian Summers"
    assert "Reviews" in report.dominant_themes[0]
    assert report.brand_alignment_score == 8.0


# ==============================================================================
# 3. Personalization Agent Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_personalization_grounds_pitch_in_actual_video(temp_repo, sample_brief, sample_qualified_creators):
    """Verifies pitch generation references the actual anchor video and creates a valid draft."""
    c_agent = ContentIntelligenceAgent(repository=temp_repo)
    p_agent = PersonalizationAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]

    # Generate content intelligence report
    ci_out = await c_agent.run(ContentIntelligenceInput(creators=[c1], brand_brief=sample_brief))
    reports = ci_out.reports

    # Generate pitch
    p_out = await p_agent.run(
        PersonalizationInput(
            brand_brief=sample_brief,
            creators=[c1],
            content_reports=reports,
            campaign_id="test_camp_1",
        )
    )

    assert p_out.error is None
    assert p_out.total_drafted == 1
    draft = p_out.drafts[0]

    assert draft.referenced_anchor_title == "Top 5 Clean Sunscreens for Indian Summers"
    assert draft.referenced_anchor_url == "https://www.youtube.com/watch?v=vid_101"
    assert sample_brief.brand_name in draft.subject_line
    assert len(draft.pitch_body) > 50
    assert len(draft.call_to_action) > 10


@pytest.mark.asyncio
async def test_personalization_llm_failure_engages_deterministic_template(
    temp_repo, sample_brief, sample_qualified_creators
):
    """Verifies that LLM failure engages high-quality deterministic pitch template."""
    failing_llm = MagicMock(spec=LLMService)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("LLM rate limited 429"))

    p_agent = PersonalizationAgent(llm_service=failing_llm, repository=temp_repo)
    c1 = sample_qualified_creators[0]

    p_out = await p_agent.run(
        PersonalizationInput(
            brand_brief=sample_brief,
            creators=[c1],
            content_reports={},
            campaign_id="test_camp_fallback",
        )
    )

    assert p_out.error is None
    draft = p_out.drafts[0]
    assert "Collaboration idea: Aura Botanica x your" in draft.subject_line
    assert draft.pitch_body.startswith("Hi there,")
    assert sample_brief.brand_name in draft.pitch_body
    assert "Would you be open to a quick reply or a short intro call" in draft.call_to_action


# ==============================================================================
# 4. Approval and Outreach Agent Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_outreach_staging_leaves_unapproved_drafts_pending(temp_repo, sample_qualified_creators):
    """Drafts without explicit human approval remain PENDING_APPROVAL with zero emails sent."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]
    draft = PersonalizedOutreachDraft(
        draft_id="draft_pending_1",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email="partnerships@priyaskincare.in",
        subject_line="Aura Botanica x Priya",
        pitch_body="We would love to collaborate with you on our clean skincare line.",
        personalized_hook="Loved your video on clean sunscreens!",
        referenced_anchor_title="Top 5 Clean Sunscreens",
        referenced_anchor_url="https://youtube.com/watch?v=1",
        call_to_action="Can we send a sample?",
    )

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_staging_test",
            drafts=[draft],
            creators=[c1],
            approval_actions=None,  # No human approvals provided
        )
    )

    assert out.sent_count == 0
    assert out.pending_count == 1
    assert out.batches[0].delivery_status == "PENDING_APPROVAL"


def test_unauthorized_email_attempt_raises_error(temp_repo):
    """Explicitly verifies security gate: attempting unapproved send raises UnauthorizedOutreachError."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    draft = PersonalizedOutreachDraft(
        draft_id="draft_unauth_1",
        creator_id="c_unauth",
        recipient_name="Creator",
        recipient_email="creator@test.com",
        subject_line="Unapproved pitch",
        pitch_body="This pitch was not approved.",
        personalized_hook="Hook",
        referenced_anchor_title="Video",
        referenced_anchor_url="https://youtube.com",
        call_to_action="CTA",
    )

    with pytest.raises(UnauthorizedOutreachError):
        agent.attempt_unauthorized_send(draft)


@pytest.mark.asyncio
async def test_outreach_rejected_approval(temp_repo, sample_qualified_creators):
    """Draft with ApprovalStatus.REJECTED is recorded as REJECTED and not dispatched."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]
    draft = PersonalizedOutreachDraft(
        draft_id="draft_rejected_1",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email="partnerships@priyaskincare.in",
        subject_line="Pitch for Aura Botanica",
        pitch_body="Pitch body text here with sufficient length to pass Pydantic validation.",
        personalized_hook="Personalized hook here",
        referenced_anchor_title="Video Anchor Title",
        referenced_anchor_url="https://youtube.com/watch?v=1",
        call_to_action="Would you like a sample package?",
    )

    rejection = ApprovalRecord(
        draft_id=draft.draft_id,
        creator_id=c1.id,
        status=ApprovalStatus.REJECTED,
        reviewed_by="Lead Marketing Manager",
        feedback_or_edits="Budget exceeded for micro-tier.",
    )

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_reject_test",
            drafts=[draft],
            creators=[c1],
            approval_actions=[rejection],
        )
    )

    assert out.sent_count == 0
    assert out.rejected_count == 1
    assert out.batches[0].delivery_status == "REJECTED"


@pytest.mark.asyncio
async def test_outreach_approved_mock_delivery(temp_repo, sample_qualified_creators):
    """Draft with ApprovalStatus.APPROVED and valid email is dispatched in mock mode."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]
    draft = PersonalizedOutreachDraft(
        draft_id="draft_approved_1",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email="partnerships@priyaskincare.in",
        subject_line="Collaboration with Aura Botanica",
        pitch_body="Pitch body text here with sufficient length.",
        personalized_hook="Hook",
        referenced_anchor_title="Video",
        referenced_anchor_url="https://youtube.com",
        call_to_action="CTA",
    )

    approval = ApprovalRecord(
        draft_id=draft.draft_id,
        creator_id=c1.id,
        status=ApprovalStatus.APPROVED,
        reviewed_by="Human Reviewer",
    )

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_approved_test",
            drafts=[draft],
            creators=[c1],
            approval_actions=[approval],
            force_mock=True,
        )
    )

    assert out.sent_count == 0
    assert out.simulated_sent_count == 1
    assert out.pending_count == 0
    assert out.batches[0].delivery_status == "SIMULATED_SENT"
    assert "SIMULATED" in out.batches[0].delivery_note


@pytest.mark.asyncio
async def test_outreach_approved_missing_email_flags_manual_dm(temp_repo, sample_qualified_creators):
    """Approved draft for creator without email is flagged as MANUAL_DM_REQUIRED with zero emails sent."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    c2 = sample_qualified_creators[1]  # No email
    draft = PersonalizedOutreachDraft(
        draft_id="draft_no_email_1",
        creator_id=c2.id,
        recipient_name=c2.title,
        recipient_email=None,
        subject_line="Pitch for Aura Botanica",
        pitch_body="Pitch body text here with sufficient length to pass Pydantic validation.",
        personalized_hook="Personalized hook here",
        referenced_anchor_title="Video Anchor Title",
        referenced_anchor_url="https://youtube.com/watch?v=1",
        call_to_action="Would you like a sample package?",
    )

    approval = ApprovalRecord(
        draft_id=draft.draft_id,
        creator_id=c2.id,
        status=ApprovalStatus.APPROVED,
        reviewed_by="Human Reviewer",
    )

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_dm_test",
            drafts=[draft],
            creators=[c2],
            approval_actions=[approval],
        )
    )

    assert out.sent_count == 0
    assert out.manual_dm_count == 1
    assert out.batches[0].delivery_status == "MANUAL_DM_REQUIRED"


@pytest.mark.asyncio
async def test_outreach_duplicate_prevention(temp_repo, sample_qualified_creators):
    """Prevents duplicate email delivery if creator was already contacted in previous campaign."""
    agent = ApprovalAndOutreachAgent(repository=temp_repo)
    c1 = sample_qualified_creators[0]
    temp_repo.upsert_creator(c1)

    # Mark creator as already contacted in SQLite
    temp_repo.save_outreach_draft(
        "old_campaign",
        PersonalizedOutreachDraft(
            draft_id="old_draft_1",
            creator_id=c1.id,
            recipient_name=c1.title,
            recipient_email="partnerships@priyaskincare.in",
            subject_line="Old subject line for Aura",
            pitch_body="Old body text here with sufficient length to pass Pydantic validation.",
            personalized_hook="Old hook here for creator",
            referenced_anchor_title="Old title",
            referenced_anchor_url="https://youtube.com/watch?v=old",
            call_to_action="Would you like to try our products?",
        ),
    )
    temp_repo.record_email_sent("old_draft_1", delivery_status="SENT")

    # Now attempt to send a new draft to the same creator
    new_draft = PersonalizedOutreachDraft(
        draft_id="new_draft_2",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email="partnerships@priyaskincare.in",
        subject_line="New subject line for Aura",
        pitch_body="New body text here with sufficient length to pass Pydantic validation.",
        personalized_hook="New hook here for creator",
        referenced_anchor_title="New title",
        referenced_anchor_url="https://youtube.com/watch?v=new",
        call_to_action="Would you like to try our products?",
    )
    approval = ApprovalRecord(
        draft_id=new_draft.draft_id,
        creator_id=c1.id,
        status=ApprovalStatus.APPROVED,
    )

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_dup_test",
            drafts=[new_draft],
            creators=[c1],
            approval_actions=[approval],
        )
    )

    assert out.sent_count == 0
    assert out.batches[0].delivery_status == "SKIPPED_DUPLICATE"


# ==============================================================================
# 5. Complete 7-Agent Orchestration Flow Test
# ==============================================================================

@pytest.mark.asyncio
async def test_full_7agent_orchestration_flow(temp_repo):
    """End-to-end test of the complete multi-agent ecosystem through all 7 nodes."""
    workflow = create_multiagent_workflow(repository=temp_repo)

    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "Aura Botanica",
            "brand_description": "Clean ayurvedic skincare and hair care made with active botanicals",
            "product_category": "Skincare",
            "target_niche": "Indian skincare & clean beauty",
            "target_country": "India",
            "min_followers": 10000,
            "max_followers": 100000,
            "min_engagement_rate": 2.0,
            "target_creator_count": 5,
        }
    }

    final_state = await workflow.ainvoke(initial_state)

    # 1. Pipeline execution status
    assert final_state.get("current_step") == "completed"

    # 2. State verification across all 7 stages
    assert "brand_brief" in final_state
    assert len(final_state.get("discovered_creators", [])) == 5
    assert len(final_state.get("evaluated_creators", [])) == 5
    assert len(final_state.get("qualified_creators", [])) > 0
    assert len(final_state.get("enriched_creators", [])) > 0
    assert len(final_state.get("content_reports", {})) > 0
    assert len(final_state.get("outreach_drafts", [])) > 0
    assert len(final_state.get("outreach_batches", [])) > 0

    # 3. GenUI result structure contract
    result = final_state.get("result", {})
    assert "headline" in result
    assert "summary" in result
    assert "stats" in result
    assert result["stats"]["discovered"] == 5
    assert result["stats"]["drafts_generated"] > 0
    assert len(result["qualified_leads"]) > 0
    assert len(result["outreach_drafts"]) > 0

    # 4. Corpus structure contract
    corpus = final_state.get("corpus", {})
    assert "title" in corpus
    assert len(corpus.get("sections", [])) >= 3

    # 5. Database persistence verification
    stored_creators = temp_repo.list_creators()
    assert len(stored_creators) == 5

    stored_messages = temp_repo.list_outreach_messages()
    assert len(stored_messages) > 0

    logs = temp_repo.get_execution_logs()
    action_names = {log["action"] for log in logs}
    assert "search_creators" in action_names
    assert "evaluate_candidates" in action_names
    assert "enrich_creators" in action_names
    assert "analyze_content" in action_names
    assert "generate_pitches" in action_names
    assert "process_outreach_batch" in action_names


@pytest.mark.asyncio
async def test_conditional_routing_zero_qualified(temp_repo):
    """Verifies that if zero creators qualify, workflow routes safely to finalize without crashing."""
    workflow = create_multiagent_workflow(repository=temp_repo)

    # Impossible follower range so zero candidates qualify
    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "Niche Test Brand",
            "brand_description": "Testing zero match routing",
            "product_category": "Tech",
            "target_niche": "Indian skincare",
            "min_followers": 9000000,  # 9M min followers
            "max_followers": 10000000,
        }
    }

    final_state = await workflow.ainvoke(initial_state)

    assert final_state.get("current_step") == "completed"
    assert len(final_state.get("qualified_creators", [])) == 0
    assert len(final_state.get("outreach_drafts", [])) == 0
    assert final_state["result"]["stats"]["qualified"] == 0
