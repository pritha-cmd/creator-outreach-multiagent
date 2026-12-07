"""TDD tests for Phase 4.5: real LLM path, provenance, draft guardrails, fixture safety, and runner approvals."""

import json
import sqlite3
from difflib import SequenceMatcher
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput, ContentSemanticAnalysis
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import LLMPitchDraft, PersonalizationAgent, PersonalizationInput
from agents.research_agent import ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    EmailStatus,
    EngagementMetrics,
    PersonalizedOutreachDraft,
    Platform,
)
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import GravityGmailSender
from services.llm_service import LLMService
from tools.contact_extractor import extract_contact_info
from tools.youtube_search import FIXTURE_YOUTUBE_CREATORS
from utils.config import reload_config


@pytest.fixture
def p45_repo(tmp_path):
    db_path = str(tmp_path / "phase45_test.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    return CreatorRepository(db_conn=conn)


def _brief() -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
        target_creator_count=5,
    )


# ------------------------------------------------------------------------------
# 1. Signature bug caught by create_autospec(LLMService)
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_autospec_llm_service_works_across_all_three_llm_agents(p45_repo):
    async def fake_generate_structured(prompt: str, schema, system_prompt: str | None = None):
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.5, reasoning="Strong skincare match", is_safe_for_brand=True)
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                dominant_themes=["Sunscreen Formulation", "Barrier Care"],
                recurring_subjects=["Ceramides", "SPF"],
                communication_style="Educational and evidence-led",
                brand_alignment_score=8.8,
                brand_safety_flag=False,
                anchor_reasoning="Directly covers sunscreens",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your Indian skincare content",
                personalized_hook='Your video "Top 5 Non-Greasy Sunscreens for Indian Summers (No White Cast)" with 52,000 views covered white cast tests clearly.',
                pitch_body=(
                    "Hi there,\n\n"
                    "We are reaching out from DermaGlow Botanics, formulating clean ayurvedic skincare.\n\n"
                    'Your video "Top 5 Non-Greasy Sunscreens for Indian Summers (No White Cast)" with 52,000 views stood out to our formulation team.\n\n'
                    "Would you be open to a quick reply or a short call?\n\n"
                    "Best regards,\nPartnerships Team at DermaGlow Botanics"
                ),
                call_to_action="Would you be open to a quick reply or a short call?",
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    async def checked_generate_structured(prompt: str, schema, system_prompt: str | None = None):
        return await fake_generate_structured(prompt, schema, system_prompt)

    autospec_llm = create_autospec(LLMService, instance=True)
    autospec_llm.generate_structured.side_effect = checked_generate_structured

    # Verify create_autospec enforces the real signature and rejects legacy wrong kwargs
    with pytest.raises(TypeError):
        await autospec_llm.generate_structured(
            prompt="test",
            response_model=ContentSemanticAnalysis,
            system_instruction="sys",
            temperature=0.2,
        )

    brief = _brief()
    r_out = await ResearchAgent(repository=p45_repo).run(ResearchInput(query=brief.target_niche, target_count=1, force_fixture=True))
    e_out = await EvaluationAgent(llm_service=autospec_llm, repository=p45_repo).run(
        EvaluationInput(brand_brief=brief, candidates=r_out.creators)
    )
    qualified = e_out.passed
    assert len(qualified) == 1
    assert qualified[0].evaluation.reasoning_source == "LLM"

    ci_out = await ContentIntelligenceAgent(llm_service=autospec_llm, repository=p45_repo).run(
        ContentIntelligenceInput(creators=qualified, brand_brief=brief)
    )
    report = ci_out.reports[qualified[0].id]
    assert report.reasoning_source == "LLM"

    p_out = await PersonalizationAgent(llm_service=autospec_llm, repository=p45_repo).run(
        PersonalizationInput(brand_brief=brief, creators=qualified, content_reports=ci_out.reports, campaign_id="camp_sig")
    )
    assert p_out.drafts[0].reasoning_source == "LLM"
    assert autospec_llm.generate_structured.await_count == 3


# ------------------------------------------------------------------------------
# 2. Provider selection: GRAVITY_LLM_URL + GRAVITY_RUN_TOKEN -> gateway + bearer
# ------------------------------------------------------------------------------

def test_llm_service_routes_to_gravity_gateway_with_bearer_when_env_set(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://llm.gateway.example.invalid/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_secret_run_token_xyz")
    reload_config()

    try:
        service = LLMService()
        client = service.get_client()
        assert str(client.openai_api_base).rstrip("/") == "https://llm.gateway.example.invalid/v1"
        assert client.openai_api_key.get_secret_value() == "grv_secret_run_token_xyz"
        assert client.model_name == "openai/gpt-6-luna"
    finally:
        monkeypatch.delenv("GRAVITY_LLM_URL", raising=False)
        monkeypatch.delenv("GRAVITY_RUN_TOKEN", raising=False)
        reload_config()


# ------------------------------------------------------------------------------
# 3. LLM provenance, masked fallback reasons, and report visibility
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_provenance_and_masked_fallback_reasons_in_report(p45_repo):
    autospec_llm = create_autospec(LLMService, instance=True)
    autospec_llm.generate_structured.side_effect = RuntimeError(
        "401 Missing Authentication header at https://openrouter.ai/api/v1 with Bearer sk-secret-12345"
    )

    workflow = create_multiagent_workflow(
        evaluation_agent=EvaluationAgent(llm_service=autospec_llm, repository=p45_repo),
        content_agent=ContentIntelligenceAgent(llm_service=autospec_llm, repository=p45_repo),
        personalization_agent=PersonalizationAgent(llm_service=autospec_llm, repository=p45_repo),
        repository=p45_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
            }
        }
    )

    result = final_state["result"]
    stats = result["stats"]
    assert stats["llm_decisions_count"] == 0
    assert stats["heuristic_decisions_count"] > 0
    assert "fallback" in result["summary"].lower()

    for lead in result["qualified_leads"]:
        assert lead["eval_reasoning_source"] == "HEURISTIC_FALLBACK"
        assert lead["content_reasoning_source"] == "HEURISTIC_FALLBACK"

    for card in result["outreach_drafts"]:
        assert card["reasoning_source"] == "HEURISTIC_FALLBACK"
        assert card["draft_label"] == "TEMPLATE DRAFT (no LLM used)"
        reason = card.get("fallback_reason") or ""
        assert "auth" in reason.lower()
        assert "sk-secret-12345" not in reason
        assert "openrouter.ai" not in reason


# ------------------------------------------------------------------------------
# 4. Draft quality guardrails (subject, creator-specific hooks, watched claim)
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_draft_quality_guardrails_across_three_fixture_creators(p45_repo):
    autospec_llm = create_autospec(LLMService, instance=True)
    autospec_llm.generate_structured.side_effect = RuntimeError("429 rate limit exceeded")

    brief = _brief()
    r_out = await ResearchAgent(repository=p45_repo).run(
        ResearchInput(query=brief.target_niche, target_count=5, force_fixture=True)
    )
    e_out = await EvaluationAgent(llm_service=autospec_llm, repository=p45_repo).run(
        EvaluationInput(brand_brief=brief, candidates=r_out.creators)
    )
    # Phase 5.7 Item 6: heuristic eval fallback sets channel_type="unclear" -> REVIEW
    qualified = e_out.review
    assert len(e_out.passed) == 0
    assert len(qualified) == 3

    ci_out = await ContentIntelligenceAgent(llm_service=autospec_llm, repository=p45_repo).run(
        ContentIntelligenceInput(creators=qualified, brand_brief=brief)
    )
    p_out = await PersonalizationAgent(llm_service=autospec_llm, repository=p45_repo).run(
        PersonalizationInput(brand_brief=brief, creators=qualified, content_reports=ci_out.reports, campaign_id="camp_qual")
    )

    assert len(p_out.drafts) == 3
    stripped_hooks = []
    for creator, draft in zip(qualified, p_out.drafts):
        report = ci_out.reports[creator.id]
        # Clean subject line: no parenthetical raw video title and no '...' truncation
        assert "(" not in draft.subject_line
        assert "..." not in draft.subject_line
        assert draft.subject_line.startswith("Collaboration idea: ")
        assert brief.brand_name in draft.subject_line
        assert draft.draft_label == "TEMPLATE DRAFT (no LLM used)"

        # Hook contains at least one creator-specific retrieved fact from report/metrics
        hook_lower = draft.personalized_hook.lower()
        has_theme = any(t.lower() in hook_lower for t in report.dominant_themes)
        has_anchor = draft.referenced_anchor_title.lower() in hook_lower
        has_er = creator.metrics and creator.metrics.views_based_er is not None and f"{creator.metrics.views_based_er}%" in hook_lower
        assert has_theme or has_anchor or has_er, f"Hook lacks creator-specific fact: {draft.personalized_hook}"

        # Normalize by stripping creator name and anchor title -> hooks must still be distinct
        norm = draft.personalized_hook.replace(creator.title, "").replace(draft.referenced_anchor_title, "").strip().lower()
        stripped_hooks.append(norm)

    assert len(set(stripped_hooks)) == 3
    for i in range(len(stripped_hooks)):
        for j in range(i + 1, len(stripped_hooks)):
            sim = SequenceMatcher(None, stripped_hooks[i], stripped_hooks[j]).ratio()
            assert sim < 0.70, f"Hooks {i} and {j} are too similar ({sim:.2f}): {stripped_hooks[i]} vs {stripped_hooks[j]}"


@pytest.mark.asyncio
async def test_drop_recently_watched_claim_when_no_video_evidence_url(p45_repo):
    brief = _brief()
    creator = Creator(
        id="c_no_vid",
        platform=Platform.YOUTUBE,
        platform_id="c_no_vid",
        handle="novidcreator",
        title="Meera Nair",
        url="https://youtube.com/@novidcreator",
        description="Clean skincare reviews",
        follower_count=20000,
        email="meera@creator.invalid",
        email_status=EmailStatus.FOUND_PUBLIC,
        metrics=EngagementMetrics(views_based_er=3.2),
        recent_content_samples=[],
    )

    autospec_llm = create_autospec(LLMService, instance=True)
    # Even if LLM says "I recently watched...", guardrail must strip/replace it when no video URL exists
    autospec_llm.generate_structured.return_value = LLMPitchDraft(
        subject_line="Collab idea for Meera: DermaGlow Botanics",
        personalized_hook="I recently watched your video and loved your skincare breakdown.",
        pitch_body="Hi Meera,\n\nI recently watched your channel and want to collaborate.",
        call_to_action="Interested in a sample?",
    )

    ci_out = await ContentIntelligenceAgent(llm_service=autospec_llm, repository=p45_repo).run(
        ContentIntelligenceInput(creators=[creator], brand_brief=brief)
    )
    p_out = await PersonalizationAgent(llm_service=autospec_llm, repository=p45_repo).run(
        PersonalizationInput(brand_brief=brief, creators=[creator], content_reports=ci_out.reports, campaign_id="camp_novid")
    )

    draft = p_out.drafts[0]
    assert "recently watched" not in draft.personalized_hook.lower()
    assert "recently watched" not in draft.pitch_body.lower()


# ------------------------------------------------------------------------------
# 5. Fixture safety (.invalid TLD + BLOCKED_FIXTURE_DATA in gravity mode)
# ------------------------------------------------------------------------------

def test_fixture_creators_use_invalid_tld_and_pass_extractor():
    assert len(FIXTURE_YOUTUBE_CREATORS) >= 3
    for fc in FIXTURE_YOUTUBE_CREATORS:
        extracted = extract_contact_info(fc["description"])
        assert extracted.email is not None
        assert extracted.email.endswith(".invalid"), f"Fixture email must use .invalid TLD: {extracted.email}"
        assert extracted.email_status == EmailStatus.FOUND_PUBLIC


@pytest.mark.asyncio
async def test_fixture_creator_blocked_from_gravity_delivery(p45_repo):
    gmail_send_tool = AsyncMock()
    gmail_draft_tool = AsyncMock()

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    c1 = Creator(
        id="c_fix_blk",
        platform=Platform.YOUTUBE,
        platform_id="UC_skincare_priya_in",
        handle="priyaglows",
        title="Priya Sharma",
        url="https://youtube.com/@priyaglows",
        follower_count=45000,
        email="collab@priyaglows.invalid",
        email_status=EmailStatus.FOUND_PUBLIC,
        data_source="FIXTURE_DATA",
    )
    p45_repo.upsert_creator(c1)
    draft = PersonalizedOutreachDraft(
        draft_id="d_fix_blk",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email=c1.email,
        subject_line="Collab idea for Priya: DermaGlow Botanics",
        pitch_body="Pitch body text long enough to validate cleanly.",
        personalized_hook="Hook referencing sunscreen testing.",
        referenced_anchor_title="Sunscreen Video",
        referenced_anchor_url="https://youtube.com/watch?v=vid_py_01",
        call_to_action="Open to trying a sample?",
    )

    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=p45_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_fix_blk",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    gmail_send_tool.ainvoke.assert_not_awaited()
    assert out.sent_count == 0
    assert out.blocked_fixture_count == 1
    assert out.batches[0].delivery_status == "BLOCKED_FIXTURE_DATA"


# ------------------------------------------------------------------------------
# 6. EmailStatus.FOUND_PUBLIC & safe SQLite migration from VERIFIED
# ------------------------------------------------------------------------------

def test_email_status_renamed_to_found_public_and_migrates_legacy_db(tmp_path):
    assert EmailStatus.FOUND_PUBLIC.value == "FOUND_PUBLIC"
    assert not hasattr(EmailStatus, "VERIFIED")

    extracted = extract_contact_info("Business inquiries: creator@brandstudio.in")
    assert extracted.email_status == EmailStatus.FOUND_PUBLIC

    # Create DB, insert a legacy 'VERIFIED' row, re-run init_database migration, and read back
    db_path = str(tmp_path / "legacy_verified.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            """
            INSERT INTO creators (id, platform, platform_id, handle, title, url, follower_count, email, email_status, outreach_status, discovered_at, updated_at)
            VALUES ('leg_1', 'youtube', 'leg_1', 'legacyhandle', 'Legacy', 'https://youtube.com/@legacy', 10000, 'leg@example.invalid', 'VERIFIED', 'DISCOVERED', '2026-01-01', '2026-01-01')
            """
        )
        raw.commit()

    init_database(conn)
    repo = CreatorRepository(db_conn=conn)
    loaded = repo.get_creator_by_id("leg_1")
    assert loaded is not None
    assert loaded.email_status == EmailStatus.FOUND_PUBLIC


# ------------------------------------------------------------------------------
# 7. gravity run --answer behavior via GRAVITY_ANSWERS env var
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_human_review_reads_gravity_answers_env_for_mock_delivery(p45_repo, monkeypatch):
    monkeypatch.setenv("GRAVITY_ANSWERS", json.dumps({"Approve outreach drafts?": "approve_all"}))
    workflow = create_multiagent_workflow(repository=p45_repo)

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
            }
        }
    )
    assert final_state["result"]["stats"]["sent"] == 0
    assert final_state["result"]["stats"]["simulated_sent"] >= 1
    assert all(b["approval_status"] == "APPROVED" for b in final_state["outreach_batches"])


@pytest.mark.asyncio
async def test_human_review_stays_pending_without_gravity_answers(p45_repo, monkeypatch):
    monkeypatch.delenv("GRAVITY_ANSWERS", raising=False)
    workflow = create_multiagent_workflow(repository=p45_repo)

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
            }
        }
    )
    assert final_state["result"]["stats"]["sent"] == 0
    assert final_state["result"]["stats"]["pending_approval"] >= 1
