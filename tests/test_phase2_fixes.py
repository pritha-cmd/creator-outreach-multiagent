"""TDD tests for Phase 2 P0 correctness fixes.

Written before fixes so each defect can be observed failing on unfixed code,
then verified passing after the fix.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput
from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from agents.evaluation_agent import EvaluationAgent, EvaluationInput
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import PersonalizationAgent, PersonalizationInput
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
    EvaluationResult,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from orchestrator.graph import create_multiagent_workflow
from orchestrator.state import CreatorState
from outreach.senders import GravityGmailSender
from utils.config import reload_config


@pytest.fixture
def phase2_repo(tmp_path):
    db_path = str(tmp_path / "phase2_test.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    return CreatorRepository(db_conn=conn)


def _make_creator(cid: str, handle: str, email: str | None = None, description: str = "") -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=cid,
        handle=handle,
        title=f"Creator {handle}",
        url=f"https://youtube.com/@{handle}",
        description=description,
        follower_count=25000,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        metrics=EngagementMetrics(views_based_er=3.5, subscriber_based_er=4.0),
    )


def _make_draft(draft_id: str, creator_id: str, email: str | None = "creator@example.org") -> PersonalizedOutreachDraft:
    return PersonalizedOutreachDraft(
        draft_id=draft_id,
        creator_id=creator_id,
        recipient_name=f"Creator {creator_id}",
        recipient_email=email,
        subject_line="Collaboration Opportunity with Demo Brand",
        pitch_body="Hi there! Loved your recent skincare formulation video and would love to partner.",
        personalized_hook="Loved your recent skincare formulation video.",
        referenced_anchor_title="Skincare Routine Video",
        referenced_anchor_url="https://youtube.com/watch?v=abc123",
        call_to_action="Reply if you are open to a product review collaboration.",
    )


# ------------------------------------------------------------------------------
# Fix 1: Enrichment preserves enriched review creators in state & finalize_node
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enrichment_preserves_enriched_review_creators_in_state_and_finalize(phase2_repo):
    class StubResearchAgent(ResearchAgent):
        async def run(self, input_data: ResearchInput):
            from agents.research_agent import ResearchOutput

            c_pass = DiscoveredCreator(
                platform=Platform.YOUTUBE,
                platform_id="pass_ch_1",
                handle="passcreator",
                title="Pass Creator",
                url="https://youtube.com/@passcreator",
                description="Collabs: pass@creator.in",
                follower_count=30000,
                source_url="FIXTURE_DATA://stub",
            )
            c_rev = DiscoveredCreator(
                platform=Platform.YOUTUBE,
                platform_id="rev_ch_1",
                handle="reviewcreator",
                title="Review Creator",
                url="https://youtube.com/@reviewcreator",
                description="For business inquiries: review@creator.in | IG @reviewig",
                follower_count=30000,
                source_url="FIXTURE_DATA://stub",
            )
            return ResearchOutput(
                creators=[c_pass, c_rev],
                total_found=2,
                source_attribution="FIXTURE_DATA",
                search_query=input_data.query,
            )

    class StubEvalAgent(EvaluationAgent):
        async def run(self, input_data: EvaluationInput):
            from agents.evaluation_agent import EvaluationOutput

            d_pass, d_rev = input_data.candidates[0], input_data.candidates[1]
            c_pass = Creator(
                platform=d_pass.platform,
                platform_id=d_pass.platform_id,
                handle=d_pass.handle,
                title=d_pass.title,
                url=d_pass.url,
                follower_count=d_pass.follower_count,
                description=d_pass.description,
                metrics=EngagementMetrics(views_based_er=4.0),
                evaluation=EvaluationResult(
                    classification=QualificationCategory.PASS,
                    niche_relevance_score=8.5,
                    follower_count_fit=True,
                    engagement_fit=True,
                    evidence_summary="Strong fit",
                ),
            )
            c_pass.id = phase2_repo.upsert_creator(c_pass)

            c_rev = Creator(
                platform=d_rev.platform,
                platform_id=d_rev.platform_id,
                handle=d_rev.handle,
                title=d_rev.title,
                url=d_rev.url,
                follower_count=d_rev.follower_count,
                description=d_rev.description,
                metrics=EngagementMetrics(views_based_er=4.0),
                evaluation=EvaluationResult(
                    classification=QualificationCategory.REVIEW,
                    niche_relevance_score=5.5,
                    follower_count_fit=True,
                    engagement_fit=True,
                    evidence_summary="Borderline niche fit",
                ),
            )
            c_rev.id = phase2_repo.upsert_creator(c_rev)

            return EvaluationOutput(
                evaluated_creators=[c_pass, c_rev],
                passed=[c_pass],
                review=[c_rev],
                failed=[],
                total_evaluated=2,
            )

    workflow = create_multiagent_workflow(
        research_agent=StubResearchAgent(repository=phase2_repo),
        evaluation_agent=StubEvalAgent(repository=phase2_repo),
        repository=phase2_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Demo Brand",
                "brand_description": "Clean skincare brand for testing",
                "product_category": "Skincare",
                "target_niche": "Indian skincare",
            }
        }
    )

    assert "enriched_review_creators" in final_state
    enriched_rev = final_state["enriched_review_creators"]
    assert len(enriched_rev) == 1
    assert enriched_rev[0].email == "review@creator.in"
    assert enriched_rev[0].email_status == EmailStatus.FOUND_PUBLIC

    # Qualified and review remain separate
    qualified_ids = {c.id for c in final_state["qualified_creators"]}
    assert enriched_rev[0].id not in qualified_ids

    # finalize_node reports enriched review record (with email), not unenriched original
    review_rows = final_state["result"]["review_candidates"]
    assert len(review_rows) == 1
    assert review_rows[0].get("email") == "review@creator.in"


# ------------------------------------------------------------------------------
# Fix 2: Delivery status inspection & failed_count
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_outreach_sender_returns_failure_persists_real_status(phase2_repo):
    c1 = _make_creator("yt_fail_1", "failone", email="fail1@creator.in")
    phase2_repo.upsert_creator(c1)
    draft = _make_draft("draft_fail_1", c1.id, c1.email)

    fake_sender = MagicMock()
    fake_sender.send_email.return_value = {
        "delivery_status": "FAILED",
        "mode": "gravity",
        "error": "Gateway 550 mailbox unavailable",
    }

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=phase2_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_fail",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 0
    assert out.failed_count == 1
    assert out.batches[0].delivery_status == "FAILED"
    assert "550" in out.batches[0].delivery_note

    rows = phase2_repo.list_outreach_messages(campaign_id="camp_fail")
    assert rows[0]["delivery_status"] == "FAILED"
    assert "550" in (rows[0]["error_message"] or "")


@pytest.mark.asyncio
async def test_outreach_sender_returns_approval_rejected_persists_status(phase2_repo):
    c1 = _make_creator("yt_rej_gw", "rejgw", email="rejgw@creator.in")
    phase2_repo.upsert_creator(c1)
    draft = _make_draft("draft_rej_gw", c1.id, c1.email)

    fake_sender = MagicMock()
    fake_sender.send_email.return_value = {
        "delivery_status": "APPROVAL_REJECTED",
        "mode": "gravity",
        "error": "APPROVAL_REJECTED by user at gateway",
    }

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=phase2_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_rej_gw",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 0
    assert out.failed_count == 0
    assert out.gateway_not_approved == 1
    assert out.batches[0].delivery_status == "NOT_APPROVED_AT_GATEWAY"

    rows = phase2_repo.list_outreach_messages(campaign_id="camp_rej_gw")
    assert rows[0]["delivery_status"] == "NOT_APPROVED_AT_GATEWAY"


@pytest.mark.asyncio
async def test_outreach_sender_raises_exception_persists_failed(phase2_repo):
    c1 = _make_creator("yt_exc_1", "excone", email="exc@creator.in")
    phase2_repo.upsert_creator(c1)
    draft = _make_draft("draft_exc_1", c1.id, c1.email)

    fake_sender = MagicMock()
    fake_sender.send_email.side_effect = RuntimeError("Connection timed out")

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=phase2_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_exc",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 0
    assert out.failed_count == 1
    assert len(out.batches) == 1
    assert out.batches[0].delivery_status == "FAILED"
    assert "Connection timed out" in out.batches[0].delivery_note

    rows = phase2_repo.list_outreach_messages(campaign_id="camp_exc")
    assert rows[0]["delivery_status"] == "FAILED"
    assert "Connection timed out" in (rows[0]["error_message"] or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_response", [{}, None, {"unexpected": "value"}])
async def test_outreach_sender_malformed_or_empty_response_persists_failed(phase2_repo, bad_response):
    c1 = _make_creator("yt_mal_1", "malone", email="mal@creator.in")
    phase2_repo.upsert_creator(c1)
    draft = _make_draft("draft_mal_1", c1.id, c1.email)

    fake_sender = MagicMock()
    fake_sender.send_email.return_value = bad_response

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=phase2_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_mal",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 0
    assert out.failed_count == 1
    assert out.batches[0].delivery_status == "FAILED"

    rows = phase2_repo.list_outreach_messages(campaign_id="camp_mal")
    assert rows[0]["delivery_status"] == "FAILED"


@pytest.mark.asyncio
async def test_outreach_sender_success_increments_sent_count(phase2_repo):
    c1 = _make_creator("yt_ok_1", "okone", email="ok@creator.in")
    phase2_repo.upsert_creator(c1)
    draft = _make_draft("draft_ok_1", c1.id, c1.email)

    fake_sender = MagicMock()
    fake_sender.send_email.return_value = {"delivery_status": "SENT", "mode": "mock"}

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=phase2_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_ok",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 1
    assert out.failed_count == 0
    assert out.batches[0].delivery_status == "SENT"


# ------------------------------------------------------------------------------
# Fix 3: Remove hardcoded force_mock=True; delivery mode comes from config
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_outreach_node_uses_config_delivery_mode_not_hardcoded_mock(phase2_repo, monkeypatch):
    monkeypatch.setenv("OUTREACH_EMAIL_MODE", "gravity")
    reload_config()

    observed_senders: list[str] = []

    async def fake_gravity_send(self, recipient_email, subject, body, approval_status):
        observed_senders.append(type(self).__name__)
        return {"status": "FAILED", "message": "test stub", "detail": {"mode": "gravity"}}

    monkeypatch.setattr(GravityGmailSender, "send", fake_gravity_send)

    class StubResearchAgent(ResearchAgent):
        async def run(self, input_data: ResearchInput):
            from agents.research_agent import ResearchOutput

            return ResearchOutput(
                creators=[
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="mode_c1",
                        handle="modecreator",
                        title="Indian Skincare Clean Beauty Mode Creator",
                        url="https://youtube.com/@modecreator",
                        description="Indian skincare and clean beauty routines. Business: lead@creator.in",
                        follower_count=30000,
                        recent_content_samples=[
                            {
                                "video_id": "v_mode_1",
                                "title": "Indian Clean Skincare Routine",
                                "url": "https://youtube.com/watch?v=v_mode_1",
                                "views": 10000,
                                "likes": 500,
                                "comments": 40,
                            }
                        ],
                        source_url="https://www.googleapis.com/youtube/v3/channels?id=mode_c1",
                        data_source="LIVE_API",
                    )
                ],
                total_found=1,
                source_attribution="LIVE_API",
                search_query=input_data.query,
            )

    class StubPersonalizationAgent(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            from agents.personalization_agent import PersonalizationOutput

            drafts = [_make_draft("fixed_draft_1", input_data.creators[0].id, "lead@creator.in")]
            return PersonalizationOutput(drafts=drafts, total_drafted=1, validated_anchors_count=1)

    workflow = create_multiagent_workflow(
        research_agent=StubResearchAgent(repository=phase2_repo),
        personalization_agent=StubPersonalizationAgent(repository=phase2_repo),
        repository=phase2_repo,
    )

    try:
        await workflow.ainvoke(
            {
                "inputs": {
                    "brand_name": "ModeTest Brand",
                    "brand_description": "Clean skincare brand testing delivery mode config",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare & clean beauty",
                    "approvals": [
                        {"draft_id": "fixed_draft_1", "status": "APPROVED", "reviewed_by": "Tester"}
                    ],
                }
            }
        )
    finally:
        monkeypatch.delenv("OUTREACH_EMAIL_MODE", raising=False)
        reload_config()

    assert observed_senders == ["GravityGmailSender"]


# ------------------------------------------------------------------------------
# Fix 4: elapsed_ms computed with * 1000 across all 6 agents
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_all_agents_compute_elapsed_ms_with_1000_multiplier(phase2_repo, monkeypatch):
    from types import SimpleNamespace
    import agents.content_agent as content_mod
    import agents.enrichment_agent as enrichment_mod
    import agents.evaluation_agent as evaluation_mod
    import agents.outreach_agent as outreach_mod
    import agents.personalization_agent as personalization_mod
    import agents.research_agent as research_mod

    # Patch each agent module's `time` reference so internal asyncio/httpx perf_counter calls don't interfere
    for mod in (research_mod, evaluation_mod, enrichment_mod, content_mod, personalization_mod, outreach_mod):
        ticks = iter([0.0, 0.25])
        monkeypatch.setattr(mod, "time", SimpleNamespace(perf_counter=lambda it=ticks: next(it)))

    brief = BrandBrief(
        brand_name="Timing Brand",
        brand_description="Testing accurate millisecond elapsed_ms computation",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
    )

    r_out = await ResearchAgent(repository=phase2_repo).run(ResearchInput(query="Indian skincare", target_count=1, force_fixture=True))
    assert r_out.execution_time_ms == 250.0

    e_out = await EvaluationAgent(repository=phase2_repo).run(EvaluationInput(brand_brief=brief, candidates=r_out.creators))
    assert e_out.execution_time_ms == 250.0

    c_stub = _make_creator("yt_time_1", "timecreator", email="t@creator.in")
    en_out = await CreatorEnrichmentAgent(repository=phase2_repo).run(EnrichmentInput(creators=[c_stub]))
    assert en_out.execution_time_ms == 250.0

    ci_out = await ContentIntelligenceAgent(repository=phase2_repo).run(ContentIntelligenceInput(creators=[c_stub], brand_brief=brief))
    assert ci_out.execution_time_ms == 250.0

    p_out = await PersonalizationAgent(repository=phase2_repo).run(PersonalizationInput(brand_brief=brief, creators=[c_stub], content_reports=ci_out.reports, campaign_id="camp_t"))
    assert p_out.execution_time_ms == 250.0

    o_out = await ApprovalAndOutreachAgent(repository=phase2_repo).run(OutreachInput(campaign_id="camp_t", drafts=p_out.drafts, creators=[c_stub]))
    assert o_out.execution_time_ms == 250.0


# ------------------------------------------------------------------------------
# Fix 5: Final report counts consistency with batch records
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_finalize_report_stats_consistent_with_batch_records(phase2_repo):
    class MixedSender:
        def send_email(self, recipient_email, subject, body, approval_status, mode_override=None):
            if "fail" in recipient_email:
                return {"delivery_status": "FAILED", "mode": "mock", "error": "Simulated send failure"}
            return {"delivery_status": "SENT", "mode": "mock"}

    class StubPersonalizationAgent(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            from agents.personalization_agent import PersonalizationOutput

            drafts = [
                _make_draft("d_sent", input_data.creators[0].id, "ok@creator.in"),
                _make_draft("d_fail", input_data.creators[min(1, len(input_data.creators) - 1)].id, "fail@creator.in"),
                _make_draft("d_pend", input_data.creators[min(2, len(input_data.creators) - 1)].id, "pend@creator.in"),
            ]
            return PersonalizationOutput(drafts=drafts, total_drafted=len(drafts), validated_anchors_count=len(drafts))

    outreach_agent = ApprovalAndOutreachAgent(email_sender=MixedSender(), repository=phase2_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalizationAgent(repository=phase2_repo),
        outreach_agent=outreach_agent,
        repository=phase2_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Stats Brand",
                "brand_description": "Testing stats consistency with batch delivery statuses",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "approvals": [
                    {"draft_id": "d_sent", "status": "APPROVED"},
                    {"draft_id": "d_fail", "status": "APPROVED"},
                    {"draft_id": "d_pend", "status": "PENDING"},
                ],
            }
        }
    )

    batches = final_state["outreach_batches"]
    stats = final_state["result"]["stats"]

    assert stats["sent"] == sum(1 for b in batches if b["delivery_status"] == "SENT") == 1
    assert stats["failed"] == sum(
        1 for b in batches if b["delivery_status"] in ("FAILED", "APPROVAL_REJECTED", "APPROVAL_TIMEOUT")
    ) == 1
    assert stats["pending_approval"] == sum(1 for b in batches if b["delivery_status"] == "PENDING_APPROVAL") == 1
    assert stats["manual_dm_required"] == sum(1 for b in batches if b["delivery_status"] == "MANUAL_DM_REQUIRED")


# ------------------------------------------------------------------------------
# Fix 6: No "7-agent" / "seven" / "Agent 7" misnomer in code, scripts, manifest
# ------------------------------------------------------------------------------

def test_no_seven_agent_misnomer_in_source_scripts_manifest():
    root = Path(__file__).resolve().parent.parent
    targets = list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")) + [root / "manifest.yaml"]
    offenders = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        for needle in ("7-agent", "7 agent", "seven", "agent 7"):
            if needle in lower:
                offenders.append((str(path.relative_to(root)), needle))
    assert offenders == [], f"Found inaccurate 7-agent references: {offenders}"
