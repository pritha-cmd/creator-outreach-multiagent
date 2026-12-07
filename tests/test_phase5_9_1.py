"""Phase 5.9.1 TDD suite: test-recipient data-source/no-email coverage, hosted GRAVITY_ANSWERS safety, and gateway parser fixtures."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest

from agents.content_agent import ContentIntelligenceAgent, ContentSemanticAnalysis
from agents.enrichment_agent import CreatorEnrichmentAgent
from agents.evaluation_agent import EvaluationAgent, NicheRelevanceAssessment
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import LLMPitchDraft
from agents.research_agent import ResearchAgent, ResearchOutput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import GravityGmailSender
from services.llm_service import LLMService

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_creator(
    cid: str,
    *,
    email: str | None,
    data_source: str,
    title: str = "Test Creator",
) -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle=f"handle_{cid}",
        title=title,
        url=f"https://youtube.com/@handle_{cid}",
        follower_count=45000,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source=data_source,
        metrics=EngagementMetrics(views_based_er=4.1, subscriber_based_er=3.8, sample_video_count=5),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=8.5,
            follower_count_fit=True,
            engagement_fit=True,
            channel_type="individual_creator",
            reasoning_source="LLM",
        ),
    )


def _make_draft(draft_id: str, creator_id: str, recipient_name: str, recipient_email: str | None) -> PersonalizedOutreachDraft:
    return PersonalizedOutreachDraft(
        draft_id=draft_id,
        creator_id=creator_id,
        recipient_name=recipient_name,
        recipient_email=recipient_email,
        subject_line=f"Collab idea for {recipient_name}",
        pitch_body=f"Hi {recipient_name},\n\nGreat content.\n\nOpen to a quick reply?\n\nBest,\nStrideLab",
        personalized_hook="Great video breakdown.",
        referenced_anchor_title="Marathon Shoe Test",
        referenced_anchor_url="https://www.youtube.com/watch?v=vid_1",
        call_to_action="Open to a quick reply?",
        tone="warm",
    )


# ---------------------------------------------------------------------------
# Item 1: Test-recipient mode handles fixture, no-email, and email creators (0, 1, 3 drafts)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("num_drafts", [0, 1, 3])
async def test_recipient_mode_handles_fixture_no_email_and_live_email_creators(tmp_path, num_drafts):
    db = DatabaseConnection(str(tmp_path / f"tr_mix_{num_drafts}.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    tool_calls: list[dict] = []

    async def fake_gmail_send(payload: dict):
        tool_calls.append(dict(payload))
        return json.dumps({"successful": True, "data": {"id": f"msg_{len(tool_calls)}", "labelIds": ["SENT"]}})

    fake_send_tool = SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_gmail_send))

    async def fake_loader():
        return {"gmail_send": fake_send_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=repo)

    # Mix covers: 0=FIXTURE_DATA with email, 1=LIVE_API with NO email, 2=LIVE_API with real email
    specs = [
        ("c_fix", "fixture@priya.invalid", "FIXTURE_DATA", "FIXTURE DATA"),
        ("c_noem", None, "LIVE_API", "LIVE DATA"),
        ("c_live", "creator.live@realcreator.org", "LIVE_API", "LIVE DATA"),
    ][:num_drafts]

    creators: list[Creator] = []
    drafts: list[PersonalizedOutreachDraft] = []
    approvals: list[ApprovalRecord] = []
    secret_emails = [s[1] for s in specs if s[1]]

    for cid, em, ds, _expected_ds_banner in specs:
        c = _make_creator(cid, email=em, data_source=ds, title=f"Creator {cid}")
        repo.upsert_creator(c)
        creators.append(c)
        d = _make_draft(f"d_{cid}", c.id, c.title, em)
        drafts.append(d)
        approvals.append(ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED))

    tester_addr = "safety.tester@mycompany.org"
    out = await agent.run(
        OutreachInput(
            campaign_id=f"camp_mix_{num_drafts}",
            drafts=drafts,
            creators=creators,
            approval_actions=approvals,
            test_recipient_email=tester_addr,
        )
    )

    assert len(tool_calls) == num_drafts
    assert out.test_sent_count == num_drafts
    assert out.sent_count == 0
    assert out.manual_dm_count == 0
    assert out.blocked_fixture_count == 0

    for idx, (_cid, orig_em, _ds, expected_ds_banner) in enumerate(specs):
        call_payload = tool_calls[idx]
        assert call_payload["recipient_email"] == tester_addr
        assert call_payload["subject"].startswith("[TEST - would go to ")
        assert expected_ds_banner in call_payload["body"]
        assert "no creator was contacted" in call_payload["body"].lower()
        for raw_em in secret_emails:
            assert raw_em not in json.dumps(call_payload)
        assert out.batches[idx].delivery_status == "TEST_SENT"
        assert not repo.is_creator_contacted("youtube", creators[idx].platform_id)


@pytest.mark.asyncio
async def test_unset_test_recipient_mode_keeps_fixture_block_and_manual_dm_unchanged(tmp_path):
    db = DatabaseConnection(str(tmp_path / "tr_unset.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_send_tool = SimpleNamespace(ainvoke=AsyncMock())

    async def fake_loader():
        return {"gmail_send": fake_send_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=repo)

    c_fix = _make_creator("c_fix", email="fixture@priya.invalid", data_source="FIXTURE_DATA")
    c_noem = _make_creator("c_noem", email=None, data_source="LIVE_API")
    repo.upsert_creator(c_fix)
    repo.upsert_creator(c_noem)

    d_fix = _make_draft("d_fix", c_fix.id, c_fix.title, c_fix.email)
    d_noem = _make_draft("d_noem", c_noem.id, c_noem.title, None)
    approvals = [
        ApprovalRecord(draft_id="d_fix", creator_id=c_fix.id, status=ApprovalStatus.APPROVED),
        ApprovalRecord(draft_id="d_noem", creator_id=c_noem.id, status=ApprovalStatus.APPROVED),
    ]

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_unset",
            drafts=[d_fix, d_noem],
            creators=[c_fix, c_noem],
            approval_actions=approvals,
            test_recipient_email=None,
        )
    )

    fake_send_tool.ainvoke.assert_not_awaited()
    assert out.test_sent_count == 0
    assert out.sent_count == 0
    assert out.blocked_fixture_count == 1
    assert out.manual_dm_count == 1
    batches = {b.draft_id: b.delivery_status for b in out.batches}
    assert batches["d_fix"] == "BLOCKED_FIXTURE_DATA"
    assert batches["d_noem"] == "MANUAL_DM_REQUIRED"


# ---------------------------------------------------------------------------
# Item 2: Hosted safety — GRAVITY_ANSWERS must be ignored when gravity module is present
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hosted_gravity_ignores_gravity_answers_env_shortcut(tmp_path, monkeypatch):
    import orchestrator.graph as graph_mod

    db = DatabaseConnection(str(tmp_path / "hosted_env.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    # Set GRAVITY_ANSWERS to approve_all — must NOT auto-approve when gravity.ask exists!
    monkeypatch.setenv("GRAVITY_ANSWERS", json.dumps({"Approve outreach drafts?": "approve_all"}))

    ask_prompts: list[tuple[str, list | None, str | None]] = []

    def hosted_ask(prompt, options=None, default=None):
        ask_prompts.append((prompt, options, default))
        return default or "keep_pending"

    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=hosted_ask))

    class _TwoStubResearch(ResearchAgent):
        async def run(self, input_data):
            return ResearchOutput(
                creators=[
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="UC_H0",
                        handle="h0",
                        title="Runner H0",
                        url="https://youtube.com/@h0",
                        follower_count=40000,
                        description="Email: h0@runner.org",
                        recent_content_samples=[{"id": "vh0", "title": "Shoe Test H0", "url": "https://www.youtube.com/watch?v=vh0", "view_count": 30000, "likes": 1400, "comments": 80}],
                        data_source="LIVE_API",
                    ),
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="UC_H1",
                        handle="h1",
                        title="Runner H1",
                        url="https://youtube.com/@h1",
                        follower_count=42000,
                        description="Email: h1@runner.org",
                        recent_content_samples=[{"id": "vh1", "title": "Shoe Test H1", "url": "https://www.youtube.com/watch?v=vh1", "view_count": 31000, "likes": 1450, "comments": 85}],
                        data_source="LIVE_API",
                    ),
                ],
                total_found=2,
                source_attribution="LIVE_API",
                data_source="LIVE_API",
                api_results_count=2,
                search_query="running",
            )

    fake_llm = create_autospec(LLMService, instance=True)

    async def _gen(*, prompt, schema, system_prompt=None):
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.7, reasoning="Fit", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name="Runner",
                own_brand_signal="none",
                promotes_competitors="none",
                dominant_themes=["Footwear"],
                recurring_subjects=["Running"],
                communication_style="Clear",
                brand_alignment_score=8.7,
            )
        if schema is LLMPitchDraft:
            t = "Shoe Test H0" if "Shoe Test H0" in prompt else "Shoe Test H1"
            return LLMPitchDraft(
                subject_line="Collab idea for Runner: StrideLab",
                personalized_hook=f'Your video "{t}" tests daily trainers well.',
                pitch_body=f'Hi Runner,\n\nWe are StrideLab.\n\nYour video "{t}" stood out cleanly.\n\nOpen to a quick reply?\n\nBest regards,\nStrideLab Team',
                call_to_action="Open to a quick reply?",
                reasoning_source="LLM",
            )
        raise AssertionError(schema)

    fake_llm.generate_structured = AsyncMock(side_effect=_gen)
    send_spy = AsyncMock()
    wf = create_multiagent_workflow(
        research_agent=_TwoStubResearch(repository=repo),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        enrichment_agent=CreatorEnrichmentAgent(repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        outreach_agent=ApprovalAndOutreachAgent(email_sender=SimpleNamespace(send=send_spy), repository=repo),
        repository=repo,
    )

    final_state = await wf.ainvoke(
        {
            "inputs": {
                "brand_name": "StrideLab",
                "brand_description": "Running shoes built for humid marathons",
                "product_category": "Footwear",
                "target_niche": "Indian marathon & running gear",
            }
        }
    )

    # Hosted per-draft gravity.ask MUST have been called for BOTH drafts, bypassing GRAVITY_ANSWERS
    assert len(ask_prompts) == 2
    assert all(opts == ["approve", "reject", "keep_pending"] and dflt == "keep_pending" for _, opts, dflt in ask_prompts)
    assert final_state["result"]["stats"]["approved"] == 0
    assert final_state["result"]["stats"]["pending"] == 2
    assert final_state["result"]["stats"]["sent"] == 0
    send_spy.assert_not_awaited()


# ---------------------------------------------------------------------------
# Item 3: Gateway text fixture + documented parser function
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gmail_send_results_fixture_drives_parser():
    from outreach.senders import parse_gmail_send_result

    assert parse_gmail_send_result.__doc__ and len(parse_gmail_send_result.__doc__.strip()) >= 40

    fixture_path = ROOT_DIR / "tests" / "fixtures" / "gmail_send_results.json"
    assert fixture_path.exists()
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))

    for required_group in ("success", "approval_rejected", "approval_timeout", "errors", "empty"):
        assert required_group in cases and len(cases[required_group]) >= 1

    for group_name in ("success", "approval_rejected", "approval_timeout", "errors", "empty"):
        for case in cases[group_name]:
            parsed_status, _msg, _detail = parse_gmail_send_result(case["raw"])
            assert parsed_status == case["expected_status"], f"{group_name}/{case['name']}"

            gmail_send_tool = SimpleNamespace(ainvoke=AsyncMock(return_value=case["raw"]))
            gmail_draft_tool = SimpleNamespace(
                ainvoke=AsyncMock(return_value={"successful": True, "data": {"id": "draft_1"}})
            )

            async def _loader():
                return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

            sender = GravityGmailSender(tools_loader=_loader)
            res = await sender.send(
                recipient_email="tester@mycompany.org",
                subject="Subject",
                body="Body",
                approval_status=ApprovalStatus.APPROVED,
            )
            assert res.status == case["expected_status"], f"sender {group_name}/{case['name']}"
