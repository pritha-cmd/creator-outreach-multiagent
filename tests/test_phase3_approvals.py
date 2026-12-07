"""TDD tests for Pre-Phase 3 fixes and Phase 3 Native Gravity Approvals."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langgraph.errors import GraphBubbleUp
from pydantic import ValidationError

from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import PersonalizationAgent, PersonalizationInput, PersonalizationOutput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    EmailStatus,
    EngagementMetrics,
    PersonalizedOutreachDraft,
    Platform,
)
from orchestrator.graph import create_multiagent_workflow
from tools.email_sender import UnauthorizedOutreachError
from utils.config import SystemConfig


@pytest.fixture
def p3_repo(tmp_path):
    db_path = str(tmp_path / "phase3_test.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    return CreatorRepository(db_conn=conn)


def _creator(cid: str, handle: str, email: str | None = "creator@example.in") -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=cid,
        handle=handle,
        title=f"Creator {handle}",
        url=f"https://youtube.com/@{handle}",
        follower_count=25000,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        metrics=EngagementMetrics(views_based_er=3.5),
    )


def _draft(draft_id: str, creator_id: str, email: str | None = "creator@example.in") -> PersonalizedOutreachDraft:
    return PersonalizedOutreachDraft(
        draft_id=draft_id,
        creator_id=creator_id,
        recipient_name=f"Creator {creator_id}",
        recipient_email=email,
        subject_line="Collaboration Opportunity with Demo Brand",
        pitch_body="Loved your recent skincare formulation breakdown and would love to partner.",
        personalized_hook="Loved your recent skincare formulation breakdown.",
        referenced_anchor_title="Skincare Routine Video",
        referenced_anchor_url="https://youtube.com/watch?v=abc123",
        call_to_action="Let me know if you are open to collaborating.",
    )


# ------------------------------------------------------------------------------
# Pre-Phase 3 (a): UnauthorizedOutreachError is per-draft, continues batch
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unauthorized_outreach_error_is_per_draft_and_continues_batch(p3_repo):
    c1 = _creator("c_unauth_1", "unauth1", "one@example.in")
    c2 = _creator("c_unauth_2", "unauth2", "two@example.in")
    p3_repo.upsert_creator(c1)
    p3_repo.upsert_creator(c2)

    d1 = _draft("d_unauth_1", c1.id, c1.email)
    d2 = _draft("d_unauth_2", c2.id, c2.email)

    class FlakyAuthSender:
        async def send(self, recipient_email, subject, body, approval_status):
            if "one@" in recipient_email:
                raise UnauthorizedOutreachError("Missing signed approval token for draft 1")
            return {"status": "SENT", "message": "ok", "detail": {"mode": "mock"}}

    agent = ApprovalAndOutreachAgent(email_sender=FlakyAuthSender(), repository=p3_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_unauth",
            drafts=[d1, d2],
            creators=[c1, c2],
            approval_actions=[
                ApprovalRecord(draft_id=d1.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED),
                ApprovalRecord(draft_id=d2.draft_id, creator_id=c2.id, status=ApprovalStatus.APPROVED),
            ],
        )
    )

    assert len(out.batches) == 2
    assert out.batches[0].delivery_status == "BLOCKED_UNAUTHORIZED"
    assert out.batches[1].delivery_status == "SENT"
    assert out.sent_count == 1
    assert out.unauthorized_attempts_blocked == 1

    msgs = {m["id"]: m for m in p3_repo.list_outreach_messages(campaign_id="camp_unauth")}
    assert msgs[d1.draft_id]["delivery_status"] == "BLOCKED_UNAUTHORIZED"
    assert msgs[d2.draft_id]["delivery_status"] == "SENT"


# ------------------------------------------------------------------------------
# Pre-Phase 3 (b): finalize_node summary computed from batch records
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_finalize_summary_reflects_computed_batch_counts_not_hardcoded(p3_repo):
    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            return PersonalizationOutput(
                drafts=[_draft("sum_d1", c0.id, "lead@example.in")],
                total_drafted=1,
                validated_anchors_count=1,
            )

    class AnomalySender:
        async def send(self, recipient_email, subject, body, approval_status):
            raise UnauthorizedOutreachError("Simulated unauthorized block")

    agent = ApprovalAndOutreachAgent(email_sender=AnomalySender(), repository=p3_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalization(repository=p3_repo),
        outreach_agent=agent,
        repository=p3_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Summary Brand",
                "brand_description": "Testing computed summary counts in finalize_node",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "approvals": [{"draft_id": "sum_d1", "status": "APPROVED"}],
            }
        }
    )

    summary = final_state["result"]["summary"]
    assert "zero unapproved emails dispatched" not in summary.lower()
    assert "1 unauthorized blocked" in summary.lower() or "0 sent" in summary.lower()


# ------------------------------------------------------------------------------
# Phase 3.2: Remove SMTP fields from SystemConfig, .env.example, email_sender.py
# ------------------------------------------------------------------------------

def test_smtp_removed_from_config_env_example_and_email_sender(monkeypatch):
    cfg = SystemConfig()
    for removed_attr in ("smtp_host", "smtp_port", "smtp_username", "smtp_password"):
        assert not hasattr(cfg, removed_attr), f"Unexpected SMTP field still on SystemConfig: {removed_attr}"

    monkeypatch.setenv("OUTREACH_EMAIL_MODE", "gravity")
    assert SystemConfig().outreach_email_mode == "gravity"

    monkeypatch.setenv("OUTREACH_EMAIL_MODE", "smtp")
    with pytest.raises(ValidationError):
        SystemConfig()

    root = Path(__file__).resolve().parent.parent
    email_sender_src = (root / "src" / "tools" / "email_sender.py").read_text(encoding="utf-8")
    assert "smtplib" not in email_sender_src

    env_example = (root / ".env.example").read_text(encoding="utf-8")
    for env_key in ("SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME", "SMTP_PASSWORD"):
        assert env_key not in env_example


# ------------------------------------------------------------------------------
# Phase 3.1: Sender abstraction (MockSender & GravityGmailSender)
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mock_sender_typed_result_and_approval_gate():
    from outreach.senders import MockSender

    sender = MockSender()
    res = await sender.send(
        recipient_email="creator@example.in",
        subject="Partnership",
        body="Hello! We loved your latest skincare video.",
        approval_status=ApprovalStatus.APPROVED,
    )
    assert res.status == "SIMULATED_SENT"
    assert res.detail["mode"] == "mock"
    assert res.message

    with pytest.raises(UnauthorizedOutreachError):
        await sender.send(
            recipient_email="creator@example.in",
            subject="Partnership",
            body="Hello!",
            approval_status=ApprovalStatus.PENDING,
        )


@pytest.mark.asyncio
async def test_gravity_gmail_sender_approved_returns_sent():
    from outreach.senders import GravityGmailSender

    gmail_send_tool = AsyncMock()
    gmail_send_tool.ainvoke.return_value = {"successful": True, "data": {"id": "msg_123", "threadId": "thr_9"}}
    gmail_draft_tool = AsyncMock()

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    res = await sender.send(
        recipient_email="creator@example.in",
        subject="Collab",
        body="Body text here",
        approval_status=ApprovalStatus.APPROVED,
    )

    assert res.status == "SENT"
    gmail_send_tool.ainvoke.assert_awaited_once()
    gmail_draft_tool.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gateway_text,expected_status",
    [
        ("APPROVAL_REJECTED: reviewer declined send", "APPROVAL_REJECTED"),
        ([{"type": "text", "text": "APPROVAL_TIMEOUT: approval window expired"}], "APPROVAL_TIMEOUT"),
    ],
)
async def test_gravity_gmail_sender_approval_refusal_creates_draft_not_sent(gateway_text, expected_status):
    from outreach.senders import GravityGmailSender

    gmail_send_tool = AsyncMock()
    gmail_send_tool.ainvoke.return_value = gateway_text
    gmail_draft_tool = AsyncMock()
    gmail_draft_tool.ainvoke.return_value = {"successful": True, "data": {"id": "draft_456"}}

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    res = await sender.send(
        recipient_email="creator@example.in",
        subject="Collab",
        body="Body text here",
        approval_status=ApprovalStatus.APPROVED,
    )

    assert res.status == expected_status
    assert res.status != "SENT"
    gmail_draft_tool.ainvoke.assert_awaited_once()
    assert res.detail.get("draft_created") is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ambiguous_raw",
    [
        "",
        "   ",
        None,
        {},
        [],
        "NEEDS_RECONNECT",
        "queued for delivery",
        "unknown response",
        "maybe sent",
        {"status": "unknown"},
        {"status": "queued"},
        {"data": {}},
        {"successful": False, "error": "Rate limit"},
        [{"type": "text", "text": "ambiguous plain text"}],
    ],
)
async def test_gravity_gmail_sender_conservative_parsing_maps_ambiguous_to_failed(ambiguous_raw):
    from outreach.senders import GravityGmailSender

    gmail_send_tool = AsyncMock()
    gmail_send_tool.ainvoke.return_value = ambiguous_raw
    gmail_draft_tool = AsyncMock()

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    res = await sender.send(
        recipient_email="creator@example.in",
        subject="Collab",
        body="Body text here",
        approval_status=ApprovalStatus.APPROVED,
    )

    assert res.status == "FAILED"


@pytest.mark.asyncio
async def test_gravity_gmail_sender_tool_exception_maps_to_failed():
    from outreach.senders import GravityGmailSender

    gmail_send_tool = AsyncMock()
    gmail_send_tool.ainvoke.side_effect = RuntimeError("Gateway 502 Bad Gateway")
    gmail_draft_tool = AsyncMock()

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    res = await sender.send(
        recipient_email="creator@example.in",
        subject="Collab",
        body="Body text here",
        approval_status=ApprovalStatus.APPROVED,
    )

    assert res.status == "FAILED"
    assert "502" in res.message


@pytest.mark.asyncio
async def test_gravity_gmail_sender_and_agent_never_swallow_graph_bubble_up():
    from outreach.senders import GravityGmailSender

    gmail_send_tool = AsyncMock()
    gmail_send_tool.ainvoke.side_effect = GraphBubbleUp()
    gmail_draft_tool = AsyncMock()

    async def fake_loader():
        return {"gmail_send": gmail_send_tool, "gmail_draft": gmail_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    with pytest.raises(GraphBubbleUp):
        await sender.send(
            recipient_email="creator@example.in",
            subject="Collab",
            body="Body text here",
            approval_status=ApprovalStatus.APPROVED,
        )

    # Also verify ApprovalAndOutreachAgent propagates GraphBubbleUp
    c1 = _creator("c_bubble", "bubble", "bubble@example.in")
    d1 = _draft("d_bubble", c1.id, c1.email)
    agent = ApprovalAndOutreachAgent(email_sender=sender)
    with pytest.raises(GraphBubbleUp):
        await agent.run(
            OutreachInput(
                campaign_id="camp_bubble",
                drafts=[d1],
                creators=[c1],
                approval_actions=[ApprovalRecord(draft_id=d1.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
            )
        )


# ------------------------------------------------------------------------------
# Phase 3.3 & 3.4: Idempotency on resume, gravity.ask, unreachable sender
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_outreach_node_idempotent_on_resume_no_double_send(p3_repo):
    c1 = _creator("c_res_1", "resone", "resone@example.in")
    p3_repo.upsert_creator(c1)
    d1 = _draft("d_resume_1", c1.id, c1.email)

    send_spy = AsyncMock(return_value={"status": "SENT", "message": "ok", "detail": {"mode": "mock"}})
    fake_sender = SimpleNamespace(send=send_spy)
    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=p3_repo)

    out1 = await agent.run(
        OutreachInput(
            campaign_id="camp_resume",
            drafts=[d1],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=d1.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )
    out2 = await agent.run(
        OutreachInput(
            campaign_id="camp_resume",
            drafts=[d1],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=d1.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert send_spy.await_count == 1
    assert out1.sent_count == 1
    assert out2.sent_count == 1
    assert out2.batches[0].delivery_status == "SENT"


@pytest.mark.asyncio
async def test_workflow_outreach_node_idempotent_on_resume(p3_repo):
    send_spy = AsyncMock(return_value={"status": "SENT", "message": "ok", "detail": {"mode": "mock"}})
    fake_sender = SimpleNamespace(send=send_spy)

    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            return PersonalizationOutput(
                drafts=[_draft("wf_resume_draft_1", c0.id, "wf_resume@example.in")],
                total_drafted=1,
                validated_anchors_count=1,
            )

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=p3_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalization(repository=p3_repo),
        outreach_agent=agent,
        repository=p3_repo,
    )

    state_input = {
        "inputs": {
            "brand_name": "Resume Brand",
            "brand_description": "Testing outreach node idempotency across graph resume",
            "product_category": "Skincare",
            "target_niche": "Indian skincare & clean beauty",
            "approvals": [{"draft_id": "wf_resume_draft_1", "status": "APPROVED"}],
        }
    }

    res1 = await workflow.ainvoke(state_input)
    res2 = await workflow.ainvoke(state_input)

    assert send_spy.await_count == 1
    assert res1["result"]["stats"]["sent"] == 1
    assert res2["result"]["stats"]["sent"] == 1


@pytest.mark.asyncio
async def test_human_review_node_uses_gravity_ask_when_hosted(p3_repo, monkeypatch):
    import orchestrator.graph as graph_mod

    ask_mock = MagicMock(return_value="approve_all")
    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=ask_mock))

    send_spy = AsyncMock(return_value={"status": "SENT", "message": "ok", "detail": {"mode": "mock"}})
    fake_sender = SimpleNamespace(send=send_spy)

    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            return PersonalizationOutput(
                drafts=[_draft("ask_d1", c0.id, "ask@example.in")],
                total_drafted=1,
                validated_anchors_count=1,
            )

    agent = ApprovalAndOutreachAgent(email_sender=fake_sender, repository=p3_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalization(repository=p3_repo),
        outreach_agent=agent,
        repository=p3_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Ask Brand",
                "brand_description": "Testing gravity.ask human review node",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
            }
        }
    )

    ask_mock.assert_called_once()
    assert final_state["result"]["stats"]["sent"] == 1
    assert send_spy.await_count == 1


@pytest.mark.asyncio
async def test_rejected_and_pending_drafts_unreachable_by_sender(p3_repo):
    c1 = _creator("c_u1", "u1", "u1@example.in")
    c2 = _creator("c_u2", "u2", "u2@example.in")
    c3 = _creator("c_u3", "u3", None)
    for c in (c1, c2, c3):
        p3_repo.upsert_creator(c)

    d1 = _draft("d_u1", c1.id, c1.email)
    d2 = _draft("d_u2", c2.id, c2.email)
    d3 = _draft("d_u3", c3.id, None)

    send_spy = AsyncMock()
    agent = ApprovalAndOutreachAgent(email_sender=SimpleNamespace(send=send_spy), repository=p3_repo)

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_unreach",
            drafts=[d1, d2, d3],
            creators=[c1, c2, c3],
            approval_actions=[
                ApprovalRecord(draft_id=d1.draft_id, creator_id=c1.id, status=ApprovalStatus.PENDING),
                ApprovalRecord(draft_id=d2.draft_id, creator_id=c2.id, status=ApprovalStatus.REJECTED),
                ApprovalRecord(draft_id=d3.draft_id, creator_id=c3.id, status=ApprovalStatus.APPROVED),
            ],
        )
    )

    send_spy.assert_not_awaited()
    assert out.pending_count == 1
    assert out.rejected_count == 1
    assert out.manual_dm_count == 1


# ------------------------------------------------------------------------------
# Phase 3.5: ContactMemory interface for duplicate prevention
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_contact_memory_blocks_duplicates_and_records_only_on_sent(p3_repo):
    c_dup = _creator("c_mem_dup", "memdup", "dup@example.in")
    c_fail = _creator("c_mem_fail", "memfail", "fail@example.in")
    c_ok = _creator("c_mem_ok", "memok", "ok@example.in")
    for c in (c_dup, c_fail, c_ok):
        p3_repo.upsert_creator(c)

    class FakeMemory:
        def __init__(self):
            self.contacted = {("youtube", "c_mem_dup")}
            self.recorded = []

        def is_contacted(self, platform: str, platform_id: str) -> bool:
            return (platform, platform_id) in self.contacted

        def mark_contacted(self, platform: str, platform_id: str, metadata: dict) -> None:
            self.contacted.add((platform, platform_id))
            self.recorded.append((platform, platform_id))

    class SelectiveSender:
        async def send(self, recipient_email, subject, body, approval_status):
            if "fail@" in recipient_email:
                return {"status": "FAILED", "message": "rejected", "detail": {"mode": "gravity"}}
            return {"status": "SENT", "message": "sent", "detail": {"mode": "gravity"}}

    mem = FakeMemory()
    agent = ApprovalAndOutreachAgent(
        email_sender=SelectiveSender(),
        repository=p3_repo,
        contact_memory=mem,
    )

    drafts = [
        _draft("d_m_dup", c_dup.id, c_dup.email),
        _draft("d_m_fail", c_fail.id, c_fail.email),
        _draft("d_m_ok", c_ok.id, c_ok.email),
    ]
    approvals = [
        ApprovalRecord(draft_id=d.draft_id, creator_id=d.creator_id, status=ApprovalStatus.APPROVED)
        for d in drafts
    ]

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_mem",
            drafts=drafts,
            creators=[c_dup, c_fail, c_ok],
            approval_actions=approvals,
        )
    )

    assert [b.delivery_status for b in out.batches] == ["SKIPPED_DUPLICATE", "FAILED", "SENT"]
    assert mem.recorded == [("youtube", "c_mem_ok")]
