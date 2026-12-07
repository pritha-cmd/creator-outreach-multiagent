"""Phase 5.9.3 TDD suite: gateway decline vs failure, fallback draft addressing, masked raw excerpts & strict message-id success, and 90-char/URL anchor title rules."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest

from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import (
    LLMPitchDraft,
    PersonalizationAgent,
    PersonalizationInput,
)
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    ContentAnchor,
    ContentIntelligenceReport,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import GravityGmailSender, parse_gmail_send_result
from services.llm_service import LLMService
from utils.reporting import build_run_report_data, render_markdown_report


def _brief() -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
    )


def _creator(
    cid: str = "c_p593",
    email: str | None = "creator@realdomain.in",
    data_source: str = "LIVE_API",
    sample_title: str = "Complete Glow Up at Home",
    sample_url: str = "https://www.youtube.com/watch?v=v_p593",
) -> tuple[Creator, ContentIntelligenceReport]:
    cr = Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle=f"h_{cid}",
        title=f"Creator {cid}",
        url=f"https://youtube.com/@h_{cid}",
        follower_count=45000,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source=data_source,
        metrics=EngagementMetrics(views_based_er=4.5, sample_video_count=5),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=8.7,
            follower_count_fit=True,
            engagement_fit=True,
            channel_type="individual_creator",
            reasoning_source="LLM",
        ),
        recent_content_samples=[
            {
                "id": "v_p593",
                "title": sample_title,
                "url": sample_url,
                "view_count": 38000,
                "likes": 1600,
                "comments": 90,
            }
        ],
    )
    rep = ContentIntelligenceReport(
        creator_id=cr.id,
        display_name="Priya",
        dominant_themes=["Daily Skincare"],
        recurring_subjects=["Barrier Care"],
        communication_style="Practical and informative",
        brand_alignment_score=8.7,
        anchor_content=ContentAnchor(
            content_id="v_p593",
            title=sample_title,
            url=sample_url,
            view_count=38000,
            relevance_reason="Strong fit",
        ),
        reasoning_source="LLM",
    )
    return cr, rep


def _draft(draft_id: str, creator_id: str, email: str | None, name: str = "Creator") -> PersonalizedOutreachDraft:
    return PersonalizedOutreachDraft(
        draft_id=draft_id,
        creator_id=creator_id,
        recipient_name=name,
        recipient_email=email,
        subject_line=f"Collab idea for {name}",
        pitch_body=f"Hi {name},\n\nGreat video.\n\nOpen to a quick reply?\n\nBest regards,\nDermaGlow Botanics",
        personalized_hook="Great video breakdown.",
        referenced_anchor_title="Complete Glow Up at Home",
        referenced_anchor_url="https://www.youtube.com/watch?v=v_p593",
        call_to_action="Open to a quick reply?",
    )


# ---------------------------------------------------------------------------
# Item 1: Gateway decline / timeout not counted in failed; Next Actions updated
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gateway_decline_timeout_error_and_success_counts_and_next_actions(tmp_path):
    db = DatabaseConnection(str(tmp_path / "gw_outcomes.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    creators = []
    drafts = []
    approvals = []
    for i in range(4):
        c, _ = _creator(cid=f"c_{i}", email=f"creator{i}@example.org")
        repo.upsert_creator(c)
        creators.append(c)
        d = _draft(f"d_{i}", c.id, c.email, name=c.title)
        drafts.append(d)
        approvals.append(ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED))

    send_responses = [
        "APPROVAL_REJECTED: 'gmail.send' was not approved, so it did not run",
        [{"type": "text", "text": "APPROVAL_TIMEOUT: approval window expired"}],
        {"successful": False, "error": "Gateway 500 internal error"},
        json.dumps({"successful": True, "data": {"id": "msg_ok_4", "labelIds": ["SENT"]}}),
    ]
    draft_responses = [
        json.dumps({"successful": True, "data": {"id": "dr_0"}}),
        json.dumps({"successful": True, "data": {"id": "dr_1"}}),
    ]
    send_idx = 0
    draft_idx = 0

    async def fake_send(_payload):
        nonlocal send_idx
        resp = send_responses[send_idx]
        send_idx += 1
        return resp

    async def fake_draft(_payload):
        nonlocal draft_idx
        resp = draft_responses[draft_idx]
        draft_idx += 1
        return resp

    fake_send_tool = SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_send))
    fake_draft_tool = SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_draft))

    async def fake_loader():
        return {"gmail_send": fake_send_tool, "gmail_draft": fake_draft_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=repo)

    out = await agent.run(
        OutreachInput(
            campaign_id="camp_gw_outcomes",
            drafts=drafts,
            creators=creators,
            approval_actions=approvals,
            allow_real_outreach="yes-send-to-creators",
        )
    )

    assert out.sent_count == 1
    assert out.gateway_not_approved == 2
    assert out.drafts_saved_in_gmail == 2
    assert out.failed_count == 1

    by_id = {b.draft_id: b for b in out.batches}
    assert by_id["d_0"].delivery_status == "NOT_APPROVED_AT_GATEWAY"
    assert "draft saved in gmail" in by_id["d_0"].delivery_note.lower()
    assert by_id["d_1"].delivery_status == "APPROVAL_TIMEOUT"
    assert "draft saved in gmail" in by_id["d_1"].delivery_note.lower()
    assert by_id["d_2"].delivery_status == "FAILED"
    assert by_id["d_3"].delivery_status == "SENT"

    # Verify Next Actions wording via build_run_report_data / render_markdown_report
    md = render_markdown_report(
        build_run_report_data(
            {
                "brand_brief": _brief(),
                "discovered_creators": creators,
                "evaluated_creators": creators,
                "qualified_creators": creators,
                "outreach_drafts": drafts,
                "outreach_batches": [b.model_dump(mode="json") for b in out.batches],
                "result": {
                    "stats": {
                        "pending": out.pending_count,
                        "gateway_not_approved": out.gateway_not_approved,
                        "drafts_saved_in_gmail": out.drafts_saved_in_gmail,
                    }
                },
            }
        )
    )
    assert "2 draft(s) were not approved at the gateway; a Gmail draft was saved for each" in md


# ---------------------------------------------------------------------------
# Item 2: Fallback draft addressing in test-recipient mode (0/1/3) vs live mode
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("num_drafts", [0, 1, 3])
async def test_fallback_draft_addressed_only_to_test_recipient_no_original_email_leak(tmp_path, num_drafts):
    db = DatabaseConnection(str(tmp_path / f"fb_test_{num_drafts}.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    send_calls: list[dict] = []
    draft_calls: list[dict] = []

    async def fake_send(payload: dict):
        send_calls.append(dict(payload))
        return "APPROVAL_REJECTED: user declined send"

    async def fake_draft(payload: dict):
        draft_calls.append(dict(payload))
        return json.dumps({"successful": True, "data": {"id": f"dr_{len(draft_calls)}"}})

    async def fake_loader():
        return {
            "gmail_send": SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_send)),
            "gmail_draft": SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_draft)),
        }

    sender = GravityGmailSender(tools_loader=fake_loader)
    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=repo)

    creators = []
    drafts = []
    approvals = []
    secret_emails = []
    for i in range(num_drafts):
        em = f"hidden_creator_{i}@privatesecret{i}.org"
        secret_emails.append(em)
        c, _ = _creator(cid=f"fb_{i}", email=em)
        repo.upsert_creator(c)
        creators.append(c)
        d = _draft(f"dfb_{i}", c.id, em, name=c.title)
        drafts.append(d)
        approvals.append(ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED))

    tester = "tester@mycompany.org"
    out = await agent.run(
        OutreachInput(
            campaign_id=f"camp_fb_{num_drafts}",
            drafts=drafts,
            creators=creators,
            approval_actions=approvals,
            test_recipient_email=tester,
        )
    )

    assert len(send_calls) == num_drafts
    assert len(draft_calls) == num_drafts
    assert out.gateway_not_approved == num_drafts
    assert out.drafts_saved_in_gmail == num_drafts
    assert out.failed_count == 0
    assert out.sent_count == 0
    for idx in range(num_drafts):
        dp = draft_calls[idx]
        assert dp["recipient_email"] == tester
        assert dp["subject"].startswith("[TEST - would go to ")
        assert "[TEST MODE |" in dp["body"]
        assert "no creator was contacted" in dp["body"].lower()
        for raw_em in secret_emails:
            assert raw_em not in json.dumps(send_calls[idx])
            assert raw_em not in json.dumps(dp)


@pytest.mark.asyncio
async def test_fallback_draft_in_live_mode_targets_creator_public_email_never_sent(tmp_path):
    db = DatabaseConnection(str(tmp_path / "fb_live.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    draft_calls: list[dict] = []

    async def fake_draft(payload: dict):
        draft_calls.append(dict(payload))
        return json.dumps({"successful": True, "data": {"id": "dr_live_1"}})

    async def fake_loader():
        return {
            "gmail_send": SimpleNamespace(ainvoke=AsyncMock(return_value="APPROVAL_REJECTED: declined")),
            "gmail_draft": SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_draft)),
        }

    sender = GravityGmailSender(tools_loader=fake_loader)
    c, _ = _creator(cid="clive", email="public@creator.in", data_source="LIVE_API")
    repo.upsert_creator(c)
    d = _draft("dlive", c.id, c.email, name=c.title)

    out = await ApprovalAndOutreachAgent(email_sender=sender, repository=repo).run(
        OutreachInput(
            campaign_id="camp_fb_live",
            drafts=[d],
            creators=[c],
            approval_actions=[ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED)],
            test_recipient_email=None,
            allow_real_outreach="yes-send-to-creators",
        )
    )

    assert len(draft_calls) == 1
    assert draft_calls[0]["recipient_email"] == "public@creator.in"
    assert out.sent_count == 0
    assert out.gateway_not_approved == 1
    assert out.drafts_saved_in_gmail == 1
    assert not repo.is_creator_contacted("youtube", c.platform_id)


# ---------------------------------------------------------------------------
# Item 3: Masked gateway_result_excerpt (max 500 chars) + message-id requirement
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gateway_result_excerpt_masked_capped_and_shown_in_reports(tmp_path):
    db = DatabaseConnection(str(tmp_path / "excerpt.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    long_padding = "x" * 700
    raw_send = f"APPROVAL_REJECTED for secret@creator.org with token Bearer tok_secret_abc123 {long_padding}"
    raw_draft = json.dumps({"successful": True, "data": {"id": "draft_99", "email": "secret@creator.org"}})

    async def fake_loader():
        return {
            "gmail_send": SimpleNamespace(ainvoke=AsyncMock(return_value=raw_send)),
            "gmail_draft": SimpleNamespace(ainvoke=AsyncMock(return_value=raw_draft)),
        }

    sender = GravityGmailSender(tools_loader=fake_loader)
    c, _ = _creator(cid="c_ex", email="secret@creator.org")
    repo.upsert_creator(c)
    d = _draft("d_ex", c.id, c.email, name=c.title)

    out = await ApprovalAndOutreachAgent(email_sender=sender, repository=repo).run(
        OutreachInput(
            campaign_id="camp_ex",
            drafts=[d],
            creators=[c],
            approval_actions=[ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED)],
            allow_real_outreach="yes-send-to-creators",
        )
    )

    excerpt = out.batches[0].gateway_result_excerpt
    assert excerpt is not None
    assert len(excerpt) <= 500
    assert "secret@creator.org" not in excerpt
    assert "tok_secret_abc123" not in excerpt

    rep = build_run_report_data(
        {
            "brand_brief": _brief(),
            "discovered_creators": [c],
            "evaluated_creators": [c],
            "qualified_creators": [c],
            "outreach_drafts": [d],
            "outreach_batches": [b.model_dump(mode="json") for b in out.batches],
            "result": {"stats": {"gateway_not_approved": 1, "drafts_saved_in_gmail": 1}},
        }
    )
    assert rep["drafts"][0]["gateway_result_excerpt"] == excerpt
    md = render_markdown_report(rep)
    assert excerpt[:80] in md


def test_parser_requires_message_id_and_rejects_idless_success():
    with_id = json.dumps({"successful": True, "data": {"id": "18c4a9b2f10e4401", "labelIds": ["SENT"]}})
    status_ok, _, _ = parse_gmail_send_result(with_id)
    assert status_ok == "SENT"

    for ambiguous_success in (
        json.dumps({"successful": True, "data": {"status": "sent"}}),
        json.dumps({"ok": True}),
        json.dumps({"status": "delivered", "data": {"queued": True}}),
    ):
        status_bad, _, _ = parse_gmail_send_result(ambiguous_success)
        assert status_bad == "FAILED"


# ---------------------------------------------------------------------------
# Item 4: Anchor title 90-char rule, plain topic + URL line >90, delimiter balance
# ---------------------------------------------------------------------------
def test_anchor_cleaning_62_char_parens_emoji_hashtags_and_balanced_delimiters():
    from agents.personalization_agent import clean_anchor_title, has_balanced_delimiters, validate_draft_structure

    # 62-char title ending with closing parenthesis must remain complete (no 60-char cut!)
    title_62 = "Complete Monsoon Barrier Repair Routine For Oily Skin (Part 1)"
    assert 60 < len(title_62) <= 90
    cleaned_62 = clean_anchor_title(title_62)
    assert cleaned_62 == title_62
    assert cleaned_62.endswith(")")
    assert has_balanced_delimiters(cleaned_62) == []

    # Emoji + hashtags stripped cleanly
    title_emoji_hash = "Complete Glow Up at Home🌸🍋🛀🏻 #skincare #glowup | Routine!⭐️"
    cleaned_eh = clean_anchor_title(title_emoji_hash)
    assert "🌸" not in cleaned_eh
    assert "#" not in cleaned_eh
    assert len(cleaned_eh) <= 90

    # Complete cleaned 62-char title accepted by validator
    ok_62, r_62 = validate_draft_structure(
        pitch_body=(
            "Hi Priya,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            f'Your video "{cleaned_62}" explains hydration steps clearly.\n\n'
            "Would you be open to a quick reply?\n\n"
            "Best regards,\nDermaGlow Botanics"
        ),
        anchor_title=title_62,
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Priya,",
        catalog_titles=[title_62],
        anchor_url="https://www.youtube.com/watch?v=v_62",
        catalog_urls=["https://www.youtube.com/watch?v=v_62"],
    )
    assert ok_62 is True, r_62

    # Unbalanced bracket rejected
    ok_unbal, r_unbal = validate_draft_structure(
        pitch_body=(
            "Hi Priya,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            f'Your video "{cleaned_62}" covers this well [with extra note.\n\n'
            "Would you be open to a quick reply?\n\n"
            "Best regards,\nDermaGlow Botanics"
        ),
        anchor_title=title_62,
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Priya,",
        catalog_titles=[title_62],
        anchor_url="https://www.youtube.com/watch?v=v_62",
        catalog_urls=["https://www.youtube.com/watch?v=v_62"],
    )
    assert ok_unbal is False
    assert any("unbalanced" in r.lower() for r in r_unbal)


@pytest.mark.asyncio
async def test_120_char_title_uses_url_form_and_invented_url_is_rejected(tmp_path):
    from agents.personalization_agent import validate_draft_structure

    title_120 = (
        "Complete Dermatologist Approved Morning And Evening Routine For Sensitive Combination Skin In Humid Weather Conditions Ep 12"
    )
    assert len(title_120) > 90
    real_url = "https://www.youtube.com/watch?v=v_long_120"
    invented_url = "https://www.youtube.com/watch?v=INVENTED_999"

    # Validator rejects invented URL even if complete title wasn't quoted
    ok_inv, r_inv = validate_draft_structure(
        pitch_body=(
            "Hi Priya,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            "Your recent video on morning and evening routines for sensitive skin stood out cleanly.\n"
            f"{invented_url}\n\n"
            "Would you be open to a quick reply?\n\n"
            "Best regards,\nDermaGlow Botanics"
        ),
        anchor_title=title_120,
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Priya,",
        catalog_titles=[title_120],
        anchor_url=real_url,
        catalog_urls=[real_url],
    )
    assert ok_inv is False
    assert any("url" in r.lower() for r in r_inv)

    # End-to-end heuristic + fake LLM with >90-char title
    db = DatabaseConnection(str(tmp_path / "url_120.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    cr, rep = _creator(sample_title=title_120, sample_url=real_url)

    prompts_seen: list[str] = []

    async def fake_gen(*, prompt, schema, system_prompt=None):
        prompts_seen.append(prompt)
        return LLMPitchDraft(
            subject_line="Collab idea for Priya: DermaGlow Botanics",
            personalized_hook="Your recent video on morning and evening routines for sensitive skin stood out for its clarity.",
            pitch_body=(
                "Hi Priya,\n\n"
                "I'm reaching out from DermaGlow Botanics, formulating clean bakuchiol and ceramide skincare.\n\n"
                "Your recent video on morning and evening routines for sensitive skin stood out for its practical clarity.\n"
                f"{real_url}\n\n"
                "Would you be open to a quick reply?\n\n"
                "Best regards,\nDermaGlow Botanics"
            ),
            call_to_action="Would you be open to a quick reply?",
            reasoning_source="LLM",
        )

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=fake_gen)

    out = await PersonalizationAgent(llm_service=fake_llm, repository=repo).run(
        PersonalizationInput(brand_brief=_brief(), creators=[cr], content_reports={cr.id: rep}, campaign_id="camp_120")
    )
    draft = out.drafts[0]
    assert draft.draft_validation_status == "PASSED"
    assert "use url" in prompts_seen[0].lower()
    assert real_url in draft.pitch_body
    # No shortened quoted title
    assert f'"{title_120[:40]}' not in draft.pitch_body
    # Metadata preserves full 120-char title
    assert draft.referenced_anchor_title == title_120
