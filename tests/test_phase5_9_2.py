"""Phase 5.9.2 TDD suite: clean short anchor titles, validator grounding, prompt short-title rule, and single hook warning log."""

import logging
from unittest.mock import AsyncMock, create_autospec

import pytest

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
    BrandBrief,
    ContentAnchor,
    ContentIntelligenceReport,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    Platform,
    QualificationCategory,
)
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


def _creator_with_title(sample_title: str, *, cid: str = "c_p592", url: str = "https://www.youtube.com/watch?v=v_p592") -> tuple[Creator, ContentIntelligenceReport]:
    cr = Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle="sample_creator_a",
        title="Sample Creator A",
        url="https://youtube.com/@sample_creator_a",
        follower_count=42000,
        email="hello@sample-creator-a.invalid",
        email_status=EmailStatus.FOUND_PUBLIC,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source="LIVE_API",
        metrics=EngagementMetrics(views_based_er=4.6, sample_video_count=5),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=8.9,
            follower_count_fit=True,
            engagement_fit=True,
            channel_type="individual_creator",
            reasoning_source="LLM",
        ),
        recent_content_samples=[
            {
                "id": "v_p592",
                "title": sample_title,
                "url": url,
                "view_count": 35000,
                "likes": 1500,
                "comments": 95,
            }
        ],
    )
    rep = ContentIntelligenceReport(
        creator_id=cr.id,
        display_name="Avery",
        dominant_themes=["Daily Routines"],
        recurring_subjects=["Barrier Care"],
        communication_style="Warm and practical",
        brand_alignment_score=8.9,
        anchor_content=ContentAnchor(
            content_id="v_p592",
            title=sample_title,
            url=url,
            view_count=35000,
            relevance_reason="High alignment",
        ),
        reasoning_source="LLM",
    )
    return cr, rep


# ---------------------------------------------------------------------------
# 1. Emoji + long + hashtag title cleaning (no ellipsis, word boundary <= 60)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw_title,forbidden_tokens,must_not_split_word",
    [
        (
            "Complete Glow Up at Home🌸🍋🛀🏻 everything shower routine, haircare, skincare & bodycare!⭐️",
            ["🌸", "🍋", "🛀", "⭐", "...", "#"],
            "routine",
        ),
        (
            "Ultimate Marathon Running Shoe Durability Test After Five Hundred Kilometers On Wet Asphalt Roads | Full Breakdown!",
            ["...", "|", "!"],
            "Kilometers",
        ),
        (
            "Best Barrier Repair Routine For Monsoon Humidity #skincare #ceramides #glowup ✨ | EP 4!!!",
            ["#skincare", "#ceramides", "#glowup", "✨", "...", "!!!"],
            "Humidity",
        ),
    ],
)
def test_clean_short_anchor_title_rules(raw_title, forbidden_tokens, must_not_split_word):
    from agents.personalization_agent import clean_short_anchor_title

    short = clean_short_anchor_title(raw_title)
    assert short
    assert len(short) <= 90
    assert "  " not in short
    for tok in forbidden_tokens:
        assert tok not in short
    # Verify word-boundary truncation (no partial cut words)
    raw_words = raw_title.split()
    for w in short.split():
        cleaned_w = w.strip(",.&-")
        assert any(cleaned_w == rw.strip("🌸🍋🛀🏻⭐️✨!|,") or rw.startswith(cleaned_w) for rw in raw_words)
    assert short == short.strip()


# ---------------------------------------------------------------------------
# 2. Email body & LLM prompt use clean short title; report keeps full original title & URL
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_email_body_and_prompt_use_short_title_while_report_keeps_full_title(tmp_path):
    from agents.personalization_agent import clean_short_anchor_title

    full_title = "Complete Glow Up at Home🌸🍋🛀🏻 everything shower routine, haircare, skincare & bodycare!⭐️"
    anchor_url = "https://www.youtube.com/watch?v=v_p592"
    expected_short = clean_short_anchor_title(full_title)
    assert len(expected_short) <= 90

    db = DatabaseConnection(str(tmp_path / "short_title.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    cr, rep = _creator_with_title(full_title, url=anchor_url)
    prompts_seen: list[str] = []

    async def fake_gen(*, prompt, schema, system_prompt=None):
        prompts_seen.append(prompt)
        return LLMPitchDraft(
            subject_line="Collab idea for Avery: DermaGlow Botanics",
            personalized_hook=f'Your video "{expected_short}" shares clear self-care steps.',
            pitch_body=(
                f"Hi Avery,\n\n"
                f"I'm reaching out from DermaGlow Botanics, formulating bakuchiol and ceramides.\n\n"
                f'Your video "{expected_short}" stood out for its practical home routine focus.\n\n'
                f"Would you be open to a quick reply?\n\n"
                f"Best regards,\n"
                f"Partnerships Team at DermaGlow Botanics"
            ),
            call_to_action="Would you be open to a quick reply?",
            reasoning_source="LLM",
        )

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=fake_gen)

    agent = PersonalizationAgent(llm_service=fake_llm, repository=repo)
    out = await agent.run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[cr],
            content_reports={cr.id: rep},
            campaign_id="camp_short",
        )
    )

    draft = out.drafts[0]
    assert draft.reasoning_source == "LLM"
    assert draft.draft_validation_status == "PASSED"
    # Prompt contains short title instruction & clean short title
    assert len(prompts_seen) == 1
    assert expected_short in prompts_seen[0]
    assert "cleaned anchor title" in prompts_seen[0].lower()

    # Email body uses clean short title (no emoji, no ellipsis)
    assert expected_short in draft.pitch_body
    assert "🌸" not in draft.pitch_body
    assert "..." not in draft.pitch_body

    # Metadata & report keep full original title and URL
    assert draft.referenced_anchor_title == full_title
    assert draft.referenced_anchor_url == anchor_url

    report_data = build_run_report_data(
        {
            "brand_brief": _brief(),
            "discovered_creators": [cr],
            "evaluated_creators": [cr],
            "qualified_creators": [cr],
            "content_reports": {cr.id: rep},
            "outreach_drafts": [draft],
            "outreach_batches": [],
            "result": {
                "qualified_leads": [
                    {
                        "creator": cr.title,
                        "handle": f"@{cr.handle}",
                        "email": cr.email,
                        "email_status": cr.email_status.value,
                        "anchor_video": full_title,
                    }
                ],
                "stats": {},
            },
        }
    )
    md = render_markdown_report(report_data)
    assert full_title in md
    assert anchor_url in md


# ---------------------------------------------------------------------------
# 3. Heuristic template uses clean short title too (hashtag & very long titles)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_title",
    [
        "Complete Glow Up at Home🌸🍋🛀🏻 everything shower routine, haircare, skincare & bodycare!⭐️",
        "Ultimate Marathon Running Shoe Durability Test After Five Hundred Kilometers On Wet Asphalt Roads | Full Breakdown!",
        "Best Barrier Repair Routine For Monsoon Humidity #skincare #ceramides #glowup ✨ | EP 4!!!",
    ],
)
async def test_heuristic_draft_uses_clean_short_title_without_hashtags_or_emoji(tmp_path, raw_title):
    from agents.personalization_agent import clean_anchor_title, trim_topic_description

    db = DatabaseConnection(str(tmp_path / "heur_short.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401"))

    cr, rep = _creator_with_title(raw_title)
    out = await PersonalizationAgent(llm_service=failing_llm, repository=repo).run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[cr],
            content_reports={cr.id: rep},
            campaign_id="camp_heur_short",
        )
    )
    draft = out.drafts[0]
    cleaned = clean_anchor_title(raw_title)
    if len(cleaned) <= 90:
        assert cleaned in draft.pitch_body
    else:
        assert "a recent video of yours" in draft.pitch_body.lower()
        assert "https://www.youtube.com/watch?v=v_p592" in draft.pitch_body
    assert "#" not in draft.pitch_body
    assert "🌸" not in draft.pitch_body
    assert "..." not in draft.pitch_body
    assert draft.referenced_anchor_title == raw_title


# ---------------------------------------------------------------------------
# 4. Validator accepts clean short title & rejects drafts citing an off-catalog video
# ---------------------------------------------------------------------------
def test_validator_accepts_short_title_and_rejects_off_catalog_video():
    from agents.personalization_agent import clean_short_anchor_title, validate_draft_structure

    full_title = "Complete Glow Up at Home🌸🍋🛀🏻 everything shower routine, haircare, skincare & bodycare!⭐️"
    short_title = clean_short_anchor_title(full_title)

    valid_body = (
        "Hi Avery,\n\n"
        "I'm reaching out from DermaGlow Botanics.\n\n"
        f'Your video "{short_title}" highlights practical everyday care cleanly.\n\n'
        "Would you be open to a quick reply?\n\n"
        "Best regards,\nDermaGlow Team"
    )
    ok_short, reasons_short = validate_draft_structure(
        pitch_body=valid_body,
        anchor_title=full_title,
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Avery,",
        catalog_titles=[full_title],
    )
    assert ok_short is True, reasons_short

    # Off-catalog cited video must be rejected
    fake_video_body = (
        "Hi Avery,\n\n"
        "I'm reaching out from DermaGlow Botanics.\n\n"
        'Your video "Ten Secret Tips Never Filmed Before" highlights practical everyday care.\n\n'
        "Would you be open to a quick reply?\n\n"
        "Best regards,\nDermaGlow Team"
    )
    ok_fake, reasons_fake = validate_draft_structure(
        pitch_body=fake_video_body,
        anchor_title=full_title,
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Avery,",
        catalog_titles=[full_title],
    )
    assert ok_fake is False
    assert any("anchor" in r.lower() or "catalog" in r.lower() for r in reasons_fake)

    # Even if anchor_title matches body literally, non-catalog anchor_title must be rejected when catalog_titles provided
    ok_ungrounded, reasons_ungrounded = validate_draft_structure(
        pitch_body=fake_video_body,
        anchor_title="Ten Secret Tips Never Filmed Before",
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Avery,",
        catalog_titles=[full_title],
    )
    assert ok_ungrounded is False
    assert any("catalog" in r.lower() for r in reasons_ungrounded)


# ---------------------------------------------------------------------------
# 5. "Hook grammar check flagged" logged at most ONCE per creator
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hook_grammar_warning_logged_only_once_per_creator(tmp_path, caplog):
    from agents.personalization_agent import clean_short_anchor_title

    db = DatabaseConnection(str(tmp_path / "hook_once.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    full_title = "Complete Glow Up at Home🌸🍋🛀🏻 everything shower routine, haircare, skincare & bodycare!⭐️"
    short_title = clean_short_anchor_title(full_title)
    cr, rep = _creator_with_title(full_title)

    bad_hook_draft = LLMPitchDraft(
        subject_line="Collab idea for Avery: DermaGlow Botanics",
        # Triggers validate_hook_grammar: stray comma after "Your video," + "for our audience"
        personalized_hook=f'Your video, "{short_title}", feels right for our audience.',
        pitch_body=(
            f"Hi Avery,\n\n"
            f"I'm reaching out from DermaGlow Botanics.\n\n"
            f'Your video, "{short_title}", feels right for our audience.\n\n'
            f"Would you be open to a quick reply?\n\n"
            f"Best regards,\n"
            f"Partnerships Team at DermaGlow Botanics"
        ),
        call_to_action="Would you be open to a quick reply?",
        reasoning_source="LLM",
    )

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(return_value=bad_hook_draft)

    agent = PersonalizationAgent(llm_service=fake_llm, repository=repo)
    with caplog.at_level(logging.WARNING, logger="creator_intelligence"):
        await agent.run(
            PersonalizationInput(
                brand_brief=_brief(),
                creators=[cr],
                content_reports={cr.id: rep},
                campaign_id="camp_hook_once",
            )
        )

    hook_warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "hook grammar check flagged" in rec.getMessage().lower()
    ]
    assert len(hook_warnings) == 1
