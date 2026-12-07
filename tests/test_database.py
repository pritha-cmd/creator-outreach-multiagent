"""Unit tests for SQLite database connection, migrations, and repository operations."""

import os
import tempfile
from datetime import datetime, timezone
import pytest

from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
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
from utils.logging import ExecutionStep


@pytest.fixture
def temp_repo():
    """Create a repository backed by a fresh temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name

    db_conn = DatabaseConnection(db_path=db_path)
    init_database(db_conn)
    repo = CreatorRepository(db_conn=db_conn)
    yield repo

    # Cleanup temporary file
    if os.path.exists(db_path):
        os.remove(db_path)


def test_upsert_and_deduplicate_creator(temp_repo):
    creator1 = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_TEST_123",
        handle="glow_daily",
        title="Glow Daily with Ananya",
        url="https://youtube.com/@glow_daily",
        follower_count=35000,
        email="collab@glowdaily.in",
        email_status=EmailStatus.FOUND_PUBLIC,
    )
    # First insert
    id1 = temp_repo.upsert_creator(creator1)
    assert id1 is not None

    fetched1 = temp_repo.get_creator_by_platform_id("youtube", "UC_TEST_123")
    assert fetched1 is not None
    assert fetched1.title == "Glow Daily with Ananya"
    assert fetched1.follower_count == 35000

    # Second upsert with updated followers and handle
    creator2 = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_TEST_123",  # Same composite ID
        handle="glow_daily_official",
        title="Glow Daily with Ananya (Official)",
        url="https://youtube.com/@glow_daily",
        follower_count=42000,
        email="collab@glowdaily.in",
        email_status=EmailStatus.FOUND_PUBLIC,
    )
    id2 = temp_repo.upsert_creator(creator2)
    assert id1 == id2  # Must preserve stable primary key!

    fetched2 = temp_repo.get_creator_by_platform_id("youtube", "UC_TEST_123")
    assert fetched2.follower_count == 42000
    assert fetched2.handle == "glow_daily_official"

    # Confirm only 1 creator exists in table
    all_creators = temp_repo.list_creators()
    assert len(all_creators) == 1


def test_save_evaluation_and_status_transition(temp_repo):
    creator = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_EVAL_TEST",
        handle="skin_geek",
        title="Skin Geek",
        url="https://youtube.com/@skin_geek",
        follower_count=50000,
    )
    c_id = temp_repo.upsert_creator(creator)

    evaluation = EvaluationResult(
        classification=QualificationCategory.PASS,
        niche_relevance_score=9.0,
        follower_count_fit=True,
        engagement_fit=True,
        rejection_reasons=[],
        evidence_summary="Strong match for skincare.",
    )
    eval_id = temp_repo.save_evaluation(c_id, evaluation)
    assert eval_id is not None

    # Verify status transitioned to QUALIFIED
    updated_creator = temp_repo.get_creator_by_id(c_id)
    assert updated_creator.outreach_status == OutreachStatus.QUALIFIED


def test_save_content_intelligence(temp_repo):
    creator = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_INTEL_TEST",
        handle="beauty_hub",
        title="Beauty Hub",
        url="https://youtube.com/@beauty_hub",
        follower_count=60000,
    )
    c_id = temp_repo.upsert_creator(creator)

    report = ContentIntelligenceReport(
        creator_id=c_id,
        dominant_themes=["barrier repair", "ayurvedic skincare", "sunscreen reviews"],
        recurring_subjects=["Minimalist", "The Derma Co", "Dot & Key"],
        communication_style="Educational and thorough ingredient reviews",
        brand_alignment_score=8.8,
        brand_safety_flag=False,
        anchor_content=ContentAnchor(
            content_id="vid_101",
            title="Ceramides vs Peptides for Sensitive Skin",
            url="https://youtube.com/watch?v=vid_101",
            view_count=85000,
            relevance_reason="Deep focus on barrier repair matches brand serum line.",
        ),
    )
    intel_id = temp_repo.save_content_intelligence(report)
    assert intel_id is not None


def test_campaign_and_outreach_lifecycle(temp_repo):
    # 1. Create campaign
    brief = BrandBrief(
        brand_name="Aura Botanica",
        brand_description="Clean organic haircare and skincare formulated with rosemary and rice water",
        product_category="Haircare",
        target_niche="Indian organic haircare",
        min_followers=10000,
        max_followers=80000,
    )
    campaign_id = temp_repo.create_campaign(brief)
    assert campaign_id is not None

    # 2. Add creator
    creator = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_HAIR_101",
        handle="haircare_with_meera",
        title="Meera Hair Journeys",
        url="https://youtube.com/@haircare_with_meera",
        follower_count=25000,
        email="meera@agency.in",
        email_status=EmailStatus.FOUND_PUBLIC,
    )
    c_id = temp_repo.upsert_creator(creator)

    # 3. Save draft
    draft = PersonalizedOutreachDraft(
        draft_id="draft-hair-01",
        creator_id=c_id,
        recipient_name="Meera",
        recipient_email="meera@agency.in",
        subject_line="Loved your rosemary water results + Aura Botanica collab",
        pitch_body="Hi Meera, saw your 60-day rosemary oil journey and loved the honest progress tracking...",
        personalized_hook="Your 60-day rosemary oil results video",
        referenced_anchor_title="Does Rosemary Oil Actually Stop Hair Fall? My 60 Day Results",
        referenced_anchor_url="https://youtube.com/watch?v=rosemary60",
        call_to_action="Would you like to try our organic rosemary scalp elixir?",
    )
    temp_repo.save_outreach_draft(campaign_id, draft)

    # Verify status is DRAFT_READY
    c = temp_repo.get_creator_by_id(c_id)
    assert c.outreach_status == OutreachStatus.DRAFT_READY

    # 4. Check unapproved state
    messages = temp_repo.list_outreach_messages(campaign_id=campaign_id)
    assert len(messages) == 1
    assert messages[0]["approval_status"] == ApprovalStatus.PENDING.value

    # 5. Approve draft
    ok = temp_repo.update_outreach_approval(
        draft.draft_id,
        status=ApprovalStatus.APPROVED,
        reviewed_by="Marketing Manager",
        notes="Approved for sending without edits.",
    )
    assert ok is True

    c_approved = temp_repo.get_creator_by_id(c_id)
    assert c_approved.outreach_status == OutreachStatus.APPROVED

    # 6. Record sent email
    sent_ok = temp_repo.record_email_sent(draft.draft_id, delivery_status="SENT")
    assert sent_ok is True

    c_sent = temp_repo.get_creator_by_id(c_id)
    assert c_sent.outreach_status == OutreachStatus.SENT

    # 7. Check is_creator_contacted prevents duplicate outreach
    assert temp_repo.is_creator_contacted("youtube", "UC_HAIR_101") is True
    assert temp_repo.is_creator_contacted("youtube", "UC_UNCONTACTED") is False


def test_execution_logging(temp_repo):
    step = ExecutionStep(
        step_id="step-01",
        agent_name="ResearchAgent",
        action="discover_creators",
        status="COMPLETED",
        duration_ms=450.2,
        input_summary="Niche: skincare, target: 10",
        output_summary="Discovered 10 candidate creators",
    )
    temp_repo.log_execution_step(step)

    logs = temp_repo.get_execution_logs()
    assert len(logs) >= 1
    assert logs[0]["agent_name"] == "ResearchAgent"
    assert logs[0]["action"] == "discover_creators"
