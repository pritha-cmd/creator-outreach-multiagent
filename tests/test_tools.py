"""Unit tests for deterministic tools."""

import pytest
from models.schemas import ApprovalStatus, EmailStatus
from tools.contact_extractor import extract_contact_info
from tools.email_sender import EmailSender, UnauthorizedOutreachError
from tools.engagement_calculator import (
    calculate_instagram_engagement,
    calculate_youtube_engagement,
)
from tools.youtube_search import YouTubeSearchAdapter


# ------------------------------------------------------------------------------
# 1. Engagement Calculator Tests
# ------------------------------------------------------------------------------

def test_youtube_engagement_calculation_standard():
    video_samples = [
        {"views": 10000, "likes": 500, "comments": 50},
        {"views": 20000, "likes": 1000, "comments": 100},
    ]
    # Total views: 30,000. Total interactions: 1,650. ER = 1650 / 30000 * 100 = 5.5%
    # Avg interactions: 825. Subs: 50,000. Subs ER = 825 / 50000 * 100 = 1.65%
    metrics = calculate_youtube_engagement(
        video_samples=video_samples,
        subscriber_count=50000,
        hidden_subscribers=False,
    )
    assert metrics.views_based_er == 5.5
    assert metrics.subscriber_based_er == 1.65
    assert metrics.sample_video_count == 2
    assert metrics.avg_views == 15000.0


def test_youtube_engagement_hidden_subscribers():
    video_samples = [
        {"views": 5000, "likes": 200, "comments": 20},
    ]
    metrics = calculate_youtube_engagement(
        video_samples=video_samples,
        subscriber_count=0,
        hidden_subscribers=True,
    )
    assert metrics.views_based_er == 4.4
    assert metrics.subscriber_based_er is None
    assert "hidden or 0" in metrics.calculation_notes


def test_youtube_engagement_zero_views():
    video_samples = [
        {"views": 0, "likes": 0, "comments": 0},
    ]
    metrics = calculate_youtube_engagement(
        video_samples=video_samples,
        subscriber_count=10000,
    )
    assert metrics.views_based_er is None
    assert metrics.sample_video_count == 0


def test_instagram_engagement_calculation():
    post_samples = [
        {"likes": 800, "comments": 50},
        {"likes": 1200, "comments": 70},
    ]
    # Avg likes = 1000, avg comments = 60. Total avg = 1060.
    # Followers = 20,000. ER = 1060 / 20000 * 100 = 5.3%
    metrics = calculate_instagram_engagement(
        post_samples=post_samples,
        follower_count=20000,
    )
    assert metrics.subscriber_based_er == 5.3
    assert metrics.sample_video_count == 2


# ------------------------------------------------------------------------------
# 2. Contact Extractor Tests
# ------------------------------------------------------------------------------

def test_extract_valid_business_email():
    text = (
        "Welcome to my channel! For collaborations and business inquiries: "
        "contact@priyaskincare.com. Follow me on https://instagram.com/priyaglows"
    )
    res = extract_contact_info(text)
    assert res.email == "contact@priyaskincare.com"
    assert res.email_status == EmailStatus.FOUND_PUBLIC
    assert res.instagram_handle == "priyaglows"
    assert any("instagram.com/priyaglows" in link for link in res.social_links)


def test_reject_dummy_and_platform_emails():
    text = (
        "Reach out at support@youtube.com or test@example.com for queries. "
        "Also donotreply@google.com."
    )
    res = extract_contact_info(text)
    assert res.email is None
    assert res.email_status == EmailStatus.UNAVAILABLE


def test_extract_missing_email_marks_unavailable():
    text = "Just a skincare enthusiast sharing daily routines! Check my linktr.ee/glowgirl"
    res = extract_contact_info(text)
    assert res.email is None
    assert res.email_status == EmailStatus.UNAVAILABLE
    assert res.linktree_url == "https://linktr.ee/glowgirl"


# ------------------------------------------------------------------------------
# 3. YouTube Search Adapter Tests
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_youtube_search_fixture_fallback():
    adapter = YouTubeSearchAdapter(api_key=None)
    creators, attribution = await adapter.search_creators("Indian skincare", max_results=3, force_fixture=True)
    assert len(creators) == 3
    assert "FIXTURE_DATA" in attribution
    assert creators[0].platform.value == "youtube"
    assert len(creators[0].recent_content_samples) >= 1


# ------------------------------------------------------------------------------
# 4. Email Sender Security Tests
# ------------------------------------------------------------------------------

def test_email_sender_rejects_unapproved_message():
    sender = EmailSender()
    with pytest.raises(UnauthorizedOutreachError) as exc_info:
        sender.send_email(
            recipient_email="creator@collab.com",
            subject="Collaboration Proposal",
            body="Hello, we would love to sponsor you.",
            approval_status=ApprovalStatus.PENDING,  # Unapproved!
        )
    assert "SECURITY VIOLATION" in str(exc_info.value)


def test_email_sender_mock_delivery_approved():
    sender = EmailSender()
    res = sender.send_email(
        recipient_email="creator@collab.com",
        subject="Collaboration Proposal",
        body="Hello, we would love to sponsor you.",
        approval_status=ApprovalStatus.APPROVED,
        mode_override="mock",
    )
    assert res["delivery_status"] == "SIMULATED_SENT"
    assert res["mode"] == "mock"
    assert "SIMULATED" in res["note"]
