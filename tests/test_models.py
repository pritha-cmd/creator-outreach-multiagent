"""Unit tests for Pydantic domain models."""

import pytest
from pydantic import ValidationError

from models.creator import Creator, DiscoveredCreator, EnrichedCreator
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


def test_valid_brand_brief():
    brief = BrandBrief(
        brand_name="DermaGlow",
        brand_description="Clean ayurvedic skincare brand formulated with botanical actives",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.5,
        target_creator_count=15,
    )
    assert brief.brand_name == "DermaGlow"
    assert brief.min_followers == 10000
    assert brief.max_followers == 100000
    assert brief.min_engagement_rate == 2.5


def test_invalid_follower_range():
    with pytest.raises(ValidationError) as exc_info:
        BrandBrief(
            brand_name="InvalidBrand",
            brand_description="Testing invalid follower bounds",
            product_category="Tech",
            target_niche="Smartphones",
            min_followers=50000,
            max_followers=10000,  # Invalid: max < min
        )
    assert "max_followers" in str(exc_info.value)


def test_creator_composite_id():
    discovered = DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC1234567890",
        handle="skincare_with_priya",
        title="Skincare with Priya",
        url="https://youtube.com/@skincare_with_priya",
        follower_count=45000,
    )
    assert discovered.composite_id == "youtube:UC1234567890"

    creator = Creator(
        platform=Platform.INSTAGRAM,
        platform_id="priya.glows",
        handle="priya.glows",
        title="Priya Sharma | Clean Beauty",
        url="https://instagram.com/priya.glows",
        follower_count=28000,
    )
    assert creator.composite_id == "instagram:priya.glows"


def test_evaluation_result_model():
    eval_res = EvaluationResult(
        classification=QualificationCategory.PASS,
        niche_relevance_score=8.5,
        follower_count_fit=True,
        engagement_fit=True,
        rejection_reasons=[],
        evidence_summary="Strong match for ayurvedic skincare; engagement rate of 3.8% exceeds 2.5% threshold.",
    )
    assert eval_res.classification == QualificationCategory.PASS
    assert eval_res.follower_count_fit is True
    assert eval_res.rejection_reasons == []


def test_personalized_draft_model():
    draft = PersonalizedOutreachDraft(
        draft_id="draft-001",
        creator_id="creator-001",
        recipient_name="Priya",
        recipient_email="priya@collabs.com",
        subject_line="Loved your honest review of Indian sunscreens + DermaGlow Collab",
        pitch_body="Hi Priya, I loved your recent breakdown of non-greasy mineral sunscreens...",
        personalized_hook="Your detailed ingredient review of zinc oxide sunscreens",
        referenced_anchor_title="Top 5 Non-Comedogenic Sunscreens in India 2026",
        referenced_anchor_url="https://youtube.com/watch?v=sample123",
        call_to_action="Would you be open to trying our clean Bakuchiol serum this month?",
    )
    assert draft.recipient_name == "Priya"
    assert "DermaGlow" in draft.subject_line
    assert draft.referenced_anchor_url == "https://youtube.com/watch?v=sample123"
