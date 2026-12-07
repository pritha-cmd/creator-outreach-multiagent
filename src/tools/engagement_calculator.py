"""Deterministic engagement rate calculator for creators.

Implements pure Python mathematical calculation distinguishing views-based
and subscriber-based engagement metrics without LLM approximations.
"""

from typing import Any, Optional
from models.schemas import EngagementMetrics
from utils.logging import logger


def calculate_youtube_engagement(
    video_samples: list[dict[str, Any]],
    subscriber_count: Optional[int] = 0,
    hidden_subscribers: bool = False,
) -> EngagementMetrics:
    """Calculates deterministic engagement metrics across recent YouTube video samples.

    Formulas:
    - Views-based ER (Primary): (Sum of Likes + Sum of Comments) / (Sum of Views) * 100
    - Subscriber-based ER (Secondary): (Avg Likes + Avg Comments) / Subscriber Count * 100

    Args:
        video_samples: List of video stat dicts with 'views', 'likes', 'comments'.
        subscriber_count: Channel subscriber count.
        hidden_subscribers: Flag indicating if channel conceals subscriber count.

    Returns:
        EngagementMetrics model populated with deterministic calculations.
    """
    if not video_samples:
        return EngagementMetrics(
            views_based_er=None,
            subscriber_based_er=None,
            sample_video_count=0,
            avg_views=0.0,
            avg_likes=0.0,
            avg_comments=0.0,
            is_estimated=False,
            calculation_notes="No public video samples available to compute engagement.",
        )

    valid_views: list[int] = []
    present_likes: list[int] = []
    present_comments: list[int] = []
    hidden_likes_count = 0
    disabled_comments_count = 0

    for idx, v in enumerate(video_samples):
        try:
            raw_views = v.get("views") if v.get("views") is not None else v.get("view_count")
            views = int(raw_views or 0)
            raw_likes = v.get("likes") if "likes" in v else v.get("like_count")
            raw_comments = v.get("comments") if "comments" in v else v.get("comment_count")

            # A video must have positive views to compute views-based engagement
            if views > 0:
                valid_views.append(views)
                if raw_likes is None:
                    hidden_likes_count += 1
                else:
                    present_likes.append(int(raw_likes))
                if raw_comments is None:
                    disabled_comments_count += 1
                else:
                    present_comments.append(int(raw_comments))
            else:
                logger.debug(f"Sample video {idx} has 0 views, excluded from denominator.")
        except (ValueError, TypeError) as e:
            logger.warning(f"Error parsing metrics for sample {idx}: {e}")
            continue

    sample_count = len(valid_views)
    if sample_count == 0:
        return EngagementMetrics(
            views_based_er=None,
            subscriber_based_er=None,
            sample_video_count=0,
            avg_views=0.0,
            avg_likes=0.0,
            avg_comments=0.0,
            is_estimated=False,
            calculation_notes="Zero videos with valid positive view counts found.",
        )

    total_views = sum(valid_views)
    total_likes = sum(present_likes)
    total_comments = sum(present_comments)

    avg_views = round(total_views / sample_count, 2)
    avg_likes = round(total_likes / len(present_likes), 2) if present_likes else 0.0
    avg_comments = round(total_comments / len(present_comments), 2) if present_comments else 0.0

    # 1. Views-based Engagement Rate (None when both likes & comments are unavailable across all samples)
    if total_views > 0 and (present_likes or present_comments):
        views_based_er = round(((total_likes + total_comments) / total_views) * 100, 2)
    else:
        views_based_er = None

    # 2. Subscriber-based Engagement Rate
    if hidden_subscribers or subscriber_count is None or subscriber_count <= 0:
        subscriber_based_er = None
        subs_note = "Subscriber count is hidden or 0; subscriber-based ER is unavailable."
    elif views_based_er is None:
        subscriber_based_er = None
        subs_note = "Engagement stats hidden across sampled videos."
    else:
        subscriber_based_er = round(((avg_likes + avg_comments) / subscriber_count) * 100, 2)
        subs_note = f"Calculated against {subscriber_count:,} public subscribers."

    note_parts = [f"Computed across {sample_count} recent videos."]
    if sample_count < 3:
        note_parts.append("Fewer than 3 videos retrieved; partial sample.")
    if hidden_likes_count:
        note_parts.append(f"Likes hidden on {hidden_likes_count} video(s).")
    if disabled_comments_count:
        note_parts.append(f"Comments disabled on {disabled_comments_count} video(s).")
    note_parts.append(f"Views ER: {views_based_er}%." if views_based_er is not None else "Views ER: unavailable.")
    note_parts.append(subs_note)
    notes = " ".join(note_parts)

    return EngagementMetrics(
        views_based_er=views_based_er,
        subscriber_based_er=subscriber_based_er,
        sample_video_count=sample_count,
        avg_views=avg_views,
        avg_likes=avg_likes,
        avg_comments=avg_comments,
        is_estimated=False,
        calculation_notes=notes,
    )


def calculate_instagram_engagement(
    post_samples: list[dict[str, Any]],
    follower_count: Optional[int] = 0,
) -> EngagementMetrics:
    """Calculates deterministic engagement rate for Instagram posts.

    Formula: (Avg Likes + Avg Comments) / Follower Count * 100

    Args:
        post_samples: List of post dicts with 'likes' and 'comments'.
        follower_count: Creator follower count.

    Returns:
        EngagementMetrics model.
    """
    if not post_samples:
        return EngagementMetrics(
            views_based_er=None,
            subscriber_based_er=None,
            sample_video_count=0,
            is_estimated=True,
            calculation_notes="No public Instagram post samples available.",
        )

    valid_likes = []
    valid_comments = []

    for p in post_samples:
        try:
            likes = int(p.get("likes") or p.get("like_count") or 0)
            comments = int(p.get("comments") or p.get("comment_count") or 0)
            valid_likes.append(likes)
            valid_comments.append(comments)
        except (ValueError, TypeError):
            continue

    sample_count = len(valid_likes)
    if sample_count == 0 or follower_count is None or follower_count <= 0:
        return EngagementMetrics(
            views_based_er=None,
            subscriber_based_er=None,
            sample_video_count=sample_count,
            is_estimated=True,
            calculation_notes="Insufficient post samples or follower count is 0.",
        )

    avg_likes = round(sum(valid_likes) / sample_count, 2)
    avg_comments = round(sum(valid_comments) / sample_count, 2)
    er = round(((avg_likes + avg_comments) / follower_count) * 100, 2)

    return EngagementMetrics(
        views_based_er=None,  # Views rarely available for all static IG posts
        subscriber_based_er=er,
        sample_video_count=sample_count,
        avg_views=0.0,
        avg_likes=avg_likes,
        avg_comments=avg_comments,
        is_estimated=False,
        calculation_notes=f"Instagram post ER calculated across {sample_count} recent posts against {follower_count:,} followers.",
    )
