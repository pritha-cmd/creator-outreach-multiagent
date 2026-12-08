"""Phase 6 Grounding Demo: runs 4 candidate outreach emails through the real validators.

Demonstrates how catalog grounding, commercial-offer protection, and numeric-claim
verification behave before any draft reaches human review.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.personalization_agent import (
    validate_draft_structure,
    validate_hook_grammar,
    validate_no_invented_offer_terms,
    validate_numeric_claims,
)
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


def _load_candidate_from_snapshot(snapshot_path: Path) -> tuple[BrandBrief, Creator, ContentIntelligenceReport, str]:
    raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    brief_d = raw.get("brief") or {}
    brief = BrandBrief(
        brand_name=brief_d.get("brand_name", "DermaGlow Botanics"),
        brand_description=brief_d.get("brand_description", "Clean ayurvedic skincare formulating bakuchiol and ceramides"),
        product_category=brief_d.get("product_category", "Skincare"),
        target_niche=brief_d.get("target_niche", "Indian skincare & clean beauty"),
        target_country=brief_d.get("target_country", "India"),
        collaboration_offer=None,
    )
    c_raw = (raw.get("creators") or [{}])[0]
    samples = c_raw.get("recent_content_samples") or []
    first_sample = samples[0] if samples else {"id": "snap_v1", "title": "Daily Routine Review", "url": "https://www.youtube.com/watch?v=snap_v1", "view_count": 13500}
    cr = Creator(
        id="demo_snap_creator",
        platform=Platform.YOUTUBE,
        platform_id=c_raw.get("platform_id", "UC_SNAP_1"),
        handle=c_raw.get("handle", "snapshot_creator"),
        title=c_raw.get("title", "Snapshot Creator"),
        url=c_raw.get("url", "https://youtube.com/@snapshot_creator"),
        follower_count=c_raw.get("follower_count", 42000),
        description=c_raw.get("description", ""),
        recent_content_samples=samples or [first_sample],
        email=None,
        email_status=EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source="SNAPSHOT",
    )
    rep = ContentIntelligenceReport(
        creator_id=cr.id,
        display_name=None,
        dominant_themes=["Skincare Routines"],
        recurring_subjects=["Barrier Repair"],
        communication_style="Practical and informative",
        brand_alignment_score=8.5,
        anchor_content=ContentAnchor(
            content_id=str(first_sample.get("id", "snap_v1")),
            title=str(first_sample.get("title", "Daily Routine Review")),
            url=str(first_sample.get("url", cr.url)),
            view_count=first_sample.get("view_count"),
        ),
        reasoning_source="LLM",
    )
    return brief, cr, rep, f"SAVED SNAPSHOT ({snapshot_path.name})"


def _fixture_demo_context() -> tuple[BrandBrief, Creator, ContentIntelligenceReport, str]:
    brief = BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
        collaboration_offer=None,
    )
    sample_title = "Complete Glow Up at Home everything shower routine"
    sample_url = "https://www.youtube.com/watch?v=demo_v1"
    cr = Creator(
        id="demo_fix_1",
        platform=Platform.YOUTUBE,
        platform_id="UC_DEMO_FIX_1",
        handle="sample_creator",
        title="Sample Creator",
        url="https://youtube.com/@sample_creator",
        follower_count=42000,
        description="Honest daily self-care routines and barrier care breakdowns.",
        email="collab@samplecreator.invalid",
        email_status=EmailStatus.FOUND_PUBLIC,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source="FIXTURE_DATA",
        metrics=EngagementMetrics(views_based_er=4.8, avg_views=13500.0, avg_likes=620.0, avg_comments=45.0, sample_video_count=5),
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
                "id": "demo_v1",
                "title": sample_title,
                "url": sample_url,
                "view_count": 13500,
                "likes": 620,
                "comments": 45,
            }
        ],
    )
    rep = ContentIntelligenceReport(
        creator_id=cr.id,
        display_name="Sam",
        dominant_themes=["Daily Self-Care", "Barrier Repair"],
        recurring_subjects=["Ceramides", "Bodycare"],
        communication_style="Warm and practical",
        brand_alignment_score=8.9,
        anchor_content=ContentAnchor(
            content_id="demo_v1",
            title=sample_title,
            url=sample_url,
            view_count=13500,
        ),
        reasoning_source="LLM",
    )
    return brief, cr, rep, "LABELLED FIXTURE (NO NETWORK CALL)"


def run_demo(snapshot_path: Optional[Path] = None) -> list[dict[str, str]]:
    """Evaluate 4 candidate emails through all production draft validators."""
    if snapshot_path and snapshot_path.exists():
        brief, cr, rep, source_label = _load_candidate_from_snapshot(snapshot_path)
    else:
        brief, cr, rep, source_label = _fixture_demo_context()

    anchor_title = rep.anchor_content.title if rep.anchor_content else cr.recent_content_samples[0]["title"]
    anchor_url = rep.anchor_content.url if rep.anchor_content else cr.recent_content_samples[0]["url"]
    catalog_titles = [s.get("title", "") for s in cr.recent_content_samples if s.get("title")]
    catalog_urls = [s.get("url", "") for s in cr.recent_content_samples if s.get("url")] + [cr.url]
    expected_greeting = f"Hi {rep.display_name.split()[0]}," if rep.display_name else "Hi there,"

    candidates = [
        (
            "1. Valid grounded email (13.5K rounded views)",
            f'{expected_greeting}\n\nI am reaching out from {brief.brand_name}, formulating bakuchiol and ceramides.\n\n'
            f'Your video "{anchor_title}" with 13.5K views breaks down practical steps clearly.\n\n'
            "Would you be open to a quick reply or a short intro call?\n\n"
            f"Best regards,\nPartnerships Team at {brief.brand_name}",
        ),
        (
            "2. Off-catalog video title",
            f"{expected_greeting}\n\nI am reaching out from {brief.brand_name}.\n\n"
            'Your video "Ten Secret Overnight Hair Masks Never Filmed" stood out to our team.\n\n'
            "Would you be open to a quick reply?\n\n"
            f"Best regards,\nPartnerships Team at {brief.brand_name}",
        ),
        (
            "3. Unbacked offer promise (empty brief offer)",
            f"{expected_greeting}\n\nWe would love to send a free review kit and paid fee from {brief.brand_name}.\n\n"
            f'Your video "{anchor_title}" stood out clearly.\n\n'
            "Would you be open to a quick reply?\n\n"
            f"Best regards,\nPartnerships Team at {brief.brand_name}",
        ),
        (
            "4. Hallucinated view count (250,000 vs 13,500)",
            f"{expected_greeting}\n\nI am reaching out from {brief.brand_name}.\n\n"
            f'Your video "{anchor_title}" reached 250,000 views and fits our focus.\n\n'
            "Would you be open to a quick reply?\n\n"
            f"Best regards,\nPartnerships Team at {brief.brand_name}",
        ),
    ]

    print(f"Grounding Demo Source: {source_label}")
    print(f"Creator: {cr.title} (@{cr.handle}) | Subs: {cr.follower_count:,} | Retrieved Anchor Views: {cr.recent_content_samples[0].get('view_count'):,}")
    print()

    rows: list[dict[str, Any]] = []
    for label, body in candidates:
        reasons: list[str] = []
        _, struct_reasons = validate_draft_structure(
            pitch_body=body,
            anchor_title=anchor_title,
            call_to_action="Would you be open to a quick reply?",
            brand_name=brief.brand_name,
            expected_greeting=expected_greeting,
            catalog_titles=catalog_titles,
            anchor_url=anchor_url,
            catalog_urls=catalog_urls,
        )
        reasons.extend(struct_reasons)
        offer_v = validate_no_invented_offer_terms(body, brief.collaboration_offer)
        if offer_v:
            reasons.append(f"unbacked commercial offer terms: {', '.join(offer_v)}")
        num_v = validate_numeric_claims(body, cr, rep)
        reasons.extend(num_v)
        # Check hook paragraph (3rd paragraph when >=3 paragraphs)
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        if len(paras) >= 3:
            reasons.extend(validate_hook_grammar(paras[2]))

        passed = len(reasons) == 0
        verdict = "PASS" if passed else "REJECTED"
        reason_text = "All checks passed" if passed else "; ".join(reasons)
        next_action = (
            "Stage for human review"
            if passed
            else "Retry once with reasons; fallback to grounded TEMPLATE DRAFT if retry fails"
        )
        rows.append(
            {
                "case": label,
                "verdict": verdict,
                "reason": reason_text,
                "next_action": next_action,
            }
        )

    print("| Candidate Case | Result | Validator Reason | Next Action |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['case']} | {r['verdict']} | {r['reason']} | {r['next_action']} |")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate 4 candidate emails against real grounding validators.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional evals/snapshots/*.json path")
    args = parser.parse_args()
    run_demo(snapshot_path=args.snapshot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
