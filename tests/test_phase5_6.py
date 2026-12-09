"""Phase 5.6 TDD suite: live YouTube content/videos/hidden-subs/email-source/quota/candidate-pool/partial-failure/gravity-reports."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from conftest import fake_secret
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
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
    OutreachStatus,
    Platform,
    QualificationCategory,
)
from orchestrator.graph import create_multiagent_workflow
from tools.engagement_calculator import calculate_youtube_engagement
from tools.youtube_search import YouTubeSearchAdapter
from utils.reporting import build_run_report_data, render_markdown_report


def _brief(target_creator_count: int = 5) -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
        target_creator_count=target_creator_count,
    )


def _build_full_youtube_mock_handler(
    channel_count: int = 5,
    *,
    video_count_per_channel: int = 5,
    hidden_sub_indices: set[int] | None = None,
    hide_likes: bool = False,
    disable_comments: bool = False,
    email_in_video_idx: dict[int, tuple[int, str]] | None = None,
    playlist_404_indices: set[int] | None = None,
    drop_video_in_videos_call: bool = False,
    quota_error_after_playlist_calls: int | None = None,
    timeout_on_videos: bool = False,
    requested_parts: list[tuple[str, dict[str, str]]] | None = None,
):
    """Build deterministic YouTube v3 HTTP mock handler with configurable edge cases."""
    hidden_sub_indices = hidden_sub_indices or set()
    email_in_video_idx = email_in_video_idx or {}
    playlist_404_indices = playlist_404_indices or set()
    state = {"playlist_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if requested_parts is not None:
            requested_parts.append((path, params))

        if path.endswith("/search"):
            max_res = int(params.get("maxResults", channel_count))
            count = min(channel_count, max_res)
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": {"channelId": f"UC_{i}"},
                            "snippet": {"channelId": f"UC_{i}", "title": f"Skincare Chan {i}"},
                        }
                        for i in range(count)
                    ]
                },
            )

        if path.endswith("/channels"):
            ids = [cid for cid in params.get("id", "").split(",") if cid]
            items = []
            for cid in ids:
                idx = int(cid.split("_")[-1])
                stats = {"viewCount": "500000", "videoCount": "40"}
                if idx in hidden_sub_indices:
                    stats["hiddenSubscriberCount"] = True
                else:
                    stats["hiddenSubscriberCount"] = False
                    stats["subscriberCount"] = str(35000 + idx * 1000)

                chan_desc = f"Indian skincare creator {idx} covering ceramides."
                if idx not in email_in_video_idx:
                    chan_desc += f" Collabs: chan{idx}@creatorhub.in"

                items.append(
                    {
                        "id": cid,
                        "snippet": {
                            "title": f"Skincare Chan {idx}",
                            "customUrl": f"@skinchan{idx}",
                            "description": chan_desc,
                            "country": "IN",
                        },
                        "statistics": stats,
                        "contentDetails": {
                            "relatedPlaylists": {"uploads": f"UU_{idx}"}
                        },
                    }
                )
            return httpx.Response(200, json={"items": items})

        if path.endswith("/playlistItems"):
            pl_id = params.get("playlistId", "")
            idx = int(pl_id.split("_")[-1]) if "_" in pl_id else 0
            state["playlist_calls"] += 1
            if quota_error_after_playlist_calls is not None and state["playlist_calls"] > quota_error_after_playlist_calls:
                return httpx.Response(
                    403,
                    json={"error": {"message": "Quota exceeded", "errors": [{"reason": "quotaExceeded"}]}},
                )
            if idx in playlist_404_indices:
                return httpx.Response(404, json={"error": {"message": "Playlist not found"}})
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "contentDetails": {"videoId": f"vid_{idx}_{v}"},
                            "snippet": {"resourceId": {"videoId": f"vid_{idx}_{v}"}},
                        }
                        for v in range(video_count_per_channel)
                    ]
                },
            )

        if path.endswith("/videos"):
            if timeout_on_videos:
                raise httpx.ReadTimeout(f"Timed out calling {request.url}")
            vids = [vid for vid in params.get("id", "").split(",") if vid]
            if drop_video_in_videos_call and len(vids) > 1:
                vids = vids[:-1]  # Simulate private/deleted video omitted by API
            v_items = []
            for vid in vids:
                parts = vid.split("_")
                idx = int(parts[1]) if len(parts) >= 3 else 0
                vnum = int(parts[2]) if len(parts) >= 3 else 0
                desc = f"Barrier repair & sunscreen notes for video {vid}."
                if idx in email_in_video_idx and email_in_video_idx[idx][0] == vnum:
                    desc += f" Business inquiries: {email_in_video_idx[idx][1]}"
                v_stats: dict[str, str] = {"viewCount": "40000"}
                if not hide_likes:
                    v_stats["likeCount"] = "1600"
                if not disable_comments:
                    v_stats["commentCount"] = "120"
                v_items.append(
                    {
                        "id": vid,
                        "snippet": {
                            "title": f"Ceramide Barrier Video {vid}",
                            "description": desc,
                            "publishedAt": f"2026-11-0{(vnum % 9) + 1}T10:00:00Z",
                        },
                        "statistics": v_stats,
                    }
                )
            return httpx.Response(200, json={"items": v_items})

        return httpx.Response(404)

    return handler


# ---------------------------------------------------------------------------
# Item 1: Real recent content per channel + missing stats -> None + <3 videos note
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_live_search_fetches_recent_videos_with_batched_stats_and_no_fabricated_zeroes():
    from tools.youtube_search import RECENT_VIDEO_COUNT

    assert RECENT_VIDEO_COUNT == 5
    calls: list[tuple[str, dict[str, str]]] = []
    handler = _build_full_youtube_mock_handler(
        channel_count=2,
        video_count_per_channel=5,
        hide_likes=True,
        disable_comments=False,
        requested_parts=calls,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        creators = await adapter._search_live_api("indian skincare", max_results=2)

    assert len(creators) == 2
    chan_call = next(p for path, p in calls if path.endswith("/channels"))
    assert "contentDetails" in chan_call["part"]
    video_calls = [p for path, p in calls if path.endswith("/videos")]
    assert len(video_calls) == 2  # One batched videos.list per channel

    for idx, c in enumerate(creators):
        assert len(c.recent_content_samples) == 5
        first_vid = c.recent_content_samples[0]
        assert first_vid["url"] == f"https://www.youtube.com/watch?v=vid_{idx}_0"
        assert first_vid["views"] == 40000
        assert first_vid["likes"] is None  # Hidden likes -> None, NEVER fabricated 0
        assert first_vid["comments"] == 120

    # Engagement calculator handles None likes + comments gracefully
    metrics_no_stats = calculate_youtube_engagement(
        [{"views": 10000, "likes": None, "comments": None}], subscriber_count=25000
    )
    assert metrics_no_stats.views_based_er is None

    # Fewer than 3 videos kept with explicit note
    metrics_lt3 = calculate_youtube_engagement(
        [{"views": 10000, "likes": 300, "comments": 50}, {"views": 12000, "likes": 360, "comments": 60}],
        subscriber_count=25000,
    )
    assert metrics_lt3.sample_video_count == 2
    assert "fewer than 3" in metrics_lt3.calculation_notes.lower()


@pytest.mark.asyncio
async def test_channel_with_fewer_than_3_videos_is_kept_not_dropped():
    handler = _build_full_youtube_mock_handler(channel_count=1, video_count_per_channel=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        creators = await adapter._search_live_api("indian skincare", max_results=1)

    assert len(creators) == 1
    assert len(creators[0].recent_content_samples) == 2


# ---------------------------------------------------------------------------
# Item 2: Hidden subscriber count -> follower_count=None -> REVIEW
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hidden_subscriber_count_is_none_routes_to_review_and_persists_cleanly(tmp_path):
    handler = _build_full_youtube_mock_handler(
        channel_count=1, video_count_per_channel=5, hidden_sub_indices={0}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        creators = await adapter._search_live_api("indian skincare", max_results=1)

    assert len(creators) == 1
    assert creators[0].follower_count is None

    db = DatabaseConnection(str(tmp_path / "hidden_subs.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    mock_llm = MagicMock()
    mock_llm.generate_structured = AsyncMock(
        return_value=NicheRelevanceAssessment(relevance_score=9.2, reasoning="Great skincare fit")
    )

    eval_agent = EvaluationAgent(llm_service=mock_llm, repository=repo)
    eval_out = await eval_agent.run(
        EvaluationInput(brand_brief=_brief(), candidates=creators, campaign_id="camp_hidden")
    )
    res_creator = eval_out.evaluated_creators[0]
    assert res_creator.follower_count is None
    assert res_creator.evaluation.classification == QualificationCategory.REVIEW
    reasons_text = " ".join(res_creator.evaluation.rejection_reasons).lower()
    assert "subscriber count hidden" in reasons_text

    # Re-reading from SQLite preserves None without IntegrityError
    fetched = repo.get_creator_by_id(res_creator.id)
    assert fetched is not None
    assert fetched.follower_count is None

    # Reporting handles follower_count=None without crashing on :, formatting
    md = render_markdown_report(
        build_run_report_data(
            {"campaign_id": "camp_hidden", "brand_brief": _brief(), "discovered_creators": creators, "evaluated_creators": [res_creator]}
        )
    )
    assert "Hidden" in md or "N/A" in md


# ---------------------------------------------------------------------------
# Item 3: Email discovery across channel + video descriptions with attribution
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_email_discovered_only_in_video_description_is_attributed(tmp_path):
    handler = _build_full_youtube_mock_handler(
        channel_count=1,
        video_count_per_channel=5,
        email_in_video_idx={0: (2, "collabs@hiddeninvideo.in")},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        discovered = await adapter._search_live_api("indian skincare", max_results=1)

    db = DatabaseConnection(str(tmp_path / "email_attr.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    cand = discovered[0]
    creator = Creator(
        platform=cand.platform,
        platform_id=cand.platform_id,
        handle=cand.handle,
        title=cand.title,
        url=cand.url,
        follower_count=cand.follower_count,
        description=cand.description,
        recent_content_samples=cand.recent_content_samples,
        data_source=cand.data_source,
        outreach_status=OutreachStatus.QUALIFIED,
    )
    enrich_agent = CreatorEnrichmentAgent(repository=repo)
    en_out = await enrich_agent.run(EnrichmentInput(creators=[creator], campaign_id="camp_attr"))
    enriched = en_out.enriched_creators[0]

    assert enriched.email == "collabs@hiddeninvideo.in"
    assert enriched.email_status == EmailStatus.FOUND_PUBLIC
    assert enriched.email_source == "video_description:vid_0_2"

    stored = repo.get_creator_by_id(enriched.id)
    assert stored is not None
    assert stored.email_source == "video_description:vid_0_2"


# ---------------------------------------------------------------------------
# Item 4: Updated quota estimate for 1, 5, 10 channels + QUOTA_GUARD > 1500
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("n_channels,expected_total", [(1, 103), (5, 111), (10, 121)])
async def test_quota_estimate_matches_mocked_call_counts_for_1_5_10_channels(n_channels, expected_total):
    from tools.youtube_search import estimate_youtube_quota

    calls: list[tuple[str, dict[str, str]]] = []
    handler = _build_full_youtube_mock_handler(
        channel_count=n_channels,
        video_count_per_channel=5,
        requested_parts=calls,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        creators = await adapter._search_live_api("indian skincare", max_results=n_channels)

    assert len(creators) == n_channels
    est = estimate_youtube_quota(channels_count=n_channels)
    assert est["search_list_calls"] == sum(1 for p, _ in calls if p.endswith("/search")) == 1
    assert est["channels_list_calls"] == sum(1 for p, _ in calls if p.endswith("/channels")) == 1
    assert est["playlist_items_calls"] == sum(1 for p, _ in calls if p.endswith("/playlistItems")) == n_channels
    assert est["videos_list_calls"] == sum(1 for p, _ in calls if p.endswith("/videos")) == n_channels
    assert est["total_units"] == expected_total


def test_quota_guard_refuses_high_quota_without_override_and_estimate_quota_shows_breakdown():
    from tools.youtube_search import QUOTA_GUARD_LIMIT, estimate_youtube_quota

    assert QUOTA_GUARD_LIMIT == 1500
    est_5 = estimate_youtube_quota(max_creators=5)
    # 3 queries (300) + 3 channel batches (3) + 15 playlistItems (15) + 15 videos (15) = 333
    assert est_5["candidate_pool_size"] == 15
    assert est_5["total_units"] == 333

    est_high = estimate_youtube_quota(max_creators=300)
    assert est_high["total_units"] > 1500

    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "demo_run.py"), "--source", "live", "--max-creators", "300"],
        capture_output=True,
        text=True,
        env={**dict(os.environ), "YOUTUBE_API_KEY": "AIzaFakeKey"},
        timeout=15,
    )
    assert proc.returncode != 0
    assert "--allow-high-quota" in (proc.stdout + proc.stderr)


# ---------------------------------------------------------------------------
# Item 5: Candidate pool max(target_count * 3, 10) + candidates_examined stat
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_candidate_pool_fetches_3x_evaluates_all_and_keeps_top_target_count(tmp_path):
    calls: list[tuple[str, dict[str, str]]] = []
    # Return 10 candidates; target_creator_count = 3 -> pool should ask for max(3*3, 10) = 10
    handler = _build_full_youtube_mock_handler(
        channel_count=10,
        video_count_per_channel=5,
        requested_parts=calls,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE12"), http_client=client)
        r_agent = ResearchAgent(youtube_adapter=adapter)
        e_agent = EvaluationAgent()
        db = DatabaseConnection(str(tmp_path / "pool.db"))
        init_database(db)
        repo = CreatorRepository(db_conn=db)

        r_agent.repo = repo
        e_agent.repo = repo
        en_agent = CreatorEnrichmentAgent(repository=repo)
        from agents.content_agent import ContentIntelligenceAgent

        c_agent = ContentIntelligenceAgent(repository=repo)
        p_agent = PersonalizationAgent(repository=repo)
        o_agent = ApprovalAndOutreachAgent(repository=repo)

        workflow = create_multiagent_workflow(
            research_agent=r_agent,
            evaluation_agent=e_agent,
            enrichment_agent=en_agent,
            content_agent=c_agent,
            personalization_agent=p_agent,
            outreach_agent=o_agent,
            repository=repo,
        )
        final_state = await workflow.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 3,
                    "data_source": "live",
                    "youtube_api_key": "AIzaFakeKey123",
                    "delivery_mode": "mock",
                }
            }
        )

    search_call = next(p for path, p in calls if path.endswith("/search"))
    assert int(search_call["maxResults"]) == 50
    assert len(final_state["discovered_creators"]) == 10
    assert len(final_state["qualified_creators"]) == 3
    assert final_state["result"]["stats"]["candidates_examined"] == 10
    assert final_state["result"]["stats"]["qualified"] == 3


# ---------------------------------------------------------------------------
# Item 6: Mocked HTTP failure modes & API key masking
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_live_http_failure_modes_partial_results_and_key_masking():
    secret = fake_secret("AI" + "za", "FAKEFAKEFAKEFAKE987")

    # 6a. playlistItems 404 on channel 0, valid on channel 1
    handler_404 = _build_full_youtube_mock_handler(
        channel_count=2, video_count_per_channel=5, playlist_404_indices={0}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_404)) as client:
        adapter = YouTubeSearchAdapter(api_key=secret, http_client=client)
        creators = await adapter._search_live_api("skincare", max_results=2)
    assert len(creators) == 2
    assert creators[0].recent_content_samples == []
    assert len(creators[1].recent_content_samples) == 5

    # 6b. videos.list returns fewer items (private/deleted video dropped)
    handler_missing_vid = _build_full_youtube_mock_handler(
        channel_count=1, video_count_per_channel=5, drop_video_in_videos_call=True
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_missing_vid)) as client:
        adapter = YouTubeSearchAdapter(api_key=secret, http_client=client)
        creators_partial_vids = await adapter._search_live_api("skincare", max_results=1)
    assert len(creators_partial_vids[0].recent_content_samples) == 4

    # 6c. Quota 403 mid-run after 1 playlistItems call -> returns partial LIVE results, NEVER fixtures!
    handler_quota = _build_full_youtube_mock_handler(
        channel_count=3, video_count_per_channel=5, quota_error_after_playlist_calls=1
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_quota)) as client:
        adapter = YouTubeSearchAdapter(api_key=secret, http_client=client)
        r_out = await ResearchAgent(youtube_adapter=adapter).run(
            ResearchInput(query="skincare", target_count=3, force_fixture=False, allow_fixture_fallback=False)
        )
    assert r_out.data_source == "LIVE_API"
    assert r_out.fixture_results_count == 0
    assert "partial" in r_out.source_attribution.lower()
    assert len(r_out.creators) >= 1
    assert secret not in (r_out.error or "") + r_out.source_attribution

    # 6d. Network timeout during videos.list masks key in error
    handler_timeout = _build_full_youtube_mock_handler(channel_count=1, timeout_on_videos=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_timeout)) as client:
        adapter = YouTubeSearchAdapter(api_key=secret, http_client=client)
        r_timeout = await ResearchAgent(youtube_adapter=adapter).run(
            ResearchInput(query="skincare", target_count=1, force_fixture=False, allow_fixture_fallback=False)
        )
    assert secret not in (r_timeout.error or "")


# ---------------------------------------------------------------------------
# Item 7: Live provenance (LIVE_API, videos_analysed, evidence_urls) & no-video guard
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_live_provenance_in_leads_and_no_video_live_creator_cannot_pitch_video(tmp_path):
    db = DatabaseConnection(str(tmp_path / "prov.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    live_creator_with_vids = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_live_1",
        handle="live1",
        title="Live Creator 1",
        url="https://www.youtube.com/@live1",
        follower_count=40000,
        email="biz@live1.org",
        email_status=EmailStatus.FOUND_PUBLIC,
        email_source="video_description:vid_a",
        data_source="LIVE_API",
        outreach_status=OutreachStatus.QUALIFIED,
        recent_content_samples=[
            {"id": "vid_a", "title": "Real Skincare Video A", "url": "https://www.youtube.com/watch?v=vid_a", "views": 30000, "likes": 1200, "comments": 90}
        ],
    )
    live_creator_no_vids = Creator(
        platform=Platform.YOUTUBE,
        platform_id="UC_live_0",
        handle="live0",
        title="Live Creator No Vids",
        url="https://www.youtube.com/@live0",
        follower_count=40000,
        email="biz@live0.org",
        email_status=EmailStatus.FOUND_PUBLIC,
        data_source="LIVE_API",
        outreach_status=OutreachStatus.QUALIFIED,
        recent_content_samples=[],
    )

    p_agent = PersonalizationAgent(repository=repo)
    p_out = await p_agent.run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[live_creator_no_vids],
            content_reports={},
            campaign_id="camp_novids",
        )
    )
    # Creator without any retrieved video must not get a personalized pitch citing a video
    assert p_out.total_drafted == 0 or not any(
        "video" in d.personalized_hook.lower() for d in p_out.drafts
    )

    report = build_run_report_data(
        {
            "campaign_id": "camp_prov",
            "brand_brief": _brief(),
            "discovered_creators": [],
            "evaluated_creators": [live_creator_with_vids],
            "qualified_creators": [live_creator_with_vids],
            "result": {
                "data_source": "LIVE_API",
                "source_banner": "LIVE YOUTUBE API DISCOVERY",
                "delivery_mode": "mock",
                "qualified_leads": [
                    {
                        "creator": live_creator_with_vids.title,
                        "handle": "@live1",
                        "data_source": "LIVE_API",
                        "videos_analysed": 1,
                        "evidence_urls": ["https://www.youtube.com/watch?v=vid_a"],
                    }
                ],
                "stats": {},
            },
        },
        repo=repo,
    )
    assert report["evaluation"][0]["videos_analysed"] == 1
    assert "https://www.youtube.com/watch?v=vid_a" in report["evaluation"][0]["evidence_urls"]


# ---------------------------------------------------------------------------
# Item 8: gravity run writes out/run_<timestamp>.json & .md (temp dir + read-only resilience)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gravity_run_writes_reports_to_temp_dir_and_survives_read_only_dir(tmp_path, monkeypatch):
    db = DatabaseConnection(str(tmp_path / "g_rep.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    out_dir = tmp_path / "out_ok"
    wf = create_multiagent_workflow(repository=repo, report_out_dir=out_dir)
    final_state = await wf.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean skincare brand",
                "product_category": "Skincare",
                "target_niche": "Indian skincare",
                "data_source": "fixture",
                "delivery_mode": "mock",
            }
        }
    )
    assert final_state["current_step"] == "completed"
    md_files = list(out_dir.glob("run_*.md"))
    json_files = list(out_dir.glob("run_*.json"))
    assert len(md_files) == 1 and len(json_files) == 1
    md_text = md_files[0].read_text(encoding="utf-8")
    assert len(final_state["outreach_drafts"]) >= 1
    assert final_state["outreach_drafts"][0].pitch_body in md_text  # full draft body included

    # Now simulate read-only / unwritable filesystem -> workflow MUST still complete cleanly
    def _raise_perm(*args, **kwargs):
        raise PermissionError("Read-only filesystem")

    monkeypatch.setattr("orchestrator.graph.write_run_reports", _raise_perm)
    wf_ro = create_multiagent_workflow(repository=repo, report_out_dir=tmp_path / "ro_dir")
    ro_state = await wf_ro.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean skincare brand",
                "product_category": "Skincare",
                "target_niche": "Indian skincare",
                "data_source": "fixture",
                "delivery_mode": "mock",
            }
        }
    )
    assert ro_state["current_step"] == "completed"
