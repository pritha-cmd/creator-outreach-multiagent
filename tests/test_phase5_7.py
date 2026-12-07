"""Phase 5.7 TDD suite: video discovery, query expansion, size prefilter, evaluation order, concurrency, brand detection, shortfall analysis, parsing."""

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, create_autospec

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput, ContentSemanticAnalysis
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
from agents.personalization_agent import LLMPitchDraft, PersonalizationAgent, PersonalizationInput
from agents.research_agent import ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import BrandBrief, EmailStatus, EngagementMetrics, Platform, QualificationCategory
from orchestrator.graph import create_multiagent_workflow
from services.llm_service import LLMService
from tools.youtube_search import YouTubeSearchAdapter, estimate_youtube_quota
from utils.reporting import build_run_report_data, render_markdown_report


def _brief(
    target_creator_count: int = 5,
    min_followers: int = 10000,
    max_followers: int = 100000,
    target_country: str = "India",
) -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare clean beauty",
        target_country=target_country,
        min_followers=min_followers,
        max_followers=max_followers,
        min_engagement_rate=2.0,
        target_creator_count=target_creator_count,
    )


def _mock_video_first_youtube_handler(
    *,
    video_search_items_by_query: dict[str, list[dict]],
    channels_by_id: dict[str, dict],
    videos_by_id: dict[str, dict] | None = None,
    channel_fallback_items: list[dict] | None = None,
    recorded_calls: list[tuple[str, dict[str, str]]] | None = None,
):
    """Build mocked HTTP transport supporting type=video search, channel fallback, channels batches, playlistItems, and videos."""
    videos_by_id = videos_by_id or {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if recorded_calls is not None:
            recorded_calls.append((path, params))

        if path.endswith("/search"):
            search_type = params.get("type", "video")
            if search_type == "channel":
                return httpx.Response(200, json={"items": channel_fallback_items or []})
            q = params.get("q", "")
            items = video_search_items_by_query.get(q)
            if items is None and video_search_items_by_query:
                items = next(iter(video_search_items_by_query.values()))
            return httpx.Response(200, json={"items": items or []})

        if path.endswith("/channels"):
            ids = [cid for cid in params.get("id", "").split(",") if cid]
            return httpx.Response(
                200,
                json={"items": [channels_by_id[cid] for cid in ids if cid in channels_by_id]},
            )

        if path.endswith("/playlistItems"):
            pl_id = params.get("playlistId", "")
            idx = pl_id.replace("UU_", "")
            vids = [vid for vid in videos_by_id if vid.startswith(f"vid_{idx}_")][:5]
            return httpx.Response(
                200,
                json={"items": [{"contentDetails": {"videoId": vid}} for vid in vids]},
            )

        if path.endswith("/videos"):
            vids = [vid for vid in params.get("id", "").split(",") if vid]
            return httpx.Response(
                200,
                json={"items": [videos_by_id[vid] for vid in vids if vid in videos_by_id]},
            )

        return httpx.Response(404)

    return handler


def _chan_payload(cid: str, subs: str | None, *, hidden: bool = False, title: str | None = None) -> dict:
    stats: dict = {"viewCount": "500000", "videoCount": "40", "hiddenSubscriberCount": hidden}
    if subs is not None:
        stats["subscriberCount"] = subs
    return {
        "id": cid,
        "snippet": {
            "title": title or f"Creator {cid}",
            "customUrl": f"@{cid.lower()}",
            "description": "Indian skincare reviews & ceramide routines.",
            "country": "IN",
        },
        "statistics": stats,
        "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{cid}"}},
    }


def _vid_payload(vid: str, views: int = 40000, likes: int = 1600, comments: int = 120) -> dict:
    return {
        "id": vid,
        "snippet": {
            "title": f"Clean Skincare Review {vid}",
            "description": "Barrier repair breakdown.",
            "publishedAt": "2026-11-10T10:00:00Z",
        },
        "statistics": {"viewCount": str(views), "likeCount": str(likes), "commentCount": str(comments)},
    }


# ---------------------------------------------------------------------------
# Item 1: Discovery via type=video, regionCode, relevanceLanguage, publishedAfter, ranking, fallback
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_video_discovery_uses_video_search_params_dedups_ranks_and_falls_back():
    from tools.youtube_search import DEFAULT_RELEVANCE_LANGUAGE, RECENT_WINDOW_DAYS

    assert RECENT_WINDOW_DAYS == 90
    assert DEFAULT_RELEVANCE_LANGUAGE == "en"

    calls: list[tuple[str, dict[str, str]]] = []
    # UC_B appears 3 times across queries, UC_A appears 1 time -> UC_B ranked first
    q1_items = [
        {"id": {"videoId": "v1"}, "snippet": {"channelId": "UC_A", "title": "V1"}},
        {"id": {"videoId": "v2"}, "snippet": {"channelId": "UC_B", "title": "V2"}},
    ]
    q2_items = [
        {"id": {"videoId": "v3"}, "snippet": {"channelId": "UC_B", "title": "V3"}},
        {"id": {"videoId": "v4"}, "snippet": {"channelId": "UC_B", "title": "V4"}},
    ]
    channels = {
        "UC_A": _chan_payload("UC_A", "25000"),
        "UC_B": _chan_payload("UC_B", "35000"),
    }
    videos = {
        "vid_UC_A_0": _vid_payload("vid_UC_A_0"),
        "vid_UC_B_0": _vid_payload("vid_UC_B_0"),
    }
    handler = _mock_video_first_youtube_handler(
        video_search_items_by_query={"indian skincare review": q1_items, "ceramide routine india": q2_items},
        channels_by_id=channels,
        videos_by_id=videos,
        recorded_calls=calls,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key="AIzaFakeKey", http_client=client)
        creators, attr = await adapter.search_creators(
            "indian skincare",
            queries=["indian skincare review", "ceramide routine india"],
            region_code="IN",
            force_fixture=False,
        )

    assert [c.platform_id for c in creators] == ["UC_B", "UC_A"]
    search_calls = [p for path, p in calls if path.endswith("/search")]
    assert len(search_calls) == 2
    for sc in search_calls:
        assert sc["type"] == "video"
        assert sc["maxResults"] == "50"
        assert sc["regionCode"] == "IN"
        assert sc["relevanceLanguage"] == "en"
        assert "publishedAfter" in sc
        pub_dt = datetime.fromisoformat(sc["publishedAfter"].replace("Z", "+00:00"))
        delta_days = (datetime.now(timezone.utc) - pub_dt).days
        assert 88 <= delta_days <= 92

    # Unknown country -> regionCode omitted; empty video search -> channel fallback labelled
    calls_fb: list[tuple[str, dict[str, str]]] = []
    handler_fb = _mock_video_first_youtube_handler(
        video_search_items_by_query={},
        channels_by_id={"UC_FB": _chan_payload("UC_FB", "22000")},
        videos_by_id={"vid_UC_FB_0": _vid_payload("vid_UC_FB_0")},
        channel_fallback_items=[{"id": {"channelId": "UC_FB"}, "snippet": {"channelId": "UC_FB"}}],
        recorded_calls=calls_fb,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fb)) as client:
        adapter_fb = YouTubeSearchAdapter(api_key="AIzaFakeKey", http_client=client)
        r_agent = ResearchAgent(youtube_adapter=adapter_fb)
        out_fb = await r_agent.run(
            ResearchInput(
                query="nordic balm",
                target_country="Atlantis",
                target_count=2,
                force_fixture=False,
                expand_queries=False,
            )
        )

    search_fb_calls = [p for path, p in calls_fb if path.endswith("/search")]
    assert "regionCode" not in search_fb_calls[0]
    assert any(c["type"] == "channel" for c in search_fb_calls)
    assert "fallback" in out_fb.source_attribution.lower()


# ---------------------------------------------------------------------------
# Item 2: Query expansion (LLM + heuristic fallback + report tracking)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_research_query_expansion_llm_and_heuristic_fallback(tmp_path):
    from agents.research_agent import MAX_SEARCH_QUERIES, ExpandedSearchQueries

    assert MAX_SEARCH_QUERIES == 3
    db = DatabaseConnection(str(tmp_path / "qexp.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(
        return_value=ExpandedSearchQueries(
            queries=[
                "bakuchiol serum review India",
                "minimalist ceramide routine India",
                "affordable Indian skincare creator",
            ]
        )
    )
    r_agent = ResearchAgent(llm_service=fake_llm, repository=repo)
    out_llm = await r_agent.run(
        ResearchInput(
            query="Indian skincare clean beauty",
            target_country="India",
            product_category="Skincare",
            target_count=3,
            force_fixture=True,
        )
    )
    assert out_llm.queries_used == [
        "bakuchiol serum review India",
        "minimalist ceramide routine India",
        "affordable Indian skincare creator",
    ]
    assert out_llm.query_reasoning_source == "LLM"

    # Failing LLM falls back to deterministic viewer-intent queries + masked reason
    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(
        side_effect=RuntimeError("401 Unauthorized Bearer sk-secret-999")
    )
    r_heur = ResearchAgent(llm_service=failing_llm, repository=repo)
    out_heur = await r_heur.run(
        ResearchInput(
            query="Indian skincare",
            target_country="India",
            target_count=3,
            force_fixture=True,
        )
    )
    assert out_heur.queries_used == [
        "Indian skincare",
        "Indian skincare review",
        "Indian skincare routine",
    ]
    assert out_heur.query_reasoning_source == "HEURISTIC_FALLBACK"
    assert "sk-secret-999" not in (out_heur.query_fallback_reason or "")


# ---------------------------------------------------------------------------
# Item 3: Size prefilter before per-channel quota + quota estimate 1/3 queries x 10/25 survivors
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_size_prefilter_drops_out_of_range_before_playlist_calls_and_tracks_funnel():
    calls: list[tuple[str, dict[str, str]]] = []
    search_items = [
        {"id": {"videoId": f"v_{cid}"}, "snippet": {"channelId": cid}}
        for cid in ("UC_TINY", "UC_MEGA", "UC_OK1", "UC_HIDDEN")
    ]
    channels = {
        "UC_TINY": _chan_payload("UC_TINY", "42"),          # < 10k -> dropped pre-playlist
        "UC_MEGA": _chan_payload("UC_MEGA", "250000"),      # > 100k -> dropped pre-playlist
        "UC_OK1": _chan_payload("UC_OK1", "38000"),         # in [10k, 100k] -> kept
        "UC_HIDDEN": _chan_payload("UC_HIDDEN", None, hidden=True),  # None -> kept for REVIEW
    }
    videos = {
        "vid_UC_OK1_0": _vid_payload("vid_UC_OK1_0"),
        "vid_UC_HIDDEN_0": _vid_payload("vid_UC_HIDDEN_0"),
    }
    handler = _mock_video_first_youtube_handler(
        video_search_items_by_query={"skincare": search_items},
        channels_by_id=channels,
        videos_by_id=videos,
        recorded_calls=calls,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key="AIzaFakeKey", http_client=client)
        r_out = await ResearchAgent(youtube_adapter=adapter).run(
            ResearchInput(
                query="skincare",
                min_followers=10000,
                max_followers=100000,
                target_count=2,
                force_fixture=False,
                expand_queries=False,
            )
        )

    assert [c.platform_id for c in r_out.creators] == ["UC_OK1", "UC_HIDDEN"]
    assert r_out.candidates_found == 4
    assert r_out.in_follower_range == 2
    assert r_out.examined_for_content == 2
    playlist_calls = [p for path, p in calls if path.endswith("/playlistItems")]
    assert len(playlist_calls) == 2  # Zero quota spent on UC_TINY / UC_MEGA!


@pytest.mark.parametrize(
    "queries,survivors,expected_units",
    [
        (1, 10, 121),  # 1*100 + 1 batch + 10*1 + 10*1 = 121
        (1, 25, 151),  # 1*100 + 1 batch + 25*1 + 25*1 = 151
        (3, 10, 323),  # 3*100 + 3 batches + 10*1 + 10*1 = 323
        (3, 25, 353),  # 3*100 + 3 batches + 25*1 + 25*1 = 353
    ],
)
def test_quota_estimate_formula_queries_and_survivors(queries, survivors, expected_units):
    est = estimate_youtube_quota(num_queries=queries, expected_survivors=survivors)
    assert est["search_list_calls"] == queries
    assert est["playlist_items_calls"] == survivors
    assert est["videos_list_calls"] == survivors
    assert est["total_units"] == expected_units


# ---------------------------------------------------------------------------
# Item 4 & Item 6: Deterministic gates BEFORE LLM + channel_type handling
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_evaluation_order_skips_llm_on_deterministic_fail_and_handles_channel_type(tmp_path):
    db = DatabaseConnection(str(tmp_path / "eval_order.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_llm = create_autospec(LLMService, instance=True)
    call_handles: list[str] = []

    async def _fake_eval(*, prompt, schema, system_prompt=None):
        creator_section = prompt.lower().split("creator details:", 1)[-1].split("provide:", 1)[0]
        call_handles.append(creator_section)
        if "clivi" in creator_section:
            return NicheRelevanceAssessment(
                relevance_score=8.5,
                reasoning="Official cosmetics brand channel.",
                channel_type="brand_or_business",
            )
        if "trends" in creator_section:
            return NicheRelevanceAssessment(
                relevance_score=8.0,
                reasoning="Ambiguous aggregator page.",
                channel_type="unclear",
            )
        return NicheRelevanceAssessment(
            relevance_score=8.8,
            reasoning="Individual Indian skincare reviewer.",
            channel_type="individual_creator",
        )

    fake_llm.generate_structured = AsyncMock(side_effect=_fake_eval)

    def _cand(cid: str, title: str, followers: int | None, views: int, likes: int) -> DiscoveredCreator:
        samples = (
            [{"title": "Routine", "url": f"https://youtube.com/watch?v={cid}", "view_count": views, "likes": likes, "comments": 0}]
            if views > 0
            else []
        )
        return DiscoveredCreator(
            platform=Platform.YOUTUBE,
            platform_id=cid,
            handle=cid.lower(),
            title=title,
            url=f"https://youtube.com/@{cid.lower()}",
            follower_count=followers,
            description="Skincare videos",
            recent_content_samples=samples,
            data_source="LIVE_API",
        )

    candidates = [
        _cand("tiny", "Tiny Account", 500, 10000, 500),           # Fails follower gate -> DETERMINISTIC_RULE, NO LLM
        _cand("lower", "Low ER Creator", 30000, 10000, 50),        # Fails ER gate (0.5%) -> DETERMINISTIC_RULE, NO LLM
        _cand("novids", "Hidden ER Creator", 30000, 0, 0),         # Missing ER -> DETERMINISTIC_RULE (REVIEW), NO LLM
        _cand("clivi", "CLIVI COSMETICS", 35000, 10000, 400),      # Survivor -> LLM -> brand_or_business -> FAIL
        _cand("trends", "Skincare Trends Hub", 35000, 10000, 400), # Survivor -> LLM -> unclear -> REVIEW
        _cand("priya", "Priya Skincare", 40000, 10000, 450),       # Survivor -> LLM -> individual_creator -> PASS
    ]

    agent = EvaluationAgent(llm_service=fake_llm, repository=repo)
    out = await agent.run(EvaluationInput(brand_brief=_brief(), candidates=candidates, campaign_id="camp_ord"))

    # Exactly 3 gate survivors hit the LLM; 3 gate failures/reviews did NOT!
    assert len(call_handles) == 3

    by_id = {c.platform_id: c for c in out.evaluated_creators}
    assert by_id["tiny"].evaluation.reasoning_source == "DETERMINISTIC_RULE"
    assert by_id["lower"].evaluation.reasoning_source == "DETERMINISTIC_RULE"
    assert by_id["novids"].evaluation.reasoning_source == "DETERMINISTIC_RULE"

    assert by_id["clivi"].evaluation.classification == QualificationCategory.FAIL
    assert by_id["clivi"].evaluation.channel_type == "brand_or_business"

    assert by_id["trends"].evaluation.classification == QualificationCategory.REVIEW
    assert by_id["trends"].evaluation.channel_type == "unclear"

    assert by_id["priya"].evaluation.classification == QualificationCategory.PASS
    assert by_id["priya"].evaluation.channel_type == "individual_creator"

    # Heuristic fallback sets channel_type == "unclear" -> routes to REVIEW
    broken_llm = create_autospec(LLMService, instance=True)
    broken_llm.generate_structured = AsyncMock(side_effect=RuntimeError("429 Rate Limit"))
    heur_agent = EvaluationAgent(llm_service=broken_llm, repository=repo)
    out_heur = await heur_agent.run(
        EvaluationInput(brand_brief=_brief(), candidates=[_cand("priya2", "Priya Indian Skincare", 40000, 10000, 450)])
    )
    assert out_heur.evaluated_creators[0].evaluation.channel_type == "unclear"
    assert out_heur.evaluated_creators[0].evaluation.classification == QualificationCategory.REVIEW


# ---------------------------------------------------------------------------
# Item 5: Concurrent LLM calls capped by LLM_CONCURRENCY Semaphore, preserving order
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_llm_semaphore_concurrency_cap_and_order_preservation(tmp_path):
    from utils.config import LLM_CONCURRENCY

    assert LLM_CONCURRENCY == 4
    db = DatabaseConnection(str(tmp_path / "conc.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    active = 0
    max_active = 0

    async def slow_eval(*, prompt, schema, system_prompt=None):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return NicheRelevanceAssessment(
            relevance_score=8.5,
            reasoning="Good fit",
            channel_type="individual_creator",
        )

    async def slow_content(*, prompt, schema, system_prompt=None):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return ContentSemanticAnalysis(
            dominant_themes=["skincare"],
            recurring_subjects=["ceramides"],
            communication_style="Educational",
            brand_alignment_score=8.5,
        )

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=slow_eval)

    cands = [
        DiscoveredCreator(
            platform=Platform.YOUTUBE,
            platform_id=f"UC_CONC_{i}",
            handle=f"conc_{i}",
            title=f"Creator {i}",
            url=f"https://youtube.com/@conc_{i}",
            follower_count=30000 + i * 100,
            description="Indian skincare creator",
            recent_content_samples=[
                {"title": f"Vid {i}", "url": f"https://youtube.com/watch?v=v{i}", "view_count": 10000, "likes": 400, "comments": 30}
            ],
            data_source="LIVE_API",
        )
        for i in range(6)
    ]

    ev_agent = EvaluationAgent(llm_service=fake_llm, repository=repo)
    ev_out = await ev_agent.run(EvaluationInput(brand_brief=_brief(target_creator_count=6), candidates=cands))

    assert [c.platform_id for c in ev_out.evaluated_creators] == [f"UC_CONC_{i}" for i in range(6)]
    assert 2 <= max_active <= LLM_CONCURRENCY

    active = 0
    max_active = 0
    fake_llm_ci = create_autospec(LLMService, instance=True)
    fake_llm_ci.generate_structured = AsyncMock(side_effect=slow_content)
    ci_agent = ContentIntelligenceAgent(llm_service=fake_llm_ci, repository=repo)
    ci_out = await ci_agent.run(ContentIntelligenceInput(creators=ev_out.passed, brand_brief=_brief(target_creator_count=6)))
    assert list(ci_out.reports.keys()) == [c.id for c in ev_out.passed]
    assert 2 <= max_active <= LLM_CONCURRENCY


# ---------------------------------------------------------------------------
# Item 7: Shortfall / zero-result deterministic explanation + suggestions
# ---------------------------------------------------------------------------
def test_shortfall_explanation_builds_reason_counts_and_deterministic_suggestions():
    from agents.evaluation_agent import build_shortfall_explanation

    def _ev_creator(cid: str, cat: QualificationCategory, reasons: list[str], ctype: str | None = None) -> Creator:
        from models.schemas import EvaluationResult, OutreachStatus

        return Creator(
            platform=Platform.YOUTUBE,
            platform_id=cid,
            handle=cid,
            title=cid,
            url=f"https://youtube.com/@{cid}",
            follower_count=500 if "below" in " ".join(reasons).lower() else 35000,
            outreach_status=OutreachStatus.REJECTED if cat == QualificationCategory.FAIL else OutreachStatus.NEEDS_REVIEW,
            evaluation=EvaluationResult(
                classification=cat,
                niche_relevance_score=3.0 if "niche" in " ".join(reasons).lower() else 8.0,
                follower_count_fit=False if "Follower" in " ".join(reasons) else True,
                engagement_fit=False if "engagement" in " ".join(reasons).lower() else True,
                rejection_reasons=reasons,
                channel_type=ctype,
            ),
        )

    evaluated = [
        _ev_creator("c1", QualificationCategory.FAIL, ["Failed on engagement: views-based ER (0.5%) is below minimum threshold (2.0%)."]),
        _ev_creator("c2", QualificationCategory.FAIL, ["Identified as brand or business account (channel_type=brand_or_business)."], ctype="brand_or_business"),
        _ev_creator("c3", QualificationCategory.FAIL, ["Niche relevance score (2.5/10) is below review threshold (4.0)."]),
        _ev_creator("c4", QualificationCategory.REVIEW, ["Subscriber count hidden; follower range cannot be verified."]),
    ]
    prefilter_counts = {"below_min_followers": 12, "above_max_followers": 1}

    why = build_shortfall_explanation(
        evaluated_creators=evaluated,
        qualified_count=0,
        target_creator_count=5,
        prefilter_counts=prefilter_counts,
    )
    assert why is not None
    counts = why["reason_counts"]
    assert counts["below_min_followers"] == 12
    assert counts["above_max_followers"] == 1
    assert counts["low_engagement"] == 1
    assert counts["brand_channel"] == 1
    assert counts["low_niche_relevance"] == 1
    assert counts["hidden_subscribers"] == 1
    assert 1 <= len(why["suggestions"]) <= 3
    assert "min_followers" in why["suggestions"][0]

    # Surfacing in Markdown report
    rep_data = build_run_report_data(
        {
            "brand_brief": _brief(),
            "discovered_creators": [],
            "evaluated_creators": [],
            "result": {"shortfall_explanation": why, "stats": {"qualified": 0}},
        }
    )
    md = render_markdown_report(rep_data)
    assert "Shortfall" in md and "below_min_followers" in md


# ---------------------------------------------------------------------------
# Item 8: Parsing check ("8", "13500", "4950000", and missing subscriberCount -> None)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_subscriber_count_string_parsing_and_missing_subscriber_count_is_none():
    handler = _mock_video_first_youtube_handler(
        video_search_items_by_query={
            "q": [
                {"id": {"videoId": f"v_{cid}"}, "snippet": {"channelId": cid}}
                for cid in ("UC_8", "UC_13K", "UC_4M", "UC_MISSING")
            ]
        },
        channels_by_id={
            "UC_8": _chan_payload("UC_8", "8", hidden=False),
            "UC_13K": _chan_payload("UC_13K", "13500", hidden=False),
            "UC_4M": _chan_payload("UC_4M", "4950000", hidden=False),
            "UC_MISSING": _chan_payload("UC_MISSING", None, hidden=False),
        },
        videos_by_id={},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = YouTubeSearchAdapter(api_key="AIzaFakeKey", http_client=client)
        creators, _ = await adapter.search_creators("q", queries=["q"], force_fixture=False)

    by_id = {c.platform_id: c.follower_count for c in creators}
    assert by_id["UC_8"] == 8
    assert by_id["UC_13K"] == 13500
    assert by_id["UC_4M"] == 4950000
    assert by_id["UC_MISSING"] is None
