"""Phase 8.0 TDD suite: bounded search-until-target loop, replanning, quota budget, reporting, and resume safety."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.content_agent import ContentIntelligenceAgent, ContentSemanticAnalysis
from agents.evaluation_agent import EvaluationAgent, NicheRelevanceAssessment
from agents.personalization_agent import LLMPitchDraft, PersonalizationAgent
from agents.research_agent import ExpandedQueryItem, ExpandedSearchQueries, ResearchAgent
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from orchestrator.graph import create_multiagent_workflow
from services.llm_service import LLMService
from tools.youtube_search import YouTubeSearchAdapter
from utils.reporting import build_run_report_data, render_markdown_report


def _make_repo(tmp_path: Path, name: str = "p8.db") -> CreatorRepository:
    db = DatabaseConnection(str(tmp_path / name))
    init_database(db)
    return CreatorRepository(db_conn=db)


def _build_multiround_youtube_handler(
    *,
    query_to_channels: dict[str, dict],
    channels_meta: dict[str, dict],
    call_log: list[tuple[str, dict[str, str]]],
):
    """Build deterministic mocked YouTube Data API v3 transport keyed by query and pageToken."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        call_log.append((path, params))

        if path.endswith("/search"):
            q = params.get("q", "")
            pt = params.get("pageToken", "")
            entry = query_to_channels.get((q, pt)) or query_to_channels.get(q)
            if callable(entry):
                entry = entry(q, pt)
            if entry is None:
                return httpx.Response(200, json={"items": []})
            cids = entry.get("channel_ids", [])
            payload = {
                "items": [
                    {
                        "id": {"kind": "youtube#video", "videoId": f"v_{cid}_{i}"},
                        "snippet": {"channelId": cid, "title": f"Video by {cid}"},
                    }
                    for i, cid in enumerate(cids)
                ]
            }
            if entry.get("nextPageToken"):
                payload["nextPageToken"] = entry["nextPageToken"]
            return httpx.Response(200, json=payload)

        if path.endswith("/channels"):
            req_ids = [c for c in params.get("id", "").split(",") if c]
            items = []
            for cid in req_ids:
                meta = channels_meta.get(cid)
                if not meta:
                    continue
                items.append(
                    {
                        "id": cid,
                        "snippet": {
                            "title": meta["title"],
                            "customUrl": f"@{meta['handle']}",
                            "description": meta.get("description", "Clean skincare creator."),
                            "country": "IN",
                        },
                        "statistics": {
                            "subscriberCount": str(meta.get("subs", 40000)),
                            "hiddenSubscriberCount": False,
                        },
                        "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{cid}"}},
                    }
                )
            return httpx.Response(200, json={"items": items})

        if path.endswith("/playlistItems"):
            pl_id = params.get("playlistId", "")
            cid = pl_id.removeprefix("UU_")
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"contentDetails": {"videoId": f"vid_{cid}_{i}"}}
                        for i in range(3)
                    ]
                },
            )

        if path.endswith("/videos"):
            vids = [v for v in params.get("id", "").split(",") if v]
            cid = vids[0].removeprefix("vid_").rsplit("_", 1)[0] if vids else "x"
            meta = channels_meta.get(cid, {})
            views = meta.get("views", 40000)
            likes = meta.get("likes", 2000)
            comments = meta.get("comments", 120)
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": vid,
                            "snippet": {
                                "title": f"Barrier Care Routine {vid}",
                                "description": "Clean skincare routine guide.",
                                "publishedAt": "2026-11-20T10:00:00Z",
                            },
                            "statistics": {
                                "viewCount": str(views),
                                "likeCount": str(likes),
                                "commentCount": str(comments),
                            },
                        }
                        for vid in vids
                    ]
                },
            )

        return httpx.Response(404, json={"error": {"message": "not found"}})

    return handler


def _make_workflow_with_mocks(
    *,
    tmp_path: Path,
    yt_handler,
    llm_side_effect,
    db_name: str = "wf.db",
):
    repo = _make_repo(tmp_path, db_name)
    client = httpx.AsyncClient(transport=httpx.MockTransport(yt_handler))
    adapter = YouTubeSearchAdapter(api_key="AI" + "zaFAKEKEYFAKEKEY1234", http_client=client)
    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=llm_side_effect)

    wf = create_multiagent_workflow(
        research_agent=ResearchAgent(youtube_adapter=adapter, repository=repo, llm_service=fake_llm),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        personalization_agent=PersonalizationAgent(llm_service=fake_llm, repository=repo),
        repository=repo,
        report_out_dir=tmp_path / "reports",
    )
    return wf, repo, client


# ---------------------------------------------------------------------------
# 1. Target met in round 1 -> stops with target_met, no extra search/replan calls
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_loop_stops_after_round_1_when_target_met(tmp_path):
    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_A1": {"handle": "creator_a1", "title": "Creator A1", "subs": 35000, "views": 30000, "likes": 1500},
        "UC_A2": {"handle": "creator_a2", "title": "Creator A2", "subs": 42000, "views": 35000, "likes": 1800},
        "UC_A3": {"handle": "creator_a3", "title": "Creator A3", "subs": 50000, "views": 40000, "likes": 2000},
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels={
            "q1_r1": {"channel_ids": ["UC_A1", "UC_A2"]},
            "q2_r1": {"channel_ids": ["UC_A3"]},
            "q3_r1": {"channel_ids": []},
        },
        channels_meta=channels_meta,
        call_log=calls,
    )

    expand_calls = 0

    async def _llm(*, prompt, schema, system_prompt=None):
        nonlocal expand_calls
        if schema is ExpandedSearchQueries:
            expand_calls += 1
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query="q1_r1", angle="audience_intent"),
                    ExpandedQueryItem(query="q2_r1", angle="concern_or_use_case"),
                    ExpandedQueryItem(query="q3_r1", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Strong skincare fit", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["Ceramides"],
                communication_style="Educational",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Relevant routine.",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Your video fits cleanly.",
                pitch_body=(
                    "Hi there,\n\n"
                    "We are reaching out from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine vid_A1_0" stood out cleanly.\n\n'
                    "Would you be open to a quick reply?\n\n"
                    "Best regards,\nDermaGlow Botanics"
                ),
                call_to_action="Would you be open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 2,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )

    res = out["result"]
    assert expand_calls == 1
    assert sum(1 for p, _ in calls if p.endswith("/search")) == 3
    assert len(out["qualified_creators"]) == 2
    assert res["rounds_used"] == 1
    assert res["stop_reason"] == "target_met"
    assert res["stats"]["rounds_used"] == 1
    assert res["stats"]["stop_reason"] == "target_met"


# ---------------------------------------------------------------------------
# 2. Shortfall -> replan -> target met in round 2; no re-evaluation of round 1 channels; nextPageToken used
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_shortfall_in_round_1_meets_target_in_round_2_no_re_eval_and_uses_next_page(tmp_path):
    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_R1_PASS": {"handle": "r1_pass", "title": "R1 Pass", "subs": 35000, "views": 30000, "likes": 1500},
        "UC_R1_LOW_ER": {"handle": "r1_low_er", "title": "R1 Low ER", "subs": 40000, "views": 50000, "likes": 100, "comments": 5},
        "UC_R1_FAIL_LLM": {"handle": "r1_fail_llm", "title": "R1 Brand", "subs": 45000, "views": 30000, "likes": 1500},
        "UC_R2_PASS_1": {"handle": "r2_pass_1", "title": "R2 Pass 1", "subs": 48000, "views": 35000, "likes": 1800},
        "UC_R2_PASS_2": {"handle": "r2_pass_2", "title": "R2 Pass 2", "subs": 52000, "views": 40000, "likes": 2200},
    }

    def _search_lookup(q, pt):
        if q == "indian skincare honest review" and pt == "":
            return {"channel_ids": ["UC_R1_PASS", "UC_R1_LOW_ER"], "nextPageToken": "PAGE_2_HIGHEST"}
        if q == "indian skincare honest review" and pt == "PAGE_2_HIGHEST":
            return {"channel_ids": ["UC_R1_PASS", "UC_R2_PASS_1"]}
        if q == "ceramide barrier guide" and pt == "":
            return {"channel_ids": ["UC_R1_FAIL_LLM"], "nextPageToken": "PAGE_2_LOW"}
        if q == "sensitive skin serum" and pt == "":
            return {"channel_ids": []}
        if q == "indian skincare beginner tips" and pt == "":
            return {"channel_ids": ["UC_R1_FAIL_LLM", "UC_R2_PASS_2"]}
        return {"channel_ids": []}

    handler = _build_multiround_youtube_handler(
        query_to_channels={k: _search_lookup for k in (
            "indian skincare honest review",
            "ceramide barrier guide",
            "sensitive skin serum",
            "indian skincare beginner tips",
            "bakuchiol routine india",
            "fragrance free moisturizer guide",
        )},
        channels_meta=channels_meta,
        call_log=calls,
    )

    eval_prompts: list[str] = []
    replan_prompts: list[str] = []
    outreach_calls_during_search: list[int] = []
    expand_calls = 0

    async def _llm(*, prompt, schema, system_prompt=None):
        nonlocal expand_calls
        if schema is ExpandedSearchQueries:
            expand_calls += 1
            if expand_calls == 1:
                return ExpandedSearchQueries(
                    queries=[
                        ExpandedQueryItem(query="indian skincare honest review", angle="audience_intent"),
                        ExpandedQueryItem(query="ceramide barrier guide", angle="concern_or_use_case"),
                        ExpandedQueryItem(query="sensitive skin serum", angle="product_or_attribute"),
                    ]
                )
            replan_prompts.append(prompt)
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query="indian skincare beginner tips", angle="audience_intent"),
                    ExpandedQueryItem(query="DermaGlow Botanics routine", angle="concern_or_use_case"),  # contains brand -> stripped
                    ExpandedQueryItem(query="bakuchiol routine india", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            eval_prompts.append(prompt)
            if "r1_fail_llm" in prompt:
                return NicheRelevanceAssessment(relevance_score=2.5, reasoning="Brand promo", channel_type="brand_or_business")
            return NicheRelevanceAssessment(relevance_score=8.9, reasoning="Great creator", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            outreach_calls_during_search.append(len(calls))
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["Ceramides"],
                communication_style="Clear",
                brand_alignment_score=8.6,
                brand_safety_flag=False,
                anchor_reasoning="Strong fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Your video fits cleanly.",
                pitch_body=(
                    "Hi there,\n\n"
                    "We are reaching out from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out cleanly.\n\n'
                    "Would you be open to a quick reply?\n\n"
                    "Best regards,\nDermaGlow Botanics"
                ),
                call_to_action="Would you be open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 3,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )

    res = out["result"]
    assert res["rounds_used"] == 2
    assert res["stop_reason"] == "target_met"
    assert len(out["qualified_creators"]) == 3
    assert {c.platform_id for c in out["qualified_creators"]} == {"UC_R1_PASS", "UC_R2_PASS_1", "UC_R2_PASS_2"}

    # Round 1 evaluated UC_R1_PASS and UC_R1_FAIL_LLM via LLM (UC_R1_LOW_ER deterministic fail).
    # Round 2 evaluated ONLY UC_R2_PASS_1 and UC_R2_PASS_2 via LLM -> total 4 eval LLM calls, NEVER re-evaluating Round 1!
    assert len(eval_prompts) == 4
    assert sum(1 for p in eval_prompts if "r1_pass" in p) == 1
    assert sum(1 for p in eval_prompts if "r1_fail_llm" in p) == 1
    assert sum(1 for p in eval_prompts if "r2_pass_1" in p) == 1
    assert sum(1 for p in eval_prompts if "r2_pass_2" in p) == 1

    # Replan prompt received prior query yields and shortfall counts; round 2 queries differ & contain no brand name
    assert len(replan_prompts) == 1
    assert "indian skincare honest review" in replan_prompts[0]
    assert "low_engagement" in replan_prompts[0]
    r1_queries = {q["query"] for q in res["rounds"][0]["queries"]}
    r2_queries = {q["query"] for q in res["rounds"][1]["queries"]}
    assert r1_queries.isdisjoint(r2_queries)
    assert all("dermaglow" not in q.lower() for q in r2_queries)

    # nextPageToken of highest-yield query ("indian skincare honest review" -> PAGE_2_HIGHEST) was requested
    page_tokens = [p.get("pageToken") for path, p in calls if path.endswith("/search") and p.get("pageToken")]
    assert "PAGE_2_HIGHEST" in page_tokens
    assert "PAGE_2_LOW" not in page_tokens

    # Accumulated stats equal sum of round stats
    assert res["stats"]["candidates_found"] == sum(r["candidates_found"] for r in res["rounds"])
    assert res["stats"]["in_follower_range"] == sum(r["in_follower_range"] for r in res["rounds"])
    assert res["stats"]["examined_for_content"] == sum(r["examined_for_content"] for r in res["rounds"])
    assert res["total_quota_units_used"] == sum(r["quota_units_used"] for r in res["rounds"])

    # Content/outreach ran ONLY after all search calls completed
    assert len(outreach_calls_during_search) == 3
    assert all(cnt == len(calls) for cnt in outreach_calls_during_search)


# ---------------------------------------------------------------------------
# 3. Stops at max_rounds & writes rounds / stop_reason / Next Actions in reports
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_loop_stops_at_max_rounds_and_reports_next_actions(tmp_path):
    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_M1": {"handle": "m1", "title": "M1", "subs": 35000, "views": 30000, "likes": 1500},
        "UC_M2": {"handle": "m2", "title": "M2", "subs": 40000, "views": 35000, "likes": 1600},
        "UC_M3": {"handle": "m3", "title": "M3", "subs": 45000, "views": 40000, "likes": 1700},
    }
    round_queries = {
        1: ["q1_a", "q1_b", "q1_c"],
        2: ["q2_a", "q2_b", "q2_c"],
        3: ["q3_a", "q3_b", "q3_c"],
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels={
            "q1_a": {"channel_ids": ["UC_M1"]},
            "q2_a": {"channel_ids": ["UC_M2"]},
            "q3_a": {"channel_ids": ["UC_M3"]},
        },
        channels_meta=channels_meta,
        call_log=calls,
    )

    expand_round = 0

    async def _llm(*, prompt, schema, system_prompt=None):
        nonlocal expand_round
        if schema is ExpandedSearchQueries:
            expand_round += 1
            qs = round_queries[expand_round]
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query=qs[0], angle="audience_intent"),
                    ExpandedQueryItem(query=qs[1], angle="concern_or_use_case"),
                    ExpandedQueryItem(query=qs[2], angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Good", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["SPF"],
                communication_style="Clear",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Nice video.",
                pitch_body=(
                    "Hi there,\n\nWe are from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out.\n\n'
                    "Open to a quick reply?\n\nBest regards,\nDermaGlow Botanics"
                ),
                call_to_action="Open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 5,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 2,
                }
            }
        )

    res = out["result"]
    assert res["rounds_used"] == 2
    assert res["stop_reason"] == "max_rounds"
    assert len(res["rounds"]) == 2
    assert len(out["qualified_creators"]) == 2
    assert sum(1 for p, _ in calls if p.endswith("/search")) == 6  # Never ran round 3!

    rep_data = build_run_report_data(out, repo=repo)
    assert rep_data["rounds_used"] == 2
    assert rep_data["stop_reason"] == "max_rounds"
    assert rep_data["total_quota_units_used"] > 0
    assert len(rep_data["rounds"]) == 2
    md = render_markdown_report(rep_data)
    assert "max_rounds" in md
    assert "Next Actions" in md


# ---------------------------------------------------------------------------
# 4. Stops on quota budget before exceeding QUOTA_GUARD_LIMIT
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_loop_stops_on_quota_budget(tmp_path, monkeypatch):
    import orchestrator.graph as graph_mod
    import agents.research_agent as ra_mod
    import tools.youtube_search as yt_mod

    monkeypatch.setattr(yt_mod, "QUOTA_GUARD_LIMIT", 500)
    monkeypatch.setattr(ra_mod, "QUOTA_GUARD_LIMIT", 500)
    monkeypatch.setattr(graph_mod, "QUOTA_GUARD_LIMIT", 500)

    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_Q1": {"handle": "q1_chan", "title": "Q1 Chan", "subs": 35000, "views": 30000, "likes": 1500},
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels={"q1_only": {"channel_ids": ["UC_Q1"]}},
        channels_meta=channels_meta,
        call_log=calls,
    )

    async def _llm(*, prompt, schema, system_prompt=None):
        if schema is ExpandedSearchQueries:
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query="q1_only", angle="audience_intent"),
                    ExpandedQueryItem(query="q2_empty", angle="concern_or_use_case"),
                    ExpandedQueryItem(query="q3_empty", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Good", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["SPF"],
                communication_style="Clear",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Nice video.",
                pitch_body=(
                    "Hi there,\n\nWe are from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out.\n\n'
                    "Open to a quick reply?\n\nBest regards,\nDermaGlow Botanics"
                ),
                call_to_action="Open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 5,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )

    res = out["result"]
    assert res["rounds_used"] == 1
    assert res["stop_reason"] == "quota_budget"
    assert sum(1 for p, _ in calls if p.endswith("/search")) == 3  # Stopped before round 2


# ---------------------------------------------------------------------------
# 5. Stops when a round yields no new candidates
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_loop_stops_on_no_new_candidates(tmp_path):
    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_DUP": {"handle": "dup_chan", "title": "Dup Chan", "subs": 35000, "views": 30000, "likes": 1500},
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels={
            "r1_q1": {"channel_ids": ["UC_DUP"]},
            "r2_q1": {"channel_ids": ["UC_DUP"]},
        },
        channels_meta=channels_meta,
        call_log=calls,
    )

    expand_round = 0
    eval_calls = 0

    async def _llm(*, prompt, schema, system_prompt=None):
        nonlocal expand_round, eval_calls
        if schema is ExpandedSearchQueries:
            expand_round += 1
            prefix = f"r{expand_round}"
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query=f"{prefix}_q1", angle="audience_intent"),
                    ExpandedQueryItem(query=f"{prefix}_q2", angle="concern_or_use_case"),
                    ExpandedQueryItem(query=f"{prefix}_q3", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            eval_calls += 1
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Good", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["SPF"],
                communication_style="Clear",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Nice video.",
                pitch_body=(
                    "Hi there,\n\nWe are from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out.\n\n'
                    "Open to a quick reply?\n\nBest regards,\nDermaGlow Botanics"
                ),
                call_to_action="Open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 5,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )

    res = out["result"]
    assert res["rounds_used"] == 2
    assert res["stop_reason"] == "no_new_candidates"
    assert eval_calls == 1  # UC_DUP evaluated only in round 1
    assert sum(1 for p, _ in calls if p.endswith("/channels")) == 1  # Round 2 did not re-fetch channels
    assert len(out["qualified_creators"]) == 1


# ---------------------------------------------------------------------------
# 6. Fixture source never loops (rounds=1, stop_reason=fixture_source)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fixture_source_never_loops(tmp_path):
    repo = _make_repo(tmp_path, "fix.db")
    wf = create_multiagent_workflow(repository=repo)
    out = await wf.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean skincare",
                "product_category": "Skincare",
                "target_niche": "Indian skincare",
                "target_creator_count": 10,
                "data_source": "fixture",
                "delivery_mode": "mock",
                "max_search_rounds": 3,
            }
        }
    )
    res = out["result"]
    assert res["rounds_used"] == 1
    assert res["stop_reason"] == "fixture_source"
    assert len(res["rounds"]) == 1


# ---------------------------------------------------------------------------
# 7. Replan query-generation failure uses labelled HEURISTIC_FALLBACK with unused modifiers
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_replan_failure_uses_labelled_heuristic_fallback_with_unused_modifiers(tmp_path):
    from agents.research_agent import REPLAN_HEURISTIC_MODIFIERS

    repo = _make_repo(tmp_path, "replan_fb.db")
    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=RuntimeError("429 Too Many Requests Bearer sk-FAKE12345"))
    r_agent = ResearchAgent(repository=repo, llm_service=fake_llm)

    from models.schemas import BrandBrief

    brief = BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean skincare",
        product_category="Skincare",
        target_niche="Indian skincare",
        target_country="India",
    )
    prev_details = [
        {"query": "Indian skincare", "angle": "audience_intent", "new_unique_channels": 2, "next_page_token": "TOK_1"},
        {"query": "Indian skincare review", "angle": "concern_or_use_case", "new_unique_channels": 1, "next_page_token": None},
        {"query": "Indian skincare routine", "angle": "product_or_attribute", "new_unique_channels": 0, "next_page_token": None},
    ]
    specs, q_src, q_reason, page_reqs = await r_agent.replan_search_queries(
        brief=brief,
        previous_query_details=prev_details,
        shortfall_reason_counts={"low_engagement": 4, "below_min_followers": 6},
        consumed_page_tokens=set(),
    )

    assert q_src == "HEURISTIC_FALLBACK"
    assert q_reason is not None and "sk-FAKE12345" not in q_reason
    assert len(specs) == 3
    queries = [s["query"] for s in specs]
    assert "Indian skincare review" not in queries
    assert "Indian skincare routine" not in queries
    assert any(mod in " ".join(queries).lower() for mod in REPLAN_HEURISTIC_MODIFIERS)
    assert page_reqs == [{"query": "Indian skincare", "page_token": "TOK_1"}]


# ---------------------------------------------------------------------------
# 8. Quota estimate matches mocked call counts for 1, 2, and 3 rounds + CLI breakdown
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("n_rounds", [1, 2, 3])
async def test_quota_estimate_matches_mocked_call_counts_for_1_2_3_rounds(tmp_path, n_rounds):
    from tools.youtube_search import estimate_youtube_quota

    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        f"UC_R{r}_{i}": {"handle": f"r{r}_{i}", "title": f"R{r} {i}", "subs": 40000, "views": 35000, "likes": 1800}
        for r in range(1, n_rounds + 1)
        for i in range(2)
    }
    query_map = {
        f"r{r}_q1": {"channel_ids": [f"UC_R{r}_0", f"UC_R{r}_1"]}
        for r in range(1, n_rounds + 1)
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels=query_map,
        channels_meta=channels_meta,
        call_log=calls,
    )

    expand_idx = 0

    async def _llm(*, prompt, schema, system_prompt=None):
        nonlocal expand_idx
        if schema is ExpandedSearchQueries:
            expand_idx += 1
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query=f"r{expand_idx}_q1", angle="audience_intent"),
                    ExpandedQueryItem(query=f"r{expand_idx}_q2", angle="concern_or_use_case"),
                    ExpandedQueryItem(query=f"r{expand_idx}_q3", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Good", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["SPF"],
                communication_style="Clear",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Nice video.",
                pitch_body=(
                    "Hi there,\n\nWe are from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out.\n\n'
                    "Open to a quick reply?\n\nBest regards,\nDermaGlow Botanics"
                ),
                call_to_action="Open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": n_rounds * 2,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )

    res = out["result"]
    assert res["rounds_used"] == n_rounds
    est = estimate_youtube_quota(num_queries=3, channels_count=2, expected_survivors=2, rounds=n_rounds)
    actual_search = sum(1 for p, _ in calls if p.endswith("/search"))
    actual_channels = sum(1 for p, _ in calls if p.endswith("/channels"))
    actual_pl = sum(1 for p, _ in calls if p.endswith("/playlistItems"))
    actual_vid = sum(1 for p, _ in calls if p.endswith("/videos"))

    assert est["search_list_calls"] == actual_search
    assert est["channels_list_calls"] == actual_channels
    assert est["playlist_items_calls"] == actual_pl
    assert est["videos_list_calls"] == actual_vid
    assert res["total_quota_units_used"] == est["total_units"]


def test_demo_run_estimate_quota_shows_multi_round_worst_case_and_per_round_breakdown():
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "demo_run.py"), "--source", "live", "--max-creators", "5", "--estimate-quota"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "333" in proc.stdout
    assert "Round 1" in proc.stdout
    assert "Round 2" in proc.stdout
    assert "Round 3" in proc.stdout
    assert "WORST-CASE" in proc.stdout.upper()


# ---------------------------------------------------------------------------
# 9. Resume safety (no double counting) + manifest & docs checks
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_loop_resume_safety_no_double_counting_and_manifest_docs(tmp_path):
    manifest = yaml.safe_load((ROOT_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["version"] == "1.0.3"
    inputs_by_name = {i["name"]: i for i in manifest["inputs"]}
    assert "max_search_rounds" in inputs_by_name
    assert inputs_by_name["max_search_rounds"]["type"] == "number"
    assert inputs_by_name["max_search_rounds"]["default"] == 2
    assert "1 to 3" in inputs_by_name["max_search_rounds"]["label"]
    decisions = (ROOT_DIR / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "MAX_SEARCH_ROUNDS" in decisions
    assert "max_search_rounds" in readme

    calls: list[tuple[str, dict[str, str]]] = []
    channels_meta = {
        "UC_S1": {"handle": "s1", "title": "S1", "subs": 40000, "views": 35000, "likes": 1800, "description": "Email: s1@creator.invalid"},
    }
    handler = _build_multiround_youtube_handler(
        query_to_channels={"s1_q1": {"channel_ids": ["UC_S1"]}},
        channels_meta=channels_meta,
        call_log=calls,
    )

    async def _llm(*, prompt, schema, system_prompt=None):
        if schema is ExpandedSearchQueries:
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query="s1_q1", angle="audience_intent"),
                    ExpandedQueryItem(query="s1_q2", angle="concern_or_use_case"),
                    ExpandedQueryItem(query="s1_q3", angle="product_or_attribute"),
                ]
            )
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Good", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name=None,
                own_brand_signal="none",
                dominant_themes=["Skincare"],
                recurring_subjects=["SPF"],
                communication_style="Clear",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Fit",
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collaboration idea: DermaGlow Botanics x your skincare content",
                personalized_hook="Nice video.",
                pitch_body=(
                    "Hi there,\n\nWe are from DermaGlow Botanics.\n\n"
                    'Your video "Barrier Care Routine" stood out.\n\n'
                    "Open to a quick reply?\n\nBest regards,\nDermaGlow Botanics"
                ),
                call_to_action="Open to a quick reply?",
            )
        raise AssertionError(schema)

    wf, _repo, client = _make_workflow_with_mocks(tmp_path=tmp_path, yt_handler=handler, llm_side_effect=_llm)
    async with client:
        out = await wf.ainvoke(
            {
                "inputs": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_creator_count": 1,
                    "data_source": "live",
                    "delivery_mode": "mock",
                    "max_search_rounds": 3,
                }
            }
        )
        # Re-invoking finalized state preserves counts without re-running or double-counting
        out_resumed = await wf.ainvoke(
            {
                **out,
                "inputs": {**out["inputs"], "approvals": [{"draft_id": out["outreach_drafts"][0].draft_id, "status": "APPROVED"}]},
            }
        )

    assert out["result"]["stats"]["candidates_found"] == 1
    assert out["result"]["rounds_used"] == 1
    assert out_resumed["result"]["stats"]["simulated_sent"] == 1
