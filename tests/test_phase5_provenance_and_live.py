"""TDD tests for Phase 5: network isolation, secret hygiene, SIMULATED_SENT, provenance, live YouTube errors, pitch grammar, and reporting."""

import json
import logging
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest
import yaml

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput
from conftest import fake_secret as make_fake_secret
from agents.evaluation_agent import EvaluationAgent, EvaluationInput
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import LLMPitchDraft, PersonalizationAgent, PersonalizationInput
from agents.research_agent import ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    EmailStatus,
    EngagementMetrics,
    PersonalizedOutreachDraft,
    Platform,
)
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import MockSender
from services.llm_service import LLMService
from tools.email_sender import EmailSender
from tools.youtube_search import YouTubeSearchAdapter


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def p5_repo(tmp_path):
    db_path = str(tmp_path / "phase5_test.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    return CreatorRepository(db_conn=conn)


def _brief() -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
        target_creator_count=5,
    )


# ------------------------------------------------------------------------------
# A. Real external sockets blocked in pytest
# ------------------------------------------------------------------------------

def test_external_sockets_are_blocked_by_conftest():
    with pytest.raises(RuntimeError, match="Network calls are disabled"):
        socket.create_connection(("8.8.8.8", 443), timeout=1)


# ------------------------------------------------------------------------------
# B. Secret hygiene across state, SQLite, logs, exceptions, and out/ reports
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_secret_youtube_key_never_leaks_anywhere(p5_repo, tmp_path, caplog, monkeypatch):
    fake_secret = make_fake_secret("FAKE-" + "KEY-", "FAKEFAKEFAKE123")
    caplog.set_level(logging.DEBUG)

    # Simulate YouTube 403 and Timeout whose exception messages include ?key=FAKE-KEY...
    async def mock_get_403(self, url, params=None, **kwargs):
        raise httpx.HTTPStatusError(
            f"Client error '403 Forbidden' for url 'https://www.googleapis.com/youtube/v3/search?key={fake_secret}&q=skincare'",
            request=httpx.Request("GET", f"https://www.googleapis.com/youtube/v3/search?key={fake_secret}"),
            response=httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}]}}),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get_403)

    workflow = create_multiagent_workflow(repository=p5_repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "SecretCheck Brand",
                "brand_description": "Testing secret hygiene on live API error",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "data_source": "live",
                "youtube_api_key": fake_secret,
            }
        }
    )

    # 1. Removed from state["inputs"] after research_node
    assert "youtube_api_key" not in final_state.get("inputs", {})

    # 2. Not in result, corpus, or any state field
    assert fake_secret not in json.dumps(final_state.get("result"), default=str)
    assert fake_secret not in json.dumps(final_state.get("corpus"), default=str)
    assert fake_secret not in str(final_state)

    # 3. Not in any SQLite table
    with p5_repo.db.session() as conn:
        for tbl in ("creators", "evaluations", "content_intelligence", "campaigns", "outreach_messages", "execution_logs"):
            rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()
            for row in rows:
                assert fake_secret not in str(dict(row)), f"Secret leaked in SQLite table {tbl}"

    # 4. Not in captured logs
    assert fake_secret not in caplog.text

    # 5. Not in saved out/*.json or out/*.md
    from utils.reporting import write_run_reports

    json_path, md_path = write_run_reports(final_state, p5_repo, out_dir=tmp_path, show_emails=False)
    assert fake_secret not in json_path.read_text(encoding="utf-8")
    assert fake_secret not in md_path.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------
# C. Manifest budget_usd and timeout_seconds
# ------------------------------------------------------------------------------

def test_manifest_declares_budget_usd_and_timeout_seconds():
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text(encoding="utf-8"))
    rt = manifest["runtime"]
    assert "budget_usd" in rt
    assert 0.10 <= float(rt["budget_usd"]) <= 50.0
    assert 300 <= int(rt["timeout_seconds"]) <= 28800


# ------------------------------------------------------------------------------
# D. SIMULATED_SENT vs SENT in mock mode
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mock_delivery_records_simulated_sent_and_zero_real_sent(p5_repo):
    sender = MockSender()
    c1 = Creator(
        id="c_sim_1",
        platform=Platform.YOUTUBE,
        platform_id="c_sim_1",
        handle="simcreator",
        title="Sim Creator",
        url="https://youtube.com/@simcreator",
        follower_count=25000,
        email="sim@creator.invalid",
        email_status=EmailStatus.FOUND_PUBLIC,
        data_source="FIXTURE_DATA",
    )
    p5_repo.upsert_creator(c1)
    draft = PersonalizedOutreachDraft(
        draft_id="d_sim_1",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email=c1.email,
        subject_line="Collab idea for Sim: DermaGlow Botanics",
        pitch_body="Pitch body text long enough to validate cleanly here.",
        personalized_hook="Your video highlighted skincare routines with 25,000 views.",
        referenced_anchor_title="Skincare Routine",
        referenced_anchor_url="https://youtube.com/watch?v=sim1",
        call_to_action="Interested in a sample?",
    )

    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=p5_repo)
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_sim",
            drafts=[draft],
            creators=[c1],
            approval_actions=[ApprovalRecord(draft_id=draft.draft_id, creator_id=c1.id, status=ApprovalStatus.APPROVED)],
        )
    )

    assert out.sent_count == 0
    assert out.simulated_sent_count == 1
    assert out.batches[0].delivery_status == "SIMULATED_SENT"

    # Full graph check in mock mode
    workflow = create_multiagent_workflow(repository=p5_repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
                "approvals": [],
            }
        }
    )
    # Approve all via GRAVITY_ANSWERS or explicit approvals in a second run
    assert final_state["result"]["stats"]["sent"] == 0
    assert "SIMULATED, no email left this machine" in final_state["result"]["summary"]


@pytest.mark.asyncio
async def test_mock_approval_full_graph_yields_sent_zero_and_simulated_sent_n(p5_repo, monkeypatch):
    monkeypatch.setenv("GRAVITY_ANSWERS", json.dumps({"Approve outreach drafts?": "approve_all"}))
    workflow = create_multiagent_workflow(repository=p5_repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
            }
        }
    )
    stats = final_state["result"]["stats"]
    assert stats["sent"] == 0
    assert stats["simulated_sent"] == len(final_state["outreach_drafts"])
    assert stats["simulated_sent"] >= 1
    assert "SIMULATED, no email left this machine" in final_state["result"]["summary"]


# ------------------------------------------------------------------------------
# E. Provenance & full stats consistency
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_provenance_banner_and_all_20_stats_consistent_with_records(p5_repo, monkeypatch):
    monkeypatch.setenv("GRAVITY_ANSWERS", json.dumps({"Approve outreach drafts?": "approve_all"}))
    workflow = create_multiagent_workflow(repository=p5_repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
            }
        }
    )

    result = final_state["result"]
    assert result["data_source"] == "FIXTURE_DATA"
    assert result["source_banner"] == "FIXTURE DEMO - NOT REAL CREATORS"
    for row in result["qualified_leads"]:
        assert row["data_source"] == "FIXTURE_DATA"
    for card in result["outreach_drafts"]:
        assert card["data_source"] == "FIXTURE_DATA"
        assert "reasoning_source" in card

    stats = result["stats"]
    batches = final_state["outreach_batches"]
    discovered = final_state["discovered_creators"]
    evaluated = final_state["evaluated_creators"]
    qualified = final_state["qualified_creators"]
    review = final_state["review_creators"]
    rejected = final_state["rejected_creators"]
    reports = final_state["content_reports"]
    drafts = final_state["outreach_drafts"]

    expected_keys = {
        "api_results_count",
        "fixture_results_count",
        "discovered",
        "evaluated",
        "qualified",
        "review",
        "rejected",
        "emails_found",
        "content_profiles",
        "drafts",
        "approved",
        "simulated_sent",
        "sent",
        "failed",
        "pending",
        "manual_dm",
        "blocked_unauthorized",
        "blocked_fixture_data",
        "llm_decisions_count",
        "heuristic_decisions_count",
    }
    assert expected_keys.issubset(stats.keys())

    assert stats["api_results_count"] == sum(1 for c in discovered if c.data_source == "LIVE_API")
    assert stats["fixture_results_count"] == sum(1 for c in discovered if c.data_source == "FIXTURE_DATA")
    assert stats["discovered"] == len(discovered)
    assert stats["evaluated"] == len(evaluated)
    assert stats["qualified"] == len(qualified)
    assert stats["review"] == len(review)
    assert stats["rejected"] == len(rejected)
    assert stats["emails_found"] == sum(1 for c in qualified if c.email_status == EmailStatus.FOUND_PUBLIC)
    assert stats["content_profiles"] == len(reports)
    assert stats["drafts"] == len(drafts)
    assert stats["approved"] == sum(1 for b in batches if b["approval_status"] == "APPROVED")
    assert stats["simulated_sent"] == sum(1 for b in batches if b["delivery_status"] == "SIMULATED_SENT")
    assert stats["sent"] == sum(1 for b in batches if b["delivery_status"] == "SENT")
    assert stats["pending"] == sum(1 for b in batches if b["delivery_status"] == "PENDING_APPROVAL")
    assert stats["manual_dm"] == sum(1 for b in batches if b["delivery_status"] == "MANUAL_DM_REQUIRED")
    assert stats["blocked_unauthorized"] == sum(1 for b in batches if b["delivery_status"] == "BLOCKED_UNAUTHORIZED")
    assert stats["blocked_fixture_data"] == sum(1 for b in batches if b["delivery_status"] == "BLOCKED_FIXTURE_DATA")


# ------------------------------------------------------------------------------
# F. scripts/demo_run.py --source live without key exits non-zero
# ------------------------------------------------------------------------------

def test_demo_run_source_live_without_key_exits_nonzero():
    env = {k: v for k, v in os.environ.items() if k != "YOUTUBE_API_KEY"}
    env["YOUTUBE_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "scripts/demo_run.py", "--source", "live"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + proc.stderr).lower()
    assert "youtube_api_key" in combined


# ------------------------------------------------------------------------------
# G. YouTube failure modes (mocked HTTP) never fall back silently in live mode
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_youtube_live_403_quota_exceeded_returns_error_never_fixture(p5_repo, monkeypatch):
    async def mock_get(self, url, params=None, **kwargs):
        return httpx.Response(
            403,
            json={"error": {"errors": [{"reason": "quotaExceeded", "message": "Quota exceeded"}]}},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    adapter = YouTubeSearchAdapter(api_key="FAKE-KEY-123")
    agent = ResearchAgent(youtube_adapter=adapter, repository=p5_repo)
    out = await agent.run(ResearchInput(query="skincare", force_fixture=False))

    assert out.creators == []
    assert out.data_source == "LIVE_API"
    assert out.fixture_results_count == 0
    assert out.error is not None and "quotaExceeded" in out.error
    assert "FAKE-KEY-123" not in out.error


@pytest.mark.asyncio
async def test_youtube_live_400_invalid_key_returns_error_never_fixture(p5_repo, monkeypatch):
    async def mock_get(self, url, params=None, **kwargs):
        return httpx.Response(
            400,
            json={"error": {"errors": [{"reason": "keyInvalid", "message": "API key not valid"}]}},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    adapter = YouTubeSearchAdapter(api_key="FAKE-KEY-400")
    agent = ResearchAgent(youtube_adapter=adapter, repository=p5_repo)
    out = await agent.run(ResearchInput(query="skincare", force_fixture=False))

    assert out.creators == []
    assert out.data_source == "LIVE_API"
    assert out.error is not None and "400" in out.error
    assert "FAKE-KEY-400" not in out.error


@pytest.mark.asyncio
async def test_youtube_live_timeout_returns_error_never_fixture(p5_repo, monkeypatch):
    async def mock_get(self, url, params=None, **kwargs):
        raise httpx.ReadTimeout(
            "Timed out requesting https://www.googleapis.com/youtube/v3/search?key=FAKE-KEY-TO",
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    adapter = YouTubeSearchAdapter(api_key="FAKE-KEY-TO")
    agent = ResearchAgent(youtube_adapter=adapter, repository=p5_repo)
    out = await agent.run(ResearchInput(query="skincare", force_fixture=False))

    assert out.creators == []
    assert out.data_source == "LIVE_API"
    assert out.error is not None and "timed out" in out.error.lower()
    assert "FAKE-KEY-TO" not in out.error


@pytest.mark.asyncio
async def test_youtube_live_empty_results_returns_empty_not_fixture(p5_repo, monkeypatch):
    async def mock_get(self, url, params=None, **kwargs):
        return httpx.Response(200, json={"items": []}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    adapter = YouTubeSearchAdapter(api_key="FAKE-KEY-EMPTY")
    agent = ResearchAgent(youtube_adapter=adapter, repository=p5_repo)
    out = await agent.run(ResearchInput(query="obscure niche", force_fixture=False))

    assert out.creators == []
    assert out.data_source == "LIVE_API"
    assert out.fixture_results_count == 0
    assert out.error is None


@pytest.mark.asyncio
async def test_youtube_live_hidden_subscribers_and_duplicate_channel_ids(p5_repo, monkeypatch):
    async def mock_get(self, url, params=None, **kwargs):
        if "/search" in str(url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"snippet": {"channelId": "UC_DUP_1"}},
                        {"snippet": {"channelId": "UC_DUP_1"}},
                        {"snippet": {"channelId": "UC_HIDDEN_2"}},
                    ]
                },
                request=httpx.Request("GET", url),
            )
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "UC_DUP_1",
                        "snippet": {"title": "Dup Channel", "customUrl": "@dupch", "description": "Skincare"},
                        "statistics": {"subscriberCount": "25000", "hiddenSubscriberCount": False},
                    },
                    {
                        "id": "UC_DUP_1",
                        "snippet": {"title": "Dup Channel", "customUrl": "@dupch", "description": "Skincare"},
                        "statistics": {"subscriberCount": "25000", "hiddenSubscriberCount": False},
                    },
                    {
                        "id": "UC_HIDDEN_2",
                        "snippet": {"title": "Hidden Sub Channel", "customUrl": "@hiddensch", "description": "Beauty"},
                        "statistics": {"hiddenSubscriberCount": True},
                    },
                ]
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)
    adapter = YouTubeSearchAdapter(api_key="FAKE-KEY-OK")
    creators, attr = await adapter.search_creators("skincare", force_fixture=False)

    assert "LIVE_API" in attr
    assert [c.platform_id for c in creators] == ["UC_DUP_1", "UC_HIDDEN_2"]
    assert creators[1].follower_count is None


# ------------------------------------------------------------------------------
# H. Pitch quality: no ER in pitch text & clean grammar
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pitch_contains_no_engagement_rate_and_no_broken_fragments(p5_repo):
    brief = _brief()
    r_out = await ResearchAgent(repository=p5_repo).run(
        ResearchInput(query=brief.target_niche, target_count=5, force_fixture=True)
    )
    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured.side_effect = RuntimeError("429 rate limit")

    e_out = await EvaluationAgent(llm_service=failing_llm, repository=p5_repo).run(
        EvaluationInput(brand_brief=brief, candidates=r_out.creators)
    )
    ci_out = await ContentIntelligenceAgent(llm_service=failing_llm, repository=p5_repo).run(
        ContentIntelligenceInput(creators=e_out.passed, brand_brief=brief)
    )
    p_out = await PersonalizationAgent(llm_service=failing_llm, repository=p5_repo).run(
        PersonalizationInput(brand_brief=brief, creators=e_out.passed, content_reports=ci_out.reports, campaign_id="camp_h")
    )

    for draft in p_out.drafts:
        combined = f"{draft.subject_line}\n{draft.personalized_hook}\n{draft.pitch_body}\n{draft.call_to_action}"
        assert "engagement" not in combined.lower()
        assert "%" not in combined
        assert not re.search(r",\s*especially\s+[^,]+,\s*(?:feels|shows|makes)\b", combined, re.IGNORECASE)
        assert ".." not in combined


# ------------------------------------------------------------------------------
# I. Reports out/*.json & out/*.md with email redaction and .gitignore
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reports_written_with_redacted_emails_and_gitignore(p5_repo, tmp_path):
    from utils.reporting import redact_email, write_run_reports

    assert redact_email("collab@priyaglows.invalid") == "c***@priyaglows.invalid"
    assert redact_email("UNAVAILABLE") == "UNAVAILABLE"

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "out/" in gitignore

    workflow = create_multiagent_workflow(repository=p5_repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow Botanics",
                "brand_description": "Clean ayurvedic skincare formulating bakuchiol and ceramides",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "delivery_mode": "mock",
                "data_source": "fixture",
            }
        }
    )

    json_path, md_path = write_run_reports(final_state, p5_repo, out_dir=tmp_path, show_emails=False)
    assert json_path.exists() and md_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    json_text = json_path.read_text(encoding="utf-8")

    assert "FIXTURE DEMO - NOT REAL CREATORS" in md_text
    assert "c***@priyaglows.invalid" in md_text
    assert "collab@priyaglows.invalid" not in md_text
    assert "collab@priyaglows.invalid" not in json_text

    json_path_full, md_path_full = write_run_reports(final_state, p5_repo, out_dir=tmp_path, show_emails=True)
    assert "collab@priyaglows.invalid" in md_path_full.read_text(encoding="utf-8")
