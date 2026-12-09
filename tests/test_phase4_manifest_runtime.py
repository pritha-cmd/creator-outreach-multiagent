"""TDD tests for Phase 4: manifest completeness, runtime isolation, and gravity.ask safety."""

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from agents.outreach_agent import ApprovalAndOutreachAgent
from conftest import fake_secret
from agents.personalization_agent import PersonalizationAgent, PersonalizationInput, PersonalizationOutput
from agents.research_agent import ResearchAgent, ResearchInput, ResearchOutput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import DiscoveredCreator
from models.schemas import ApprovalStatus, PersonalizedOutreachDraft, Platform
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import GravityGmailSender
from tools.contact_extractor import extract_contact_info


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def p4_repo(tmp_path):
    db_path = str(tmp_path / "phase4_test.db")
    conn = DatabaseConnection(db_path=db_path)
    init_database(conn)
    return CreatorRepository(db_conn=conn)


def _draft(draft_id: str, creator_id: str, email: str = "creator@example.in") -> PersonalizedOutreachDraft:
    return PersonalizedOutreachDraft(
        draft_id=draft_id,
        creator_id=creator_id,
        recipient_name=f"Creator {creator_id}",
        recipient_email=email,
        subject_line="Collaboration Opportunity with Demo Brand",
        pitch_body="Loved your recent skincare formulation breakdown and would love to partner.",
        personalized_hook="Loved your recent skincare formulation breakdown.",
        referenced_anchor_title="Skincare Routine Video",
        referenced_anchor_url="https://youtube.com/watch?v=abc123",
        call_to_action="Let me know if you are open to collaborating.",
    )


# ------------------------------------------------------------------------------
# 1. Validator false-positive domain literals removed while keeping behavior
# ------------------------------------------------------------------------------

def test_contact_extractor_avoids_tool_like_domain_literals_and_still_blocks():
    src_path = ROOT / "src" / "tools" / "contact_extractor.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for flagged in ("example.com", "github.com", "x.com"):
        assert flagged not in string_literals, f"Flagged literal {flagged} still in AST"

    # Behavior preserved: dummy/platform domains still rejected
    assert extract_contact_info("Reach me at hello@example.com").email is None
    assert extract_contact_info("Reach me at hello@github.com").email is None
    assert extract_contact_info("Reach me at hello@x.com").email is None
    assert extract_contact_info("Business: collab@realcreator.in").email == "collab@realcreator.in"


# ------------------------------------------------------------------------------
# 3. gravity.ask unattended default (keep_pending) & reject-bypass prevention
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gravity_ask_unattended_default_keep_pending_sends_nothing(p4_repo, monkeypatch):
    import orchestrator.graph as graph_mod

    observed_defaults: list[str | None] = []

    def fake_ask(prompt, options=None, default=None):
        observed_defaults.append(default)
        return default  # unattended run receives the declared default

    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=fake_ask))

    send_spy = AsyncMock(return_value={"status": "SENT", "message": "ok", "detail": {"mode": "mock"}})

    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            return PersonalizationOutput(
                drafts=[_draft("unattended_d1", c0.id, "lead@creator.in")],
                total_drafted=1,
                validated_anchors_count=1,
            )

    agent = ApprovalAndOutreachAgent(email_sender=SimpleNamespace(send=send_spy), repository=p4_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalization(repository=p4_repo),
        outreach_agent=agent,
        repository=p4_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Unattended Brand",
                "brand_description": "Testing unattended gravity.ask default keep_pending",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
            }
        }
    )

    assert observed_defaults == ["keep_pending"]
    send_spy.assert_not_awaited()
    assert final_state["result"]["stats"]["sent"] == 0
    assert final_state["result"]["stats"]["pending_approval"] == 1
    assert all(b["approval_status"] == "PENDING" for b in final_state["outreach_batches"])


@pytest.mark.asyncio
async def test_gravity_ask_approve_all_cannot_bypass_existing_rejection(p4_repo, monkeypatch):
    import orchestrator.graph as graph_mod

    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=lambda *a, **kw: "approve_all"))

    send_spy = AsyncMock(return_value={"status": "SENT", "message": "ok", "detail": {"mode": "mock"}})

    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            c1 = input_data.creators[min(1, len(input_data.creators) - 1)]
            d_rej = _draft("pre_rejected_d1", c0.id, "rejected@creator.in")
            d_ok = _draft("fresh_d2", c1.id, "fresh@creator.in")
            # Pre-record d_rej as REJECTED by a human reviewer prior to this resume/pass
            p4_repo.save_outreach_draft("pre_camp", d_rej)
            p4_repo.update_outreach_approval(d_rej.draft_id, ApprovalStatus.REJECTED, "Prior Reviewer", "Do not contact")
            return PersonalizationOutput(drafts=[d_rej, d_ok], total_drafted=2, validated_anchors_count=2)

    agent = ApprovalAndOutreachAgent(email_sender=SimpleNamespace(send=send_spy), repository=p4_repo)
    workflow = create_multiagent_workflow(
        personalization_agent=StubPersonalization(repository=p4_repo),
        outreach_agent=agent,
        repository=p4_repo,
    )

    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Bypass Check Brand",
                "brand_description": "Testing approve_all cannot override prior REJECTED draft",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
            }
        }
    )

    batches = {b["draft_id"]: b for b in final_state["outreach_batches"]}
    assert batches["pre_rejected_d1"]["approval_status"] == "REJECTED"
    assert batches["pre_rejected_d1"]["delivery_status"] == "REJECTED"
    assert batches["fresh_d2"]["approval_status"] == "APPROVED"
    assert batches["fresh_d2"]["delivery_status"] == "SENT"
    assert send_spy.await_count == 1
    assert send_spy.await_args.kwargs["recipient_email"] == "fresh@creator.in"


# ------------------------------------------------------------------------------
# 4. Manifest completeness & input wiring
# ------------------------------------------------------------------------------

def test_manifest_completeness_inputs_tools_approvals_memory():
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text(encoding="utf-8"))
    inputs_by_name = {item["name"]: item for item in manifest["inputs"]}

    assert inputs_by_name["min_engagement_rate"]["type"] == "number"
    assert inputs_by_name["target_creator_count"]["type"] == "number"

    assert inputs_by_name["delivery_mode"]["type"] == "static-dropdown"
    assert inputs_by_name["delivery_mode"]["options"] == ["mock", "gravity"]
    assert inputs_by_name["delivery_mode"]["default"] == "mock"

    assert inputs_by_name["data_source"]["type"] == "static-dropdown"
    assert inputs_by_name["data_source"]["options"] == ["fixture", "live"]
    assert inputs_by_name["data_source"]["default"] == "fixture"

    assert inputs_by_name["youtube_api_key"]["type"] == "secret"
    assert "default" not in inputs_by_name["youtube_api_key"]


@pytest.mark.asyncio
async def test_graph_wires_delivery_mode_data_source_and_secret_key(p4_repo, monkeypatch):
    observed_research_inputs: list[ResearchInput] = []
    observed_gravity_send: list[str] = []

    class SpyResearchAgent(ResearchAgent):
        async def run(self, input_data: ResearchInput):
            observed_research_inputs.append(input_data)
            return ResearchOutput(
                creators=[
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="wire_c1",
                        handle="wirecreator",
                        title="Indian Skincare Clean Beauty Wire Creator",
                        url="https://youtube.com/@wirecreator",
                        description="Indian skincare and clean beauty routines. Business: wire@creator.in",
                        follower_count=30000,
                        recent_content_samples=[
                            {
                                "video_id": "v_wire_1",
                                "title": "Indian Clean Skincare Routine",
                                "url": "https://youtube.com/watch?v=v_wire_1",
                                "views": 10000,
                                "likes": 500,
                                "comments": 40,
                            }
                        ],
                        source_url="https://www.googleapis.com/youtube/v3/channels?id=wire_c1",
                        data_source="LIVE_API",
                    )
                ],
                total_found=1,
                source_attribution="LIVE_API",
                search_query=input_data.query,
            )

    class StubPersonalization(PersonalizationAgent):
        async def run(self, input_data: PersonalizationInput):
            c0 = input_data.creators[0]
            return PersonalizationOutput(
                drafts=[_draft("wire_d1", c0.id, "wire@creator.in")],
                total_drafted=1,
                validated_anchors_count=1,
            )

    async def fake_gravity_send(self, recipient_email, subject, body, approval_status):
        observed_gravity_send.append(recipient_email)
        return SimpleNamespace(status="SENT", message="ok", detail={"mode": "gravity"})

    monkeypatch.setattr(GravityGmailSender, "send", fake_gravity_send)

    workflow = create_multiagent_workflow(
        research_agent=SpyResearchAgent(repository=p4_repo),
        personalization_agent=StubPersonalization(repository=p4_repo),
        repository=p4_repo,
    )

    secret_val = fake_secret("AI" + "za", "FAKEFAKEFAKEFAKEFAKEFAKE1234")
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "Wiring Brand",
                "brand_description": "Testing manifest input wiring into graph nodes",
                "product_category": "Skincare",
                "target_niche": "Indian skincare & clean beauty",
                "data_source": "fixture",
                "delivery_mode": "gravity",
                "youtube_api_key": secret_val,
                "approvals": [{"draft_id": "wire_d1", "status": "APPROVED"}],
            }
        }
    )

    assert len(observed_research_inputs) == 1
    assert observed_research_inputs[0].force_fixture is True
    assert observed_gravity_send == ["wire@creator.in"]
    # Secret must never leak into result or corpus
    assert secret_val not in str(final_state.get("result"))
    assert secret_val not in str(final_state.get("corpus"))


# ------------------------------------------------------------------------------
# 6. Nothing in src/ reads config or dotenv at import time
# ------------------------------------------------------------------------------

def test_no_config_or_dotenv_read_at_import_time():
    code = r"""
import sys
sys.path.insert(0, "src")
import dotenv
import os

calls = []
orig_load_dotenv = dotenv.load_dotenv
def spy_load_dotenv(*a, **kw):
    calls.append(("load_dotenv", a))
    return orig_load_dotenv(*a, **kw)
dotenv.load_dotenv = spy_load_dotenv

orig_getenv = os.getenv
def spy_getenv(key, default=None):
    if key in ("GRAVITY_RUN_TOKEN", "GRAVITY_LLM_URL", "GRAVITY_GATEWAY_URL", "OUTREACH_EMAIL_MODE", "YOUTUBE_API_KEY"):
        calls.append(("os.getenv", key))
    return orig_getenv(key, default)
os.getenv = spy_getenv

import agent
import orchestrator.graph
import outreach.senders
import outreach.memory
import services.llm_service
import tools.youtube_search
import utils.config

assert calls == [], f"Import-time env/config reads detected: {calls}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
