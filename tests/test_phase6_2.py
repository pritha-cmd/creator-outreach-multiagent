"""Phase 6.2 TDD suite: whole-word offer-term check, allow_real_outreach live-send lock, docs & hygiene checks."""

import asyncio
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import validate_no_invented_offer_terms
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    EmailStatus,
    PersonalizedOutreachDraft,
    Platform,
)
from outreach.senders import GravityGmailSender
from orchestrator.graph import create_multiagent_workflow
from utils.reporting import build_run_report_data, render_markdown_report


# ---------------------------------------------------------------------------
# Item 3: Whole-word offer-term validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "We appreciate your honest feedback on skincare routines.",
        "Achieve a carefree morning routine with gentle hydration.",
        "We really paid attention to how you compared sunscreens.",
        "You have complete freedom of expression when sharing your thoughts.",
        "Our formulas are 100% cruelty-free and paraben-free.",
    ],
)
def test_offer_term_validator_allows_safe_substrings_idioms_and_hyphenated_compounds(text):
    assert validate_no_invented_offer_terms(text, collaboration_offer=None) == []


@pytest.mark.parametrize(
    "text",
    [
        "We would love to send a free sample for you to review.",
        "We pay a fee for dedicated integrations.",
        "Let us discuss a paid collaboration next month.",
        "Can we ship you a complimentary kit?",
        "You will have total creative freedom on this brief.",
    ],
)
def test_offer_term_validator_rejects_actual_unbacked_commercial_terms(text):
    assert len(validate_no_invented_offer_terms(text, collaboration_offer=None)) >= 1


# ---------------------------------------------------------------------------
# Item 4: Live-send lock (allow_real_outreach)
# ---------------------------------------------------------------------------
def _make_outreach_fixtures(tmp_path: Path, data_source: str = "LIVE_API", email: str = "creator@example.org"):
    db = DatabaseConnection(str(tmp_path / f"lock_{data_source}.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    creator = Creator(
        id="cr_1",
        platform=Platform.YOUTUBE,
        platform_id="UC_LIVE_1",
        handle="skincare_creator",
        title="Skincare Creator",
        url="https://youtube.com/@skincare_creator",
        follower_count=30000,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC,
        data_source=data_source,
    )
    repo.upsert_creator(creator)
    draft = PersonalizedOutreachDraft(
        draft_id="d_1",
        creator_id=creator.id,
        recipient_name="Skincare Creator",
        recipient_email=email,
        subject_line="DermaGlow Botanics collaboration",
        pitch_body="Hi there,\n\nEnjoyed your barrier care video.\n\nBest,\nDermaGlow Botanics",
        personalized_hook="Enjoyed your barrier care video.",
        referenced_anchor_title="Barrier Care",
        referenced_anchor_url="https://youtube.com/watch?v=abc",
        call_to_action="Open to a chat?",
        reasoning_source="LLM",
    )
    approval = ApprovalRecord(draft_id="d_1", creator_id=creator.id, status=ApprovalStatus.APPROVED, reviewed_by="Tester")
    return repo, creator, draft, approval


def test_manifest_has_allow_real_outreach_dropdown():
    m = yaml.safe_load((ROOT_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    inputs = {i["name"]: i for i in m["inputs"]}
    assert "allow_real_outreach" in inputs
    assert inputs["allow_real_outreach"]["type"] == "static-dropdown"
    assert inputs["allow_real_outreach"]["options"] == ["no", "yes-send-to-creators"]
    assert inputs["allow_real_outreach"]["default"] == "no"


def test_live_send_lock_blocks_live_unless_explicitly_enabled_and_preserves_mock_and_test(tmp_path):
    # 1. gravity + LIVE_API + no flag -> BLOCKED_REAL_SEND_NOT_ENABLED, 0 Gmail calls
    repo1, cr1, dr1, ap1 = _make_outreach_fixtures(tmp_path / "c1", data_source="LIVE_API")
    gmail_calls_1: list[str] = []

    class _SpyTool:
        def __init__(self, tname: str):
            self.tname = tname

        async def ainvoke(self, args):
            gmail_calls_1.append(self.tname)
            return json.dumps({"id": "msg_1"})

    async def _loader1():
        return {"gmail_send": _SpyTool("gmail.send"), "gmail_draft": _SpyTool("gmail.draft")}

    sender1 = GravityGmailSender(tools_loader=_loader1)
    agent1 = ApprovalAndOutreachAgent(email_sender=sender1, repository=repo1)
    out1 = asyncio.run(
        agent1.run(
            OutreachInput(
                campaign_id="camp_1",
                drafts=[dr1],
                creators=[cr1],
                approval_actions=[ap1],
                test_recipient_email=None,
                data_source="LIVE_API",
                allow_real_outreach="no",
            )
        )
    )
    assert gmail_calls_1 == []
    assert out1.blocked_real_send_count == 1
    assert out1.sent_count == 0
    assert out1.batches[0].delivery_status == "BLOCKED_REAL_SEND_NOT_ENABLED"

    # Next Actions in report must surface blocked_real_send_not_enabled
    md = render_markdown_report(
        build_run_report_data(
            {
                "brand_brief": BrandBrief(
                    brand_name="DermaGlow Botanics",
                    brand_description="Clean skincare",
                    product_category="Skincare",
                    target_niche="Indian skincare",
                ),
                "outreach_drafts": [dr1],
                "outreach_batches": [b.model_dump(mode="json") for b in out1.batches],
                "result": {"stats": {"blocked_real_send_not_enabled": 1}},
            },
            repo=repo1,
        )
    )
    assert "BLOCKED_REAL_SEND_NOT_ENABLED" in md or "allow_real_outreach" in md

    # 2. gravity + LIVE_API + allow_real_outreach="yes-send-to-creators" -> SENT
    repo2, cr2, dr2, ap2 = _make_outreach_fixtures(tmp_path / "c2", data_source="LIVE_API")
    gmail_calls_2: list[str] = []

    class _SpyTool2:
        async def ainvoke(self, args):
            gmail_calls_2.append("gmail.send")
            return json.dumps({"id": "msg_live_ok"})

    async def _loader2():
        return {"gmail_send": _SpyTool2(), "gmail_draft": _SpyTool2()}

    agent2 = ApprovalAndOutreachAgent(email_sender=GravityGmailSender(tools_loader=_loader2), repository=repo2)
    out2 = asyncio.run(
        agent2.run(
            OutreachInput(
                campaign_id="camp_2",
                drafts=[dr2],
                creators=[cr2],
                approval_actions=[ap2],
                test_recipient_email=None,
                data_source="LIVE_API",
                allow_real_outreach="yes-send-to-creators",
            )
        )
    )
    assert gmail_calls_2 == ["gmail.send"]
    assert out2.sent_count == 1

    # 3. gravity + LIVE_API + test_recipient_email + no flag -> TEST_SENT (unaffected)
    repo3, cr3, dr3, ap3 = _make_outreach_fixtures(tmp_path / "c3", data_source="LIVE_API")
    gmail_calls_3: list[tuple[str, str]] = []

    class _SpyTool3:
        async def ainvoke(self, args):
            gmail_calls_3.append(("gmail.send", args.get("recipient_email", "")))
            return json.dumps({"id": "msg_test_ok"})

    async def _loader3():
        return {"gmail_send": _SpyTool3(), "gmail_draft": _SpyTool3()}

    agent3 = ApprovalAndOutreachAgent(email_sender=GravityGmailSender(tools_loader=_loader3), repository=repo3)
    out3 = asyncio.run(
        agent3.run(
            OutreachInput(
                campaign_id="camp_3",
                drafts=[dr3],
                creators=[cr3],
                approval_actions=[ap3],
                test_recipient_email="tester@example.com",
                data_source="LIVE_API",
                allow_real_outreach="no",
            )
        )
    )
    assert gmail_calls_3 == [("gmail.send", "tester@example.com")]
    assert out3.test_sent_count == 1

    # 4. gravity + FIXTURE_DATA + yes flag -> STILL BLOCKED_FIXTURE_DATA, 0 Gmail calls
    repo4, cr4, dr4, ap4 = _make_outreach_fixtures(tmp_path / "c4", data_source="FIXTURE_DATA", email="f@example.invalid")
    gmail_calls_4: list[str] = []

    class _SpyTool4:
        async def ainvoke(self, args):
            gmail_calls_4.append("gmail.send")
            return json.dumps({"id": "msg_nope"})

    async def _loader4():
        return {"gmail_send": _SpyTool4(), "gmail_draft": _SpyTool4()}

    agent4 = ApprovalAndOutreachAgent(email_sender=GravityGmailSender(tools_loader=_loader4), repository=repo4)
    out4 = asyncio.run(
        agent4.run(
            OutreachInput(
                campaign_id="camp_4",
                drafts=[dr4],
                creators=[cr4],
                approval_actions=[ap4],
                test_recipient_email=None,
                data_source="FIXTURE_DATA",
                allow_real_outreach="yes-send-to-creators",
            )
        )
    )
    assert gmail_calls_4 == []
    assert out4.blocked_fixture_count == 1
    assert out4.batches[0].delivery_status == "BLOCKED_FIXTURE_DATA"

    # 5. mock mode + LIVE_API + no flag -> SIMULATED_SENT (unaffected)
    from outreach.senders import MockSender
    repo5, cr5, dr5, ap5 = _make_outreach_fixtures(tmp_path / "c5", data_source="LIVE_API")
    agent5 = ApprovalAndOutreachAgent(email_sender=MockSender(), repository=repo5)
    out5 = asyncio.run(
        agent5.run(
            OutreachInput(
                campaign_id="camp_5",
                drafts=[dr5],
                creators=[cr5],
                approval_actions=[ap5],
                test_recipient_email=None,
                data_source="LIVE_API",
                allow_real_outreach="no",
            )
        )
    )
    assert out5.simulated_sent_count == 1


# ---------------------------------------------------------------------------
# Items 1, 5, 6, 7: Docs, LIMITATIONS, .gitignore, labels.example.csv, LESSONS
# ---------------------------------------------------------------------------
def test_docs_limitations_hygiene_and_gitignore_requirements():
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    readme_lines = readme.splitlines()
    assert len(readme_lines) <= 150
    assert "--input youtube_api_key" not in readme
    assert "allow_real_outreach" in readme
    assert "yes-send-to-creators" in readme
    assert "Retrieved from API" in readme
    assert "Verified from API" not in readme
    assert "designed to persist in gravity.memory when hosted; not yet run hosted" in readme
    assert "YouTube discovery covers 1 platform" not in readme
    assert "evals/gravity_agent" in readme

    # Must not name any real creator handle in public docs or evals/README.md
    labels_path = ROOT_DIR / "evals" / "labels.csv"
    if labels_path.exists():
        import csv

        with labels_path.open("r", encoding="utf-8", newline="") as f:
            labels_handles = {r["handle"].strip().lower() for r in csv.DictReader(f) if (r.get("handle") or "").strip()}
    else:
        labels_handles = set()
    decisions = (ROOT_DIR / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    limitations = (ROOT_DIR / "LIMITATIONS.md").read_text(encoding="utf-8")
    lessons = (ROOT_DIR / "docs" / "LESSONS.md").read_text(encoding="utf-8")
    evals_readme = (ROOT_DIR / "evals" / "README.md").read_text(encoding="utf-8")
    all_docs_lower = (readme + "\n" + decisions + "\n" + limitations + "\n" + lessons + "\n" + evals_readme).lower()
    for handle in labels_handles:
        assert handle not in all_docs_lower

    for banned_word in ("smtp", "OUTREACH_EMAIL_MODE", "MANUAL_VERIFICATION_REQUIRED", "7-agent", "Autonomous"):
        assert banned_word not in limitations

    gi = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        "evals/snapshots/*.json",
        "evals/results/",
        "evals/labels.csv",
        "out/",
        "data/*.db",
        "**/Gravity.agent.md",
        "**/Gravity.getting-started.md",
        "**/problem-to-agent.md",
        "evals/gravity_agent/.venv/",
    ):
        assert pattern in gi

    ex_csv = ROOT_DIR / "evals" / "labels.example.csv"
    assert ex_csv.exists()
    with ex_csv.open("r", encoding="utf-8", newline="") as f:
        ex_rows = list(csv.DictReader(f))
    assert len(ex_rows) == 3

    eval_readme = (ROOT_DIR / "evals" / "README.md").read_text(encoding="utf-8").lower()
    assert "must not be published" in eval_readme or "do not publish" in eval_readme

    assert "What real data changed" in lessons
