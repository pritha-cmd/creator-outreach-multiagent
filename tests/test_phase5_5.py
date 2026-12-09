"""Phase 5.5 TDD test suite: execution-log scoping, offer guardrails, decision policy, hook grammar, report hygiene, and CLI checks."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.evaluation_agent import (
    EvaluationAgent,
    EvaluationInput,
    NicheRelevanceAssessment,
)
from conftest import fake_secret
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.personalization_agent import (
    LLMPitchDraft,
    PersonalizationAgent,
    PersonalizationInput,
)
from database.migrations import init_database
from database.repository import CreatorRepository
from database.connection import DatabaseConnection
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    BrandBrief,
    ContentAnchor,
    ContentIntelligenceReport,
    EmailStatus,
    EngagementMetrics,
    OutreachStatus,
    Platform,
    QualificationCategory,
)
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import MockSender
from tools.youtube_search import YouTubeSearchAdapter
from utils.config import get_config
from utils.reporting import build_run_report_data, render_markdown_report


def _make_creator(
    cid: str = "yt_test_1",
    title: str = "Dr. Aarti Skin",
    followers: int = 45000,
    views_er: float | None = 3.5,
    subs_er: float | None = 2.5,
    email: str | None = "aarti@example.invalid",
    data_source: str = "FIXTURE_DATA",
) -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle=cid,
        title=title,
        url=f"https://www.youtube.com/@{cid}",
        follower_count=followers,
        description="Indian skincare & ceramides education.",
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source=data_source,
        metrics=EngagementMetrics(
            avg_views_recent=18000,
            views_based_er=views_er,
            subscriber_based_er=subs_er,
        ),
        recent_content_samples=[
            {
                "title": "Minimal Ceramide Barrier Repair Routine",
                "url": "https://www.youtube.com/watch?v=abc123",
                "view_count": 42000,
                "likes": 1800,
                "comments": 140,
            }
        ],
    )


def _make_brief(collaboration_offer: str | None = None) -> BrandBrief:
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
        collaboration_offer=collaboration_offer,
    )


def _make_report(cid: str) -> ContentIntelligenceReport:
    return ContentIntelligenceReport(
        creator_id=cid,
        dominant_themes=["barrier repair", "ceramides"],
        recurring_subjects=["bakuchiol", "sunscreen"],
        communication_style="Calm clinical explainer",
        anchor_content=ContentAnchor(
            content_id="abc123",
            title="Minimal Ceramide Barrier Repair Routine",
            url="https://www.youtube.com/watch?v=abc123",
            view_count=42000,
            like_count=1800,
            comment_count=140,
            key_topics=["ceramides", "barrier"],
        ),
        brand_alignment_score=8.5,
        reasoning_source="LLM",
    )


# ---------------------------------------------------------------------------
# Item 1: Execution-log scoping to current campaign_id
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_execution_logs_scoped_to_current_campaign_across_two_runs(tmp_path):
    db_path = tmp_path / "shared_runs.db"
    db = DatabaseConnection(str(db_path))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    workflow = create_multiagent_workflow(repository=repo)
    base_inputs = {
        "brand_name": "DermaGlow",
        "brand_description": "Clean ceramide skincare",
        "product_category": "Skincare",
        "target_niche": "Indian skincare",
        "target_country": "India",
        "min_followers": 10000,
        "max_followers": 100000,
        "min_engagement_rate": 2.0,
        "target_creator_count": 3,
        "data_source": "fixture",
        "delivery_mode": "mock",
        "interactive": False,
    }

    state_1 = await workflow.ainvoke({"inputs": base_inputs})
    state_2 = await workflow.ainvoke({"inputs": base_inputs})

    cid_1 = state_1["campaign_id"]
    cid_2 = state_2["campaign_id"]
    assert cid_1 and cid_2 and cid_1 != cid_2

    report_2 = build_run_report_data(state_2, repo=repo)
    logs_2 = report_2["execution_logs"]

    assert len(logs_2) >= 4
    assert all(entry.get("campaign_id") == cid_2 for entry in logs_2)
    assert not any(entry.get("campaign_id") == cid_1 for entry in logs_2)


# ---------------------------------------------------------------------------
# Item 2: No invented offer terms
# ---------------------------------------------------------------------------
def test_manifest_and_brand_brief_support_optional_collaboration_offer():
    manifest = yaml.safe_load((ROOT_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    inputs = {item["name"]: item for item in manifest["inputs"]}
    assert "collaboration_offer" in inputs
    assert inputs["collaboration_offer"]["type"] == "textarea"
    assert inputs["collaboration_offer"]["required"] is False

    brief_empty = _make_brief(collaboration_offer=None)
    brief_filled = _make_brief(collaboration_offer="Gifted 30ml serum + INR 8,000 flat fee")
    assert brief_empty.collaboration_offer is None
    assert "8,000" in (brief_filled.collaboration_offer or "")


@pytest.mark.parametrize(
    "forbidden_word",
    ["complimentary", "free", "paid", "fee", "creative freedom"],
)
def test_validate_no_invented_offer_terms_rejects_unbacked_commercial_terms(forbidden_word):
    from agents.personalization_agent import validate_no_invented_offer_terms

    violations = validate_no_invented_offer_terms(
        f"We would love to offer a {forbidden_word} arrangement for our launch.",
        collaboration_offer=None,
    )
    assert len(violations) >= 1


@pytest.mark.asyncio
async def test_personalization_heuristic_and_llm_never_invent_offer_terms_when_empty(tmp_path):
    from agents.personalization_agent import validate_no_invented_offer_terms

    db = DatabaseConnection(str(tmp_path / "offer.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    creator = _make_creator()
    report = _make_report(creator.id)
    brief_empty = _make_brief(collaboration_offer=None)

    # 1. Heuristic path (LLM fails)
    failing_llm = MagicMock()
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401 Unauthorized"))
    agent_heur = PersonalizationAgent(llm_service=failing_llm, repository=repo)
    out_heur = await agent_heur.run(
        PersonalizationInput(
            brand_brief=brief_empty,
            creators=[creator],
            content_reports={creator.id: report},
            campaign_id="camp_offer_heur",
        )
    )
    draft_heur = out_heur.drafts[0]
    full_heur = f"{draft_heur.subject_line}\n{draft_heur.personalized_hook}\n{draft_heur.pitch_body}\n{draft_heur.call_to_action}"
    assert validate_no_invented_offer_terms(full_heur, brief_empty.collaboration_offer) == []
    assert any(w in draft_heur.call_to_action.lower() for w in ("reply", "call", "chat"))

    # 2. LLM returns draft with forbidden commercial claims while collaboration_offer is empty
    bad_llm = MagicMock()
    bad_llm.generate_structured = AsyncMock(
        return_value=LLMPitchDraft(
            subject_line="Collab idea for Dr. Aarti: DermaGlow Botanics",
            personalized_hook='Your video "Minimal Ceramide Barrier Repair Routine" shows deep focus on barrier repair.',
            pitch_body=(
                "Hi Dr. Aarti,\n\n"
                "We would love to send you a complimentary review kit with full creative freedom and a paid fee."
            ),
            call_to_action="Want to receive a free product box this week?",
            reasoning_source="LLM",
        )
    )
    agent_llm = PersonalizationAgent(llm_service=bad_llm, repository=repo)
    out_llm = await agent_llm.run(
        PersonalizationInput(
            brand_brief=brief_empty,
            creators=[creator],
            content_reports={creator.id: report},
            campaign_id="camp_offer_llm",
        )
    )
    draft_llm = out_llm.drafts[0]
    full_llm = f"{draft_llm.subject_line}\n{draft_llm.personalized_hook}\n{draft_llm.pitch_body}\n{draft_llm.call_to_action}"
    assert validate_no_invented_offer_terms(full_llm, brief_empty.collaboration_offer) == []


@pytest.mark.asyncio
async def test_personalization_allows_explicit_collaboration_offer_terms(tmp_path):
    db = DatabaseConnection(str(tmp_path / "offer_ok.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    creator = _make_creator()
    report = _make_report(creator.id)
    brief_with_offer = _make_brief(
        collaboration_offer="Complimentary full-size kit plus paid partnership fee with creative freedom"
    )
    llm = MagicMock()
    llm.generate_structured = AsyncMock(
        return_value=LLMPitchDraft(
            subject_line="Collab idea for Dr. Aarti: DermaGlow Botanics",
            personalized_hook='Your video "Minimal Ceramide Barrier Repair Routine" highlights barrier repair.',
            pitch_body=(
                "Hi Dr. Aarti,\n\n"
                "We would love to propose a paid partnership including a complimentary full-size kit with creative freedom."
            ),
            call_to_action="Are you open to a quick reply or call this week?",
            reasoning_source="LLM",
        )
    )
    agent = PersonalizationAgent(llm_service=llm, repository=repo)
    out = await agent.run(
        PersonalizationInput(
            brand_brief=brief_with_offer,
            creators=[creator],
            content_reports={creator.id: report},
            campaign_id="camp_offer_ok",
        )
    )
    assert "complimentary" in out.drafts[0].pitch_body.lower()


# ---------------------------------------------------------------------------
# Item 3: Duplicate prevention vs mock (SIMULATED_SENT never blocks future sends)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_simulated_sent_never_counts_as_contacted_only_real_sent_triggers_duplicate_skip(tmp_path):
    db = DatabaseConnection(str(tmp_path / "dup_mock_vs_real.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    creator = _make_creator(cid="yt_dup_1", email="creator@realdomain.org", data_source="LIVE_API")
    repo.upsert_creator(creator)

    def _draft(did: str):
        from models.schemas import PersonalizedOutreachDraft

        return PersonalizedOutreachDraft(
            draft_id=did,
            creator_id=creator.id,
            recipient_name=creator.title,
            recipient_email=creator.email,
            subject_line=f"Collab idea ({did})",
            pitch_body="Hi Aarti, sharing a concise skincare partnership idea based on your ceramide content.",
            personalized_hook='Your video "Minimal Ceramide Barrier Repair Routine" explores ceramides.',
            referenced_anchor_title="Minimal Ceramide Barrier Repair Routine",
            referenced_anchor_url="https://www.youtube.com/watch?v=abc123",
            call_to_action="Open to a quick reply?",
            tone="warm",
        )

    mock_agent = ApprovalAndOutreachAgent(email_sender=MockSender(), repository=repo)
    for did in ("draft_mock_1", "draft_mock_2"):
        res = await mock_agent.run(
            OutreachInput(
                campaign_id="camp_mock",
                drafts=[_draft(did)],
                creators=[creator],
                approval_actions=[
                    ApprovalRecord(draft_id=did, creator_id=creator.id, status=ApprovalStatus.APPROVED)
                ],
            )
        )
        assert res.batches[0].delivery_status == "SIMULATED_SENT"

    class _FakeRealSender:
        def __init__(self):
            self.calls = 0

        async def send(self, recipient_email, subject, body, approval_status):
            from outreach.senders import SendResult

            self.calls += 1
            return SendResult(
                status="SENT",
                message="Sent cleanly",
                detail={"mode": "gravity"},
            )

    real_sender = _FakeRealSender()
    real_agent = ApprovalAndOutreachAgent(email_sender=real_sender, repository=repo)

    res_real_1 = await real_agent.run(
        OutreachInput(
            campaign_id="camp_real_1",
            drafts=[_draft("draft_real_1")],
            creators=[creator],
            approval_actions=[
                ApprovalRecord(draft_id="draft_real_1", creator_id=creator.id, status=ApprovalStatus.APPROVED)
            ],
        )
    )
    assert res_real_1.batches[0].delivery_status == "SENT"

    res_real_2 = await real_agent.run(
        OutreachInput(
            campaign_id="camp_real_2",
            drafts=[_draft("draft_real_2")],
            creators=[creator],
            approval_actions=[
                ApprovalRecord(draft_id="draft_real_2", creator_id=creator.id, status=ApprovalStatus.APPROVED)
            ],
        )
    )
    assert res_real_2.batches[0].delivery_status == "SKIPPED_DUPLICATE"
    assert real_sender.calls == 1


# ---------------------------------------------------------------------------
# Item 4: demo_run.py LLM handling & describe_llm_configuration
# ---------------------------------------------------------------------------
def test_llm_configuration_banner_and_openrouter_override(monkeypatch):
    from utils.config import SystemConfig, describe_llm_configuration

    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "GRAVITY_RUN_TOKEN", "GRAVITY_LLM_URL", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    info_none = describe_llm_configuration(SystemConfig())
    assert info_none["configured"] is False
    assert "NO LLM CONFIGURED - heuristic only" in info_none["banner"]

    monkeypatch.setenv("OPENROUTER_API_KEY", fake_secret("sk-" + "or-secret", "-FAKEFAKEFAKE9999"))
    monkeypatch.setenv("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
    info_or = describe_llm_configuration(SystemConfig())
    assert info_or["configured"] is True
    assert info_or["provider"] == "openrouter"
    assert info_or["model"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert "sk-or-secret" not in json.dumps(info_or)


def test_demo_run_require_llm_exits_nonzero_when_heuristic_used():
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "demo_run.py"), "--source", "fixture", "--require-llm"],
        capture_output=True,
        text=True,
        env={**dict(__import__("os").environ), "OPENROUTER_API_KEY": "", "OPENAI_API_KEY": "", "GRAVITY_RUN_TOKEN": "", "GRAVITY_LLM_URL": ""},
        timeout=120,
    )
    assert proc.returncode != 0
    combined = proc.stdout + "\n" + proc.stderr
    assert "NO LLM CONFIGURED - heuristic only" in combined


# ---------------------------------------------------------------------------
# Item 5: Live YouTube quota estimate & max-creators CLI flags
# ---------------------------------------------------------------------------
def test_estimate_quota_cli_prints_unit_cost_and_skips_network():
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "demo_run.py"), "--source", "live", "--max-creators", "5", "--estimate-quota"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "333" in proc.stdout


@pytest.mark.asyncio
async def test_live_youtube_api_call_counts_match_quota_estimate():
    from tools.youtube_search import estimate_youtube_quota

    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": {"channelId": f"UC_{i}"}, "snippet": {"channelId": f"UC_{i}", "title": f"Chan {i}"}}
                        for i in range(5)
                    ]
                },
            )
        if request.url.path.endswith("/channels"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": f"UC_{i}",
                            "snippet": {"title": f"Chan {i}", "description": f"Skincare {i}", "country": "IN"},
                            "statistics": {"subscriberCount": "30000", "viewCount": "500000", "videoCount": "40"},
                        }
                        for i in range(5)
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = YouTubeSearchAdapter(api_key="FAKE-KEY", http_client=client)
        creators = await adapter._search_live_api("indian skincare", max_results=5)

    assert len(creators) == 5
    est = estimate_youtube_quota(channels_count=5)
    assert est["search_list_calls"] == sum(1 for p in requested_paths if p.endswith("/search")) == 1
    assert est["channels_list_calls"] == sum(1 for p in requested_paths if p.endswith("/channels")) == 1
    assert est["total_units"] == 111


# ---------------------------------------------------------------------------
# Item 6: Report hygiene (canonical stats, escaped '|', clean approval_status)
# ---------------------------------------------------------------------------
def test_report_hygiene_canonical_stats_escaped_pipes_and_clean_approval_status(tmp_path):
    creator = _make_creator(cid="yt_pipe", title="Clean | Skincare India")
    final_state = {
        "campaign_id": "camp_hygiene",
        "brand_brief": _make_brief(),
        "discovered_creators": [
            DiscoveredCreator(
                platform=Platform.YOUTUBE,
                platform_id="UC_pipe",
                handle="clean_pipe",
                title="Clean | Skincare India",
                url="https://www.youtube.com/@clean_pipe",
                source_url="https://www.youtube.com/channel/UC_pipe",
                follower_count=45000,
                data_source="FIXTURE_DATA",
            )
        ],
        "evaluated_creators": [creator],
        "qualified_creators": [creator],
        "enriched_review_creators": [],
        "rejected_creators": [],
        "content_reports": {creator.id: _make_report(creator.id)},
        "outreach_drafts": [],
        "outreach_batches": [
            {
                "draft_id": "d_1",
                "creator_id": creator.id,
                "creator_name": creator.title,
                "approval_status": ApprovalStatus.PENDING.value,
                "delivery_status": "PENDING_APPROVAL",
                "delivery_note": "Waiting",
            }
        ],
        "result": {
            "summary": "Done.",
            "source_banner": "FIXTURE DEMO - NOT REAL CREATORS",
            "data_source": "FIXTURE_DATA",
            "delivery_mode": "mock",
            "stats": {
                "drafts": 1,
                "pending": 1,
                "manual_dm": 0,
                "emails_found": 1,
                "llm_decisions_count": 0,
                "heuristic_decisions_count": 0,
            },
        },
    }
    report = build_run_report_data(final_state)
    md = render_markdown_report(report)
    assert r"Clean \| Skincare India" in md
    assert "ApprovalStatus." not in md
    assert "enriched_with_email" not in report["stats"]


@pytest.mark.asyncio
async def test_workflow_stats_drops_unused_enriched_with_email_and_renders_clean_approval(tmp_path):
    db = DatabaseConnection(str(tmp_path / "stats_hygiene.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    workflow = create_multiagent_workflow(repository=repo)
    final_state = await workflow.ainvoke(
        {
            "inputs": {
                "brand_name": "DermaGlow",
                "brand_description": "Clean skincare",
                "product_category": "Skincare",
                "target_niche": "Indian skincare",
                "data_source": "fixture",
                "delivery_mode": "mock",
            }
        }
    )
    stats = final_state["result"]["stats"]
    for canonical in ("drafts", "pending", "manual_dm", "emails_found"):
        assert canonical in stats
    assert "enriched_with_email" not in stats
    md = render_markdown_report(build_run_report_data(final_state, repo=repo))
    assert "ApprovalStatus." not in md


# ---------------------------------------------------------------------------
# Item 7: Deterministic Evaluation Decision Policy + docs/DECISIONS.md
# ---------------------------------------------------------------------------
def test_decisions_doc_documents_evaluation_policy():
    from agents.evaluation_agent import LLM_PASS_MIN_SCORE, LLM_REVIEW_MIN_SCORE

    doc_path = ROOT_DIR / "docs" / "DECISIONS.md"
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")
    assert "7.0" in text and "4.0" in text
    assert LLM_PASS_MIN_SCORE == 7.0
    assert LLM_REVIEW_MIN_SCORE == 4.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "followers,views_er,llm_score,expected_cat,expect_eng_reason",
    [
        (9500, 5.0, 9.5, QualificationCategory.FAIL, False),       # below min followers -> FAIL regardless of LLM 9.5
        (150000, 5.0, 9.5, QualificationCategory.FAIL, False),     # above max followers -> FAIL regardless of LLM 9.5
        (40000, 1.4, 9.5, QualificationCategory.FAIL, True),       # ER < 2.0 -> FAIL regardless of LLM 9.5
        (40000, None, 9.5, QualificationCategory.REVIEW, False),   # views ER is None -> REVIEW regardless of LLM 9.5
        (40000, None, 2.0, QualificationCategory.REVIEW, False),   # views ER is None -> REVIEW (never silent FAIL/PASS)
        (40000, 3.5, 3.0, QualificationCategory.FAIL, False),      # qualifying metrics, LLM score 3 -> FAIL
        (40000, 3.5, 5.0, QualificationCategory.REVIEW, False),    # qualifying metrics, LLM score 5 -> REVIEW
        (40000, 3.5, 9.0, QualificationCategory.PASS, False),      # qualifying metrics, LLM score 9 -> PASS
    ],
)
async def test_evaluation_decision_policy_enforces_deterministic_precedence(
    tmp_path, followers, views_er, llm_score, expected_cat, expect_eng_reason
):
    db = DatabaseConnection(str(tmp_path / f"eval_{followers}_{views_er}_{llm_score}.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    mock_llm = MagicMock()
    mock_llm.generate_structured = AsyncMock(
        return_value=NicheRelevanceAssessment(
            relevance_score=llm_score,
            reasoning=f"Synthetic LLM score {llm_score}",
        )
    )

    agent = EvaluationAgent(llm_service=mock_llm, repository=repo)
    if views_er is None:
        samples = []
    else:
        total_views = 10000
        eng_actions = int(round((views_er / 100.0) * total_views))
        samples = [
            {
                "title": "Minimal Ceramide Barrier Repair Routine",
                "url": "https://www.youtube.com/watch?v=abc123",
                "view_count": total_views,
                "likes": eng_actions,
                "comments": 0,
            }
        ]
    candidate = DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC_eval_1",
        handle="eval_test",
        title="Eval Test Creator",
        url="https://www.youtube.com/@eval_test",
        source_url="https://www.youtube.com/channel/UC_eval_1",
        follower_count=followers,
        description="Indian skincare & ceramides education.",
        data_source="FIXTURE_DATA",
        recent_content_samples=samples,
    )
    out = await agent.run(
        EvaluationInput(
            brand_brief=_make_brief(),
            candidates=[candidate],
        )
    )
    res_creator = out.evaluated_creators[0]
    assert res_creator.evaluation.classification == expected_cat
    if expect_eng_reason:
        joined = " ".join(res_creator.evaluation.rejection_reasons).lower()
        assert "engagement" in joined or "er" in joined
    if views_er is None:
        joined = " ".join(res_creator.evaluation.rejection_reasons).lower() + " " + res_creator.evaluation.evidence_summary.lower()
        assert "insufficient" in joined or "hidden" in joined or "unavailable" in joined


# ---------------------------------------------------------------------------
# Item 8: Hook grammar guardrails
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_hook",
    [
        'Your video, "Ceramide Barrier Routine", has reached over 42,000 views.',
        'Your skincare breakdown feels like a strong fit for our audience.',
        'Your channel blends clinical clarity — especially on ceramides, barrier routines, and sunscreen, across every video.',
    ],
)
def test_validate_hook_grammar_catches_bad_patterns(bad_hook):
    from agents.personalization_agent import validate_hook_grammar

    issues = validate_hook_grammar(bad_hook)
    assert len(issues) >= 1


def test_validate_hook_grammar_accepts_clean_hooks():
    from agents.personalization_agent import validate_hook_grammar

    clean = 'Your video "Minimal Ceramide Barrier Repair Routine" has reached 42,000 views with clear step-by-step guidance.'
    assert validate_hook_grammar(clean) == []


@pytest.mark.asyncio
async def test_personalization_post_check_rejects_and_repairs_bad_llm_hook(tmp_path):
    from agents.personalization_agent import validate_hook_grammar

    db = DatabaseConnection(str(tmp_path / "hook_guard.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    creator = _make_creator()
    report = _make_report(creator.id)
    brief = _make_brief()

    captured_prompts: list[str] = []

    async def fake_generate_structured(*, prompt, schema, system_prompt=None, **kwargs):
        captured_prompts.append(prompt)
        return LLMPitchDraft(
            subject_line="Collab idea for Dr. Aarti: DermaGlow Botanics",
            personalized_hook='Your video, "Minimal Ceramide Barrier Repair Routine", feels like a strong fit for our audience.',
            pitch_body=(
                "Hi Dr. Aarti,\n\n"
                "We love how you break down ceramides for your viewers.\n\n"
                "Open to a quick reply this week?"
            ),
            call_to_action="Would you be open to a quick reply this week?",
            reasoning_source="LLM",
        )

    bad_llm = MagicMock()
    bad_llm.generate_structured = AsyncMock(side_effect=fake_generate_structured)

    agent = PersonalizationAgent(llm_service=bad_llm, repository=repo)
    out = await agent.run(
        PersonalizationInput(
            brand_brief=brief,
            creators=[creator],
            content_reports={creator.id: report},
            campaign_id="camp_hook_guard",
        )
    )
    assert "Bad example" in captured_prompts[0] or "BAD:" in captured_prompts[0]
    assert "Good example" in captured_prompts[0] or "GOOD:" in captured_prompts[0]
    hook = out.drafts[0].personalized_hook
    assert validate_hook_grammar(hook) == []
