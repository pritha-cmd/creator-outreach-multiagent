"""Phase 5.9 TDD suite: wording honesty, link classification, LIMITATIONS.md, niche neutrality, decision-consistent reasons, competitor promotion, test_recipient_email, and per-draft review."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput, ContentSemanticAnalysis
from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
from agents.outreach_agent import ApprovalAndOutreachAgent, OutreachInput
from agents.research_agent import ExpandedQueryItem, ExpandedSearchQueries, ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
from models.schemas import (
    ApprovalRecord,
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
from orchestrator.graph import create_multiagent_workflow
from outreach.senders import GravityGmailSender
from services.llm_service import LLMService
from tools.contact_extractor import extract_contact_info
from utils.reporting import build_run_report_data, render_markdown_report


def _footwear_brief() -> BrandBrief:
    return BrandBrief(
        brand_name="StrideLab Athletics",
        brand_description="Lightweight breathable running shoes engineered for humid road marathons",
        product_category="Footwear",
        target_niche="Indian marathon & running gear",
        target_country="India",
        min_followers=10000,
        max_followers=150000,
        min_engagement_rate=2.0,
        target_creator_count=3,
    )


def _footwear_creator(
    cid: str = "fw_sample_j",
    title: str = "Sample Creator J",
    description: str = "Marathon gear tests. Product finder tool: https://sample-creator-j.example.com/en/product-finder | IG: https://instagram.com/sample_creator_j",
    email: str | None = "hello@sample-creator-j.invalid",
) -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle="sample_creator_j",
        title=title,
        url="https://youtube.com/@sample_creator_j",
        follower_count=52000,
        description=description,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source="LIVE_API",
        metrics=EngagementMetrics(views_based_er=4.5, subscriber_based_er=3.9, sample_video_count=5),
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
                "id": "v_fw1",
                "title": "Carbon Plate vs Daily Trainer Comparison",
                "url": "https://www.youtube.com/watch?v=v_fw1",
                "description": "Race day review. Collabs page: https://sample-creator-j.example.com/work-with",
                "view_count": 48000,
                "likes": 2100,
                "comments": 140,
            }
        ],
    )


# ---------------------------------------------------------------------------
# Item 1: Wording honesty ("Name (model-inferred)", never "Verified Name")
# ---------------------------------------------------------------------------
def test_report_labels_model_inferred_name_and_avoids_verified_name():
    cr = _footwear_creator()
    rep = ContentIntelligenceReport(
        creator_id=cr.id,
        display_name="Jordan",
        dominant_themes=["Marathon Shoe Reviews"],
        recurring_subjects=["Carbon Plate Trainers"],
        communication_style="Data-driven running gear testing",
        brand_alignment_score=8.8,
        anchor_content=ContentAnchor(
            content_id="v_fw1",
            title="Carbon Plate vs Daily Trainer Comparison",
            url="https://www.youtube.com/watch?v=v_fw1",
        ),
        reasoning_source="LLM",
    )
    report_data = build_run_report_data(
        {
            "brand_brief": _footwear_brief(),
            "discovered_creators": [cr],
            "evaluated_creators": [cr],
            "qualified_creators": [cr],
            "content_reports": {cr.id: rep},
            "outreach_drafts": [],
            "outreach_batches": [],
            "result": {"stats": {"pending": 0}},
        }
    )
    md = render_markdown_report(report_data)
    assert "Verified Name" not in md
    assert "Name (model-inferred)" in md


# ---------------------------------------------------------------------------
# Item 2: Contact link classification (tool URL -> other_links, never manual_contact_options)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_contact_link_classification_separates_tool_into_other_links(tmp_path):
    from tools.contact_extractor import classify_contact_link

    assert classify_contact_link("https://sample-creator-j.example.com/en/product-finder", "link") == "other"
    assert classify_contact_link("https://sample-creator-j.example.com/work-with", "link") == "contact"
    assert classify_contact_link("https://instagram.com/sample_creator_j", "instagram") == "contact"
    assert classify_contact_link("https://beacons.ai/sample_creator_j", "link") == "contact"
    assert classify_contact_link("https://linkin.bio/sample_creator_j", "link") == "contact"

    extracted = extract_contact_info(
        "Product finder: https://sample-creator-j.example.com/en/product-finder | Collabs: https://sample-creator-j.example.com/work-with",
        source_label="channel_description",
    )
    assert any("work-with" in o["value"] for o in extracted.social_links_with_sources)
    assert not any("product-finder" in o["value"] for o in extracted.social_links_with_sources)
    assert any("product-finder" in o["value"] for o in extracted.other_links)

    db = DatabaseConnection(str(tmp_path / "links.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    cr = _footwear_creator(
        email=None,
        description="Tool: https://sample-creator-j.example.com/en/product-finder | IG: https://instagram.com/sample_creator_j",
    )
    en_out = await CreatorEnrichmentAgent(repository=repo).run(EnrichmentInput(creators=[cr]))
    enriched = en_out.enriched_creators[0]

    assert any("instagram.com/sample_creator_j" in o["value"] for o in enriched.manual_contact_options)
    assert not any("product-finder" in o["value"] for o in enriched.manual_contact_options)
    assert any("product-finder" in o["value"] for o in enriched.other_links)

    rep_data = build_run_report_data(
        {
            "brand_brief": _footwear_brief(),
            "discovered_creators": [enriched],
            "evaluated_creators": [enriched],
            "qualified_creators": [enriched],
            "result": {
                "qualified_leads": [
                    {
                        "creator": enriched.title,
                        "handle": f"@{enriched.handle}",
                        "email": "UNAVAILABLE",
                        "email_status": "UNAVAILABLE",
                        "manual_contact_options": enriched.manual_contact_options,
                        "other_links": enriched.other_links,
                    }
                ],
                "stats": {},
            },
        }
    )
    md = render_markdown_report(rep_data)
    assert "website (not confirmed as a contact page)" in md
    assert "https://sample-creator-j.example.com/en/product-finder" in md


# ---------------------------------------------------------------------------
# Item 3: LIMITATIONS.md documents exact channels.list parts & captcha limitation
# ---------------------------------------------------------------------------
def test_limitations_md_documents_channels_list_parts_and_about_captcha():
    lim_path = ROOT_DIR / "LIMITATIONS.md"
    assert lim_path.exists()
    text = lim_path.read_text(encoding="utf-8").lower()
    assert "snippet" in text
    assert "statistics" in text
    assert "contentdetails" in text
    assert "captcha" in text


# ---------------------------------------------------------------------------
# Item 4: Niche neutrality (product_or_attribute angle + zero skincare words in footwear heuristic/report)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_footwear_heuristic_pipeline_and_report_contain_zero_skincare_terms(tmp_path):
    skincare_terms = (
        "skincare",
        "ceramide",
        "bakuchiol",
        "ayurved",
        "serum",
        "sunscreen",
        "moisturizer",
        "barrier",
    )
    db = DatabaseConnection(str(tmp_path / "footwear.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401 No Key"))

    brief = _footwear_brief()
    cr = _footwear_creator(
        title="Stride Men's Running Reviews",
        description="Honest road running shoe tests and cushioning breakdowns for marathoners.",
        email=None,
    )
    # Test Research heuristic angle naming
    r_out = await ResearchAgent(llm_service=failing_llm, repository=repo).run(
        ResearchInput(
            query=brief.target_niche,
            brand_name=brief.brand_name,
            product_category=brief.product_category,
            force_fixture=True,
        )
    )
    assert "product_or_attribute" in {qd["angle"] for qd in r_out.query_details}

    # Test Content + Personalization heuristic paths with footwear creator + footwear brief
    ci_out = await ContentIntelligenceAgent(llm_service=failing_llm, repository=repo).run(
        ContentIntelligenceInput(creators=[cr], brand_brief=brief)
    )
    from agents.personalization_agent import PersonalizationAgent, PersonalizationInput

    p_out = await PersonalizationAgent(llm_service=failing_llm, repository=repo).run(
        PersonalizationInput(brand_brief=brief, creators=[cr], content_reports=ci_out.reports)
    )
    rep_data = build_run_report_data(
        {
            "brand_brief": brief,
            "discovered_creators": [cr],
            "evaluated_creators": [cr],
            "qualified_creators": [cr],
            "content_reports": ci_out.reports,
            "outreach_drafts": p_out.drafts,
            "outreach_batches": [],
            "queries_used": r_out.queries_used,
            "query_details": r_out.query_details,
            "result": {"stats": {"pending": len(p_out.drafts)}},
        }
    )
    full_blob = (json.dumps(rep_data, default=str) + "\n" + render_markdown_report(rep_data)).lower()
    for term in skincare_terms:
        assert term not in full_blob, f"Unexpected skincare term '{term}' in footwear report"


# ---------------------------------------------------------------------------
# Item 5: Reason text follows final decision (FAIL never carries 'requires manual review')
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fail_decision_reason_list_never_contains_requires_manual_review(tmp_path):
    db = DatabaseConnection(str(tmp_path / "reasons.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(
        return_value=NicheRelevanceAssessment(
            relevance_score=2.5,
            reasoning="Off-topic aggregator channel.",
            channel_type="unclear",
        )
    )
    cand = DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC_FAIL_UNCL",
        handle="offtopic_hub",
        title="Random Compilation Hub",
        url="https://youtube.com/@offtopic_hub",
        follower_count=35000,
        description="Clips compilation",
        recent_content_samples=[{"title": "Clip 1", "url": "https://youtube.com/watch?v=c1", "view_count": 10000, "likes": 450, "comments": 30}],
        data_source="LIVE_API",
    )
    out = await EvaluationAgent(llm_service=fake_llm, repository=repo).run(
        EvaluationInput(brand_brief=_footwear_brief(), candidates=[cand])
    )
    ev = out.evaluated_creators[0].evaluation
    assert ev.classification == QualificationCategory.FAIL
    assert not any("requires manual review" in r.lower() for r in ev.rejection_reasons)


# ---------------------------------------------------------------------------
# Item 6: Competitor promotion note (no auto-routing; surfaced in report & review prompt)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_promotes_competitors_note_stays_qualified_and_appears_in_report_and_prompt(tmp_path):
    db = DatabaseConnection(str(tmp_path / "promo.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(
        return_value=ContentSemanticAnalysis(
            display_name="Jordan",
            own_brand_signal="none",
            promotes_competitors="likely",
            promotion_evidence="Nike Alphafly 3 Sponsored Review (https://www.youtube.com/watch?v=v_fw1)",
            dominant_themes=["Marathon Shoe Reviews"],
            recurring_subjects=["Race Shoes"],
            communication_style="Honest runner testing",
            brand_alignment_score=8.4,
        )
    )
    cr = _footwear_creator()
    ci_out = await ContentIntelligenceAgent(llm_service=fake_llm, repository=repo).run(
        ContentIntelligenceInput(creators=[cr], brand_brief=_footwear_brief())
    )
    rep = ci_out.reports[cr.id]
    assert rep.promotes_competitors == "likely"
    assert "Nike Alphafly" in (rep.promotion_evidence or "")

    # Heuristic fallback sets promotes_competitors == "none"
    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401"))
    heur_out = await ContentIntelligenceAgent(llm_service=failing_llm, repository=repo).run(
        ContentIntelligenceInput(creators=[cr], brand_brief=_footwear_brief())
    )
    assert heur_out.reports[cr.id].promotes_competitors == "none"

    rep_data = build_run_report_data(
        {
            "brand_brief": _footwear_brief(),
            "discovered_creators": [cr],
            "evaluated_creators": [cr],
            "qualified_creators": [cr],
            "content_reports": {cr.id: rep},
            "outreach_drafts": [],
            "result": {"stats": {}},
        }
    )
    md = render_markdown_report(rep_data)
    assert "Nike Alphafly 3 Sponsored Review" in md


# ---------------------------------------------------------------------------
# Item 7: test_recipient_email safety mode (0, 1, 3 drafts, no original email leak in Gmail args)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("num_drafts", [0, 1, 3])
async def test_test_recipient_email_mode_routes_all_approved_drafts_safely(tmp_path, num_drafts):
    manifest = yaml.safe_load((ROOT_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    inputs_by_name = {item["name"]: item for item in manifest["inputs"]}
    assert "test_recipient_email" in inputs_by_name
    assert inputs_by_name["test_recipient_email"]["type"] == "email"
    assert inputs_by_name["test_recipient_email"]["required"] is False

    db = DatabaseConnection(str(tmp_path / f"test_recip_{num_drafts}.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    tool_calls: list[dict] = []

    async def fake_gmail_send(payload: dict):
        tool_calls.append(dict(payload))
        return json.dumps({"successful": True, "data": {"id": f"msg_{len(tool_calls)}", "labelIds": ["SENT"]}})

    fake_tool = SimpleNamespace(ainvoke=AsyncMock(side_effect=fake_gmail_send))

    async def fake_loader():
        return {"gmail_send": fake_tool}

    sender = GravityGmailSender(tools_loader=fake_loader)
    agent = ApprovalAndOutreachAgent(email_sender=sender, repository=repo)

    creators = []
    drafts = []
    approvals = []
    orig_emails = []
    for i in range(num_drafts):
        orig_email = f"creator{i}@secretdomain{i}.org"
        orig_emails.append(orig_email)
        c = _footwear_creator(cid=f"c_{i}", email=orig_email)
        repo.upsert_creator(c)
        creators.append(c)
        d = PersonalizedOutreachDraft(
            draft_id=f"d_{i}",
            creator_id=c.id,
            recipient_name=c.title,
            recipient_email=orig_email,
            subject_line=f"Collab idea #{i}",
            pitch_body=f"Hi there,\n\nWe love your running test #{i}.\n\nOpen to a quick reply?\n\nBest,\nStrideLab",
            personalized_hook="...",
            referenced_anchor_title="Carbon Plate vs Daily Trainer Comparison",
            referenced_anchor_url="https://www.youtube.com/watch?v=v_fw1",
            call_to_action="Open to a quick reply?",
            tone="warm",
        )
        drafts.append(d)
        approvals.append(ApprovalRecord(draft_id=d.draft_id, creator_id=c.id, status=ApprovalStatus.APPROVED))

    tester_addr = "tester@mycompany.org"
    out = await agent.run(
        OutreachInput(
            campaign_id="camp_test_recip",
            drafts=drafts,
            creators=creators,
            approval_actions=approvals,
            test_recipient_email=tester_addr,
        )
    )

    assert len(tool_calls) == num_drafts
    assert out.test_sent_count == num_drafts
    assert out.sent_count == 0
    for i, call_payload in enumerate(tool_calls):
        assert call_payload["recipient_email"] == tester_addr
        assert call_payload["subject"].startswith("[TEST - would go to ")
        assert "test" in call_payload["body"].lower()
        assert "no creator was contacted" in call_payload["body"].lower()
        for orig in orig_emails:
            assert orig not in json.dumps(call_payload)
        assert not repo.is_creator_contacted("youtube", creators[i].platform_id)


# ---------------------------------------------------------------------------
# Item 8: Per-draft gravity.ask review (unattended default, mixed approve/reject + reason, idempotent resume)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_per_draft_gravity_ask_mixed_decisions_rejection_reason_and_idempotent_resume(tmp_path, monkeypatch):
    import orchestrator.graph as graph_mod

    db = DatabaseConnection(str(tmp_path / "per_draft.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    c0 = _footwear_creator(cid="c0", title="Jordan Runner", email="jordan@sample-run.invalid")
    c1 = _footwear_creator(cid="c1", title="Meera Pace", email="meera@run.org")
    c0.metrics = EngagementMetrics(views_based_er=4.5, sample_video_count=5)
    c1.metrics = EngagementMetrics(views_based_er=4.8, sample_video_count=5)

    # Run 1: unattended / default answer -> keep_pending, 0 sends
    def _unattended_ask(prompt, options=None, default=None):
        return default or (options[0] if options else "")

    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=_unattended_ask))

    from agents.research_agent import ResearchOutput

    class _StubRes(ResearchAgent):
        async def run(self, input_data):
            return ResearchOutput(
                creators=[
                    DiscoveredCreator(platform=Platform.YOUTUBE, platform_id="UC_0", handle="jordan_run", title="Jordan Runner", url="https://youtube.com/@jordan_run", follower_count=40000, description="desc", recent_content_samples=[{"id": "v0", "title": "Shoe Test 0", "url": "https://www.youtube.com/watch?v=v0", "view_count": 30000, "likes": 1400, "comments": 80}], data_source="LIVE_API"),
                    DiscoveredCreator(platform=Platform.YOUTUBE, platform_id="UC_1", handle="meera", title="Meera Pace", url="https://youtube.com/@meera", follower_count=45000, description="desc", recent_content_samples=[{"id": "v1", "title": "Shoe Test 1", "url": "https://www.youtube.com/watch?v=v1", "view_count": 32000, "likes": 1500, "comments": 90}], data_source="LIVE_API"),
                ],
                total_found=2,
                source_attribution="LIVE_API",
                data_source="LIVE_API",
                api_results_count=2,
                search_query="running",
            )

    fake_llm = create_autospec(LLMService, instance=True)

    async def _gen(*, prompt, schema, system_prompt=None):
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Fit", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name="Jordan",
                own_brand_signal="none",
                promotes_competitors="possible",
                promotion_evidence="Spotted competitor review",
                dominant_themes=["Footwear"],
                recurring_subjects=["Running"],
                communication_style="Clear",
                brand_alignment_score=8.8,
            )
        if schema is graph_mod.PersonalizedOutreachDraft.__class__ or "LLMPitchDraft" in schema.__name__:
            from agents.personalization_agent import LLMPitchDraft
            title = "Shoe Test 0" if "Shoe Test 0" in prompt else "Shoe Test 1"
            return LLMPitchDraft(
                subject_line="Collab idea for Jordan: StrideLab Athletics",
                personalized_hook=f'Your video "{title}" tests cushioning cleanly.',
                pitch_body=f'Hi Jordan,\n\nI am reaching out from StrideLab Athletics.\n\nYour video "{title}" stood out cleanly.\n\nOpen to a quick reply?\n\nBest regards,\nStrideLab Team',
                call_to_action="Open to a quick reply?",
                reasoning_source="LLM",
            )
        raise AssertionError(schema)

    fake_llm.generate_structured = AsyncMock(side_effect=_gen)
    send_spy = AsyncMock()
    wf = create_multiagent_workflow(
        research_agent=_StubRes(repository=repo),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        enrichment_agent=CreatorEnrichmentAgent(repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        repository=repo,
    )
    res_default = await wf.ainvoke({"inputs": {"brand_name": "StrideLab Athletics", "brand_description": "Running shoes", "product_category": "Footwear", "target_niche": "running gear"}})
    assert res_default["result"]["stats"]["pending"] == 2
    assert res_default["result"]["stats"]["sent"] == 0

    # Mixed approve/reject + reason check + idempotent resume (second pass asks ZERO questions for already-decided drafts)
    asked_prompts: list[tuple[str, list | None, str | None]] = []

    def _mixed_ask(prompt, options=None, default=None):
        asked_prompts.append((prompt, options, default))
        if options is not None:
            # 1st draft -> approve, 2nd draft -> reject
            decision_calls = sum(1 for _, opts, _ in asked_prompts if opts is not None)
            return "approve" if decision_calls == 1 else "reject"
        # Optional rejection reason free-text prompt
        return "Creator recently signed exclusive competitor deal"

    monkeypatch.setattr(graph_mod, "gravity", SimpleNamespace(ask=_mixed_ask))
    from agents.personalization_agent import PersonalizationOutput, PersonalizationAgent

    d_a = PersonalizedOutreachDraft(
        draft_id="perm_d1",
        creator_id=c0.id,
        recipient_name=c0.title,
        recipient_email="jordan@sample-run.invalid",
        subject_line="Sub 1",
        pitch_body="Hi Jordan,\n\nBody 1 citing Shoe Test 0.\n\nOpen to reply?\n\nBest,\nStrideLab",
        personalized_hook="...",
        referenced_anchor_title="Shoe Test 0",
        referenced_anchor_url="https://www.youtube.com/watch?v=v0",
        call_to_action="Open to reply?",
    )
    d_b = PersonalizedOutreachDraft(
        draft_id="perm_d2",
        creator_id=c1.id,
        recipient_name=c1.title,
        recipient_email="meera@run.org",
        subject_line="Sub 2",
        pitch_body="Hi there,\n\nBody 2 citing Shoe Test 1.\n\nOpen to reply?\n\nBest,\nStrideLab",
        personalized_hook="...",
        referenced_anchor_title="Shoe Test 1",
        referenced_anchor_url="https://www.youtube.com/watch?v=v1",
        call_to_action="Open to reply?",
    )

    class _FixedPers(PersonalizationAgent):
        async def run(self, input_data):
            d_a.creator_id = input_data.creators[0].id
            d_b.creator_id = input_data.creators[1].id
            return PersonalizationOutput(drafts=[d_a, d_b], total_drafted=2, validated_anchors_count=2)

    wf_mixed = create_multiagent_workflow(
        research_agent=_StubRes(repository=repo),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        enrichment_agent=CreatorEnrichmentAgent(repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        personalization_agent=_FixedPers(repository=repo),
        outreach_agent=ApprovalAndOutreachAgent(email_sender=SimpleNamespace(send=send_spy), repository=repo),
        repository=repo,
    )
    res_mixed = await wf_mixed.ainvoke({"inputs": {"brand_name": "StrideLab Athletics", "brand_description": "Running shoes", "product_category": "Footwear", "target_niche": "running gear"}})

    # First pass asked: d1 decision ("approve"), d2 decision ("reject"), d2 reason free-text
    assert len(asked_prompts) == 3
    assert "Name (model-inferred)" in asked_prompts[0][0]
    assert "Spotted competitor review" in asked_prompts[0][0]
    assert asked_prompts[0][1] == ["approve", "reject", "keep_pending"]
    assert asked_prompts[0][2] == "keep_pending"
    assert asked_prompts[2][1] is None  # Free-text reason prompt

    batches = {b["draft_id"]: b for b in res_mixed["outreach_batches"]}
    assert batches["perm_d1"]["approval_status"] == "APPROVED"
    assert batches["perm_d2"]["approval_status"] == "REJECTED"
    assert "exclusive competitor deal" in batches["perm_d2"]["delivery_note"]

    # Simulate resume / re-run of human_review_node on same persisted drafts -> must NOT re-ask!
    asked_before_resume = len(asked_prompts)
    res_resumed = await wf_mixed.ainvoke({"inputs": {"brand_name": "StrideLab Athletics", "brand_description": "Running shoes", "product_category": "Footwear", "target_niche": "running gear"}})
    assert len(asked_prompts) == asked_before_resume  # Zero re-asks!
    batches_resumed = {b["draft_id"]: b for b in res_resumed["outreach_batches"]}
    assert batches_resumed["perm_d1"]["approval_status"] == "APPROVED"
    assert batches_resumed["perm_d2"]["approval_status"] == "REJECTED"
