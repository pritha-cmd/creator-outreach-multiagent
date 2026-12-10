"""Phase 5.8 TDD suite: display_name resolution, draft validator + retry, own-brand COI flag, email counts/manual DM options, 3-angle query yield, and report Next Actions."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from agents.content_agent import ContentIntelligenceAgent, ContentIntelligenceInput, ContentSemanticAnalysis
from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
from agents.enrichment_agent import CreatorEnrichmentAgent, EnrichmentInput
from agents.personalization_agent import (
    LLMPitchDraft,
    PersonalizationAgent,
    PersonalizationInput,
)
from agents.research_agent import ExpandedSearchQueries, ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import Creator, DiscoveredCreator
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
from orchestrator.graph import create_multiagent_workflow
from services.llm_service import LLMService
from tools.contact_extractor import extract_contact_info
from tools.youtube_search import YouTubeSearchAdapter
from utils.reporting import build_run_report_data, render_markdown_report


def _brief(brand_name: str = "DermaGlow Botanics", offer: str | None = None) -> BrandBrief:
    return BrandBrief(
        brand_name=brand_name,
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides for sensitive skin",
        product_category="Skincare",
        target_niche="Indian skincare clean beauty",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
        target_creator_count=5,
        collaboration_offer=offer,
    )


def _creator(
    cid: str = "c_sample_a",
    title: str = "Sample Creator A ♥️",
    channel_type: str = "individual_creator",
    email: str | None = None,
    description: str = "Clean skincare routines. IG: https://instagram.com/sample_creator_a",
    anchor_title: str = "My Minimalist Barrier Repair Morning Routine",
    anchor_url: str = "https://www.youtube.com/watch?v=sample_a01",
    sample_desc: str = "Linktree: https://linktr.ee/sample_creator_a",
) -> Creator:
    return Creator(
        id=cid,
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{cid}",
        handle=cid,
        title=title,
        url=f"https://www.youtube.com/@{cid}",
        follower_count=42000,
        description=description,
        email=email,
        email_status=EmailStatus.FOUND_PUBLIC if email else EmailStatus.UNAVAILABLE,
        outreach_status=OutreachStatus.QUALIFIED,
        data_source="LIVE_API",
        metrics=EngagementMetrics(views_based_er=4.2, subscriber_based_er=3.8, sample_video_count=5),
        evaluation=EvaluationResult(
            classification=QualificationCategory.PASS,
            niche_relevance_score=8.7,
            follower_count_fit=True,
            engagement_fit=True,
            channel_type=channel_type,
            reasoning_source="LLM",
        ),
        recent_content_samples=[
            {
                "id": anchor_url.split("v=")[-1],
                "title": anchor_title,
                "url": anchor_url,
                "description": sample_desc,
                "view_count": 38000,
                "likes": 1500,
                "comments": 95,
            }
        ],
    )


def _report_for(
    creator: Creator,
    *,
    display_name: str | None,
    own_brand_signal: str = "none",
    own_brand_evidence: str | None = None,
) -> ContentIntelligenceReport:
    sample = creator.recent_content_samples[0]
    return ContentIntelligenceReport(
        creator_id=creator.id,
        display_name=display_name,
        own_brand_signal=own_brand_signal,
        own_brand_evidence=own_brand_evidence,
        dominant_themes=["barrier repair", "ceramides"],
        recurring_subjects=["bakuchiol", "spf"],
        communication_style="Calm educational creator",
        brand_alignment_score=8.6,
        anchor_content=ContentAnchor(
            content_id=sample["id"],
            title=sample["title"],
            url=sample["url"],
            view_count=sample["view_count"],
        ),
        reasoning_source="LLM",
    )


# ---------------------------------------------------------------------------
# Item 1: Creator display_name resolution (LLM null / "Avery" / "Himi Khandelwal" / heuristic null)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "title,display_name,channel_type,expected_greeting,expected_subj_sub,forbidden_greeting",
    [
        ("Sample Creator A ♥️", None, "individual_creator", "Hi there,", "Collaboration idea: DermaGlow Botanics x your", "Hi Sample,"),
        ("Sample Creator A ♥️", "Avery", "individual_creator", "Hi Avery,", "Collab idea for Avery: DermaGlow Botanics", "Hi Sample,"),
        ("Himi Khandelwal Skincare", "Himi Khandelwal", "individual_creator", "Hi Himi,", "Collab idea for Himi: DermaGlow Botanics", "Hi there,"),
        ("Sample Creator A ♥️", "Avery", "unclear", "Hi there,", "Collaboration idea: DermaGlow Botanics x your", "Hi Avery,"),
    ],
)
async def test_display_name_greeting_and_subject_rules(
    tmp_path, title, display_name, channel_type, expected_greeting, expected_subj_sub, forbidden_greeting
):
    db = DatabaseConnection(str(tmp_path / "names.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    cr = _creator(title=title, channel_type=channel_type)
    rep = _report_for(cr, display_name=display_name)

    fake_llm = create_autospec(LLMService, instance=True)
    first = (display_name.split()[0] if (display_name and channel_type == "individual_creator") else None)
    greeting = f"Hi {first}," if first else "Hi there,"
    subj = (
        f"Collab idea for {first}: DermaGlow Botanics"
        if first
        else "Collaboration idea: DermaGlow Botanics x your Indian skincare clean beauty content"
    )
    fake_llm.generate_structured = AsyncMock(
        return_value=LLMPitchDraft(
            subject_line=subj,
            personalized_hook='Your video "My Minimalist Barrier Repair Morning Routine" explains barrier care clearly.',
            pitch_body=(
                f"{greeting}\n\n"
                "I'm reaching out from DermaGlow Botanics, a clean ayurvedic skincare brand crafting bakuchiol and ceramides.\n\n"
                'Your video "My Minimalist Barrier Repair Morning Routine" fits our calm ingredient-first ethos.\n\n'
                "Would you be open to a quick reply this week?\n\n"
                "Best regards,\n"
                "Partnerships Team at DermaGlow Botanics"
            ),
            call_to_action="Would you be open to a quick reply this week?",
            reasoning_source="LLM",
        )
    )
    agent = PersonalizationAgent(llm_service=fake_llm, repository=repo)
    out = await agent.run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[cr],
            content_reports={cr.id: rep},
            campaign_id="camp_name",
        )
    )
    draft = out.drafts[0]
    assert draft.pitch_body.startswith(expected_greeting)
    assert forbidden_greeting not in draft.pitch_body
    assert expected_subj_sub in draft.subject_line


@pytest.mark.asyncio
async def test_heuristic_content_sets_display_name_none_and_sample_creator_never_greets_title_word(tmp_path):
    db = DatabaseConnection(str(tmp_path / "heur_name.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401 Unauthorized"))

    cr = _creator(title="Sample Creator A ♥️")
    ci_agent = ContentIntelligenceAgent(llm_service=failing_llm, repository=repo)
    ci_out = await ci_agent.run(
        ContentIntelligenceInput(creators=[cr], brand_brief=_brief(), campaign_id="camp_hn")
    )
    rep = ci_out.reports[cr.id]
    assert rep.display_name is None

    p_agent = PersonalizationAgent(llm_service=failing_llm, repository=repo)
    p_out = await p_agent.run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[cr],
            content_reports={cr.id: rep},
            campaign_id="camp_hn",
        )
    )
    draft = p_out.drafts[0]
    assert draft.pitch_body.startswith("Hi there,")
    assert "Hi Sample," not in draft.pitch_body
    assert draft.name_source == "none"


# ---------------------------------------------------------------------------
# Item 2: Draft structure & grounding validator + single retry -> fallback
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "body,should_pass,expected_reason_substr",
    [
        (
            "Hi Avery,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            "We loved how calm your routine videos are.\n\n"
            "Open to a quick reply this week?\n\n"
            "Best regards,\nDermaGlow Team",
            False,
            "anchor",
        ),
        (
            "Hi Avery,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            'Your video "My Minimalist Barrier Repair Morning Routine" fits our clean skincare focus.\n\n'
            "Hope you check us out soon.\n\n"
            "Best regards,\nDermaGlow Team",
            False,
            "cta",
        ),
        (
            "Hi Avery,\n\n"
            "I'm reaching out from DermaGlow Botanics.\n\n"
            'Your video "My Minimalist Barrier Repair Morning Routine" fits our clean skincare focus.\n\n'
            "Would you be open to a quick call next week?",
            False,
            "sign-off",
        ),
        (
            "Hi Avery,\n\n"
            "I'm reaching out from DermaGlow Botanics crafting clean ceramides.\n\n"
            'Your video "My Minimalist Barrier Repair Morning Routine" ♥️ aligns naturally with our audience #skincare.\n\n'
            "Would you be open to a quick reply this week?\n\n"
            "Best regards,\nPartnerships Team at DermaGlow Botanics",
            True,
            "",
        ),
    ],
)
def test_validate_draft_structure_checks_anchor_cta_signoff_and_paragraphs(
    body, should_pass, expected_reason_substr
):
    from agents.personalization_agent import validate_draft_structure

    ok, reasons = validate_draft_structure(
        pitch_body=body,
        anchor_title="My Minimalist Barrier Repair Morning Routine",
        call_to_action="Would you be open to a quick reply?",
        brand_name="DermaGlow Botanics",
        expected_greeting="Hi Avery,",
    )
    assert ok is should_pass
    if not should_pass:
        assert any(expected_reason_substr in r.lower() for r in reasons)


@pytest.mark.asyncio
async def test_personalization_regenerates_once_on_validation_failure_then_falls_back_to_template(tmp_path):
    db = DatabaseConnection(str(tmp_path / "retry.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    cr = _creator(title="Himi Khandelwal Skincare")
    rep = _report_for(cr, display_name="Himi Khandelwal")

    bad_draft = LLMPitchDraft(
        subject_line="Collab idea for Himi: DermaGlow Botanics",
        personalized_hook='Your video "My Minimalist Barrier Repair Morning Routine" stands out.',
        pitch_body="Hi Himi,\n\nWe like your channel.\n\nJust saying hello today!",  # missing anchor, CTA, sign-off
        call_to_action="Hello there!",
        reasoning_source="LLM",
    )

    prompts_seen: list[str] = []

    async def always_bad(*, prompt, schema, system_prompt=None):
        prompts_seen.append(prompt)
        return bad_draft

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(side_effect=always_bad)

    agent = PersonalizationAgent(llm_service=fake_llm, repository=repo)
    out = await agent.run(
        PersonalizationInput(
            brand_brief=_brief(),
            creators=[cr],
            content_reports={cr.id: rep},
            campaign_id="camp_retry",
        )
    )
    assert len(prompts_seen) == 2  # Initial attempt + 1 regeneration retry
    assert "anchor" in prompts_seen[1].lower()
    draft = out.drafts[0]
    assert draft.reasoning_source == "HEURISTIC_FALLBACK"
    assert draft.draft_validation_status == "FAILED_FALLBACK_TO_TEMPLATE"
    assert "My Minimalist Barrier Repair Morning Routine" in draft.pitch_body


# ---------------------------------------------------------------------------
# Item 3: Conflict-of-interest own_brand_signal moves flagged creators out before personalization
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_own_brand_signal_moves_flagged_creator_to_review_and_skips_personalization(tmp_path):
    db = DatabaseConnection(str(tmp_path / "coi.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    clean_cand = DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC_CLEAN",
        handle="clean_skin",
        title="Himi Khandelwal Skincare",
        url="https://youtube.com/@clean_skin",
        follower_count=40000,
        description="Honest skincare reviews. https://instagram.com/himiskin",
        recent_content_samples=[
            {"id": "v_clean", "title": "Best Ceramide Moisturizers Reviewed", "url": "https://www.youtube.com/watch?v=v_clean", "view_count": 30000, "likes": 1500, "comments": 90}
        ],
        data_source="LIVE_API",
    )
    competing_cand = DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC_COMP",
        handle="founder_skin",
        title="Building Skin Brand",
        url="https://youtube.com/@founder_skin",
        follower_count=45000,
        description="Documenting launching my own skincare brand.",
        recent_content_samples=[
            {"id": "v_comp", "title": "Building an Honest Skincare Brand | EP1", "url": "https://www.youtube.com/watch?v=v_comp", "view_count": 50000, "likes": 2200, "comments": 150}
        ],
        data_source="LIVE_API",
    )

    # Heuristic check catches own-brand keywords when LLM unavailable
    failing_llm = create_autospec(LLMService, instance=True)
    failing_llm.generate_structured = AsyncMock(side_effect=RuntimeError("401"))
    ci_heur = ContentIntelligenceAgent(llm_service=failing_llm, repository=repo)
    heur_out = await ci_heur.run(
        ContentIntelligenceInput(
            creators=[_creator(cid="c_heur", title="Founder", anchor_title="Building a Brand from Scratch EP1", sample_desc="launching my new skincare line")],
            brand_brief=_brief(),
            campaign_id="camp_coi_h",
        )
    )
    assert heur_out.reports["c_heur"].own_brand_signal == "possible"
    assert heur_out.reports["c_heur"].own_brand_evidence

    # End-to-end graph check: competing creator flagged by LLM moves to review and gets NO draft
    class _StaticResearch(ResearchAgent):
        async def run(self, input_data):
            from agents.research_agent import ResearchOutput

            return ResearchOutput(
                creators=[clean_cand, competing_cand],
                total_found=2,
                source_attribution="LIVE_API",
                data_source="LIVE_API",
                api_results_count=2,
                search_query="indian skincare",
            )

    fake_llm = create_autospec(LLMService, instance=True)
    personalized_handles: list[str] = []

    async def fake_gen(*, prompt, schema, system_prompt=None):
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.8, reasoning="Relevant skincare", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            if "building an honest skincare brand" in prompt.lower() or "founder_skin" in prompt.lower():
                return ContentSemanticAnalysis(
                    display_name=None,
                    own_brand_signal="likely",
                    own_brand_evidence="Building an Honest Skincare Brand | EP1",
                    dominant_themes=["brand building"],
                    recurring_subjects=["skincare entrepreneurship"],
                    communication_style="Founder vlog",
                    brand_alignment_score=4.0,
                )
            return ContentSemanticAnalysis(
                display_name="Himi Khandelwal",
                own_brand_signal="none",
                own_brand_evidence=None,
                dominant_themes=["ceramides"],
                recurring_subjects=["moisturizers"],
                communication_style="Educational",
                brand_alignment_score=8.8,
            )
        if schema is LLMPitchDraft:
            personalized_handles.append(prompt)
            return LLMPitchDraft(
                subject_line="Collab idea for Himi: DermaGlow Botanics",
                personalized_hook='Your video "Best Ceramide Moisturizers Reviewed" aligns cleanly with our ceramide range.',
                pitch_body=(
                    "Hi Himi,\n\n"
                    "I'm reaching out from DermaGlow Botanics, crafting clean ayurvedic skincare with bakuchiol and ceramides.\n\n"
                    'Your video "Best Ceramide Moisturizers Reviewed" stood out because it breaks down barrier formulas honestly.\n\n'
                    "Would you be open to a quick reply this week?\n\n"
                    "Best regards,\n"
                    "Partnerships Team at DermaGlow Botanics"
                ),
                call_to_action="Would you be open to a quick reply this week?",
                reasoning_source="LLM",
            )
        raise AssertionError(schema)

    fake_llm.generate_structured = AsyncMock(side_effect=fake_gen)
    wf = create_multiagent_workflow(
        research_agent=_StaticResearch(repository=repo),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        enrichment_agent=CreatorEnrichmentAgent(repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        personalization_agent=PersonalizationAgent(llm_service=fake_llm, repository=repo),
        repository=repo,
    )
    final_state = await wf.ainvoke(
        {"inputs": {"brand_name": "DermaGlow Botanics", "brand_description": "Clean skincare brand", "product_category": "Skincare", "target_niche": "Indian skincare"}}
    )

    assert len(personalized_handles) == 1
    assert "UC_COMP" not in " ".join(personalized_handles)
    assert [d.recipient_name for d in final_state["outreach_drafts"]] == ["Himi Khandelwal Skincare"]
    review_handles = [r["handle"] for r in final_state["result"]["review_candidates"]]
    assert "@founder_skin" in review_handles


# ---------------------------------------------------------------------------
# Item 4: emails_found vs emails_found_qualified & manual_contact_options without fabricated URLs
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_email_counts_split_and_manual_contact_options_extracted_without_fabricated_urls(tmp_path):
    db = DatabaseConnection(str(tmp_path / "contacts.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    # Creator bio has IG @handle (NO URL) + real Linktree in video description -> must NOT fabricate instagram.com URL
    res = extract_contact_info("Reach out via IG: @pureglow", source_label="channel_description")
    assert all("instagram.com" not in link for link in res.social_links)
    assert any(opt["value"] == "@pureglow" for opt in res.social_links_with_sources)

    cr_qual_no_email = _creator(
        cid="q_no_email",
        email=None,
        description="Channel IG: @pureglow",
        sample_desc="Full links at https://linktr.ee/pureglowskin",
    )
    en_agent = CreatorEnrichmentAgent(repository=repo)
    en_out = await en_agent.run(EnrichmentInput(creators=[cr_qual_no_email], campaign_id="camp_mco"))
    enriched = en_out.enriched_creators[0]
    assert enriched.email is None
    assert len(enriched.manual_contact_options) >= 2
    sources = {opt["source"] for opt in enriched.manual_contact_options}
    assert "channel_description" in sources
    assert any(s.startswith("video_description:") for s in sources)


@pytest.mark.asyncio
async def test_finalize_reports_both_all_and_qualified_emails_found(tmp_path):
    db = DatabaseConnection(str(tmp_path / "em_split.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    # Mock fixture workflow where REVIEW creator has email, PASS creator has NO email
    from agents.research_agent import ResearchOutput

    class _TwoChanResearch(ResearchAgent):
        async def run(self, input_data):
            return ResearchOutput(
                creators=[
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="UC_PASS_NO_EM",
                        handle="pass_no_em",
                        title="Himi Skincare",
                        url="https://youtube.com/@pass_no_em",
                        follower_count=40000,
                        description="DM on https://instagram.com/himiskin",
                        recent_content_samples=[{"id": "v1", "title": "Ceramide Routine", "url": "https://www.youtube.com/watch?v=v1", "view_count": 30000, "likes": 1500, "comments": 90}],
                        data_source="LIVE_API",
                    ),
                    DiscoveredCreator(
                        platform=Platform.YOUTUBE,
                        platform_id="UC_REV_WITH_EM",
                        handle="rev_with_em",
                        title="Hidden Subs With Email",
                        url="https://youtube.com/@rev_with_em",
                        follower_count=None,  # routes to REVIEW
                        description="Business: rev@realcreator.in",
                        recent_content_samples=[{"id": "v2", "title": "SPF Guide", "url": "https://www.youtube.com/watch?v=v2", "view_count": 20000, "likes": 900, "comments": 50}],
                        data_source="LIVE_API",
                    ),
                ],
                total_found=2,
                source_attribution="LIVE_API",
                data_source="LIVE_API",
                api_results_count=2,
                search_query="skincare",
            )

    fake_llm = create_autospec(LLMService, instance=True)

    async def _gen(*, prompt, schema, system_prompt=None):
        if schema is NicheRelevanceAssessment:
            return NicheRelevanceAssessment(relevance_score=8.5, reasoning="Relevant", channel_type="individual_creator")
        if schema is ContentSemanticAnalysis:
            return ContentSemanticAnalysis(
                display_name="Himi",
                own_brand_signal="none",
                dominant_themes=["ceramides"],
                recurring_subjects=["barrier"],
                communication_style="Clear",
                brand_alignment_score=8.5,
            )
        if schema is LLMPitchDraft:
            return LLMPitchDraft(
                subject_line="Collab idea for Himi: DermaGlow Botanics",
                personalized_hook='Your video "Ceramide Routine" covers barrier care clearly.',
                pitch_body=(
                    "Hi Himi,\n\n"
                    "I'm reaching out from DermaGlow Botanics, crafting clean ayurvedic skincare.\n\n"
                    'Your video "Ceramide Routine" stood out for its honest ingredient focus.\n\n'
                    "Would you be open to a quick reply?\n\n"
                    "Best regards,\n"
                    "Partnerships Team at DermaGlow Botanics"
                ),
                call_to_action="Would you be open to a quick reply?",
                reasoning_source="LLM",
            )
        raise AssertionError(schema)

    fake_llm.generate_structured = AsyncMock(side_effect=_gen)
    wf = create_multiagent_workflow(
        research_agent=_TwoChanResearch(repository=repo),
        evaluation_agent=EvaluationAgent(llm_service=fake_llm, repository=repo),
        enrichment_agent=CreatorEnrichmentAgent(repository=repo),
        content_agent=ContentIntelligenceAgent(llm_service=fake_llm, repository=repo),
        personalization_agent=PersonalizationAgent(llm_service=fake_llm, repository=repo),
        repository=repo,
    )
    final_state = await wf.ainvoke({"inputs": {"brand_name": "DermaGlow Botanics", "brand_description": "Clean skincare brand", "product_category": "Skincare", "target_niche": "Indian skincare"}})
    stats = final_state["result"]["stats"]
    assert stats["emails_found"] == 1
    assert stats["emails_found_qualified"] == 0
    assert "1 public email(s) found across all candidates, 0 for qualified creators" in final_state["result"]["summary"]
    lead = final_state["result"]["qualified_leads"][0]
    assert len(lead["manual_contact_options"]) >= 1


# ---------------------------------------------------------------------------
# Item 5: 3 distinct query angles, no brand name, per-query unique yield
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_query_expansion_angles_brand_exclusion_and_per_query_yield(tmp_path):
    from agents.research_agent import ExpandedQueryItem

    db = DatabaseConnection(str(tmp_path / "qyield.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(
        return_value=ExpandedSearchQueries(
            queries=[
                ExpandedQueryItem(query="DermaGlow Botanics indian skincare routine", angle="audience_intent"),  # contains brand -> dropped!
                ExpandedQueryItem(query="oily acne skin barrier routine India", angle="concern_or_use_case"),
                ExpandedQueryItem(query="bakuchiol ceramide serum honest review India", angle="product_or_attribute"),
            ]
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if path.endswith("/search"):
            q = params.get("q", "")
            if "oily acne" in q:
                items = [
                    {"id": {"videoId": "v1"}, "snippet": {"channelId": "UC_1"}},
                    {"id": {"videoId": "v2"}, "snippet": {"channelId": "UC_2"}},
                ]
            elif "bakuchiol" in q:
                items = [
                    {"id": {"videoId": "v3"}, "snippet": {"channelId": "UC_2"}},  # duplicate from q1
                    {"id": {"videoId": "v4"}, "snippet": {"channelId": "UC_3"}},  # 1 NEW unique!
                ]
            else:
                items = [{"id": {"videoId": "v5"}, "snippet": {"channelId": "UC_4"}}]
            return httpx.Response(200, json={"items": items})
        if path.endswith("/channels"):
            ids = [cid for cid in params.get("id", "").split(",") if cid]
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": cid,
                            "snippet": {"title": f"Chan {cid}", "description": "Skincare"},
                            "statistics": {"subscriberCount": "30000", "hiddenSubscriberCount": False},
                            "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{cid}"}},
                        }
                        for cid in ids
                    ]
                },
            )
        if path.endswith("/playlistItems"):
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as cl:
        adapter = YouTubeSearchAdapter(api_key="AIzaFakeKey", http_client=cl)
        r_agent = ResearchAgent(youtube_adapter=adapter, llm_service=fake_llm, repository=repo)
        out = await r_agent.run(
            ResearchInput(
                query="Indian skincare clean beauty",
                brand_name="DermaGlow Botanics",
                product_category="Skincare",
                target_country="India",
                target_count=3,
                force_fixture=False,
            )
        )

    assert len(out.queries_used) == 3
    assert all("dermaglow" not in q.lower() for q in out.queries_used)
    angles = [qd["angle"] for qd in out.query_details]
    assert set(angles) == {"audience_intent", "concern_or_use_case", "product_or_attribute"}
    yield_map = {qd["angle"]: qd["new_unique_channels"] for qd in out.query_details}
    assert yield_map["concern_or_use_case"] == 2
    assert yield_map["product_or_attribute"] == 1


# ---------------------------------------------------------------------------
# Item 6: Report includes validator result, name source, own-brand evidence, and Next Actions
# ---------------------------------------------------------------------------
def test_markdown_report_includes_validation_name_source_own_brand_and_next_actions():
    cr_ok = _creator(cid="c_ok", email=None)
    rep_ok = _report_for(cr_ok, display_name="Avery")
    cr_flag = _creator(cid="c_flag", title="Founder Brand")
    cr_flag.outreach_status = OutreachStatus.NEEDS_REVIEW
    cr_flag.evaluation = EvaluationResult(
        classification=QualificationCategory.REVIEW,
        niche_relevance_score=5.0,
        follower_count_fit=True,
        engagement_fit=True,
        rejection_reasons=["possible competing/own brand: Building an Honest Skincare Brand | EP1"],
        channel_type="individual_creator",
    )
    rep_flag = _report_for(cr_flag, display_name=None, own_brand_signal="likely", own_brand_evidence="Building an Honest Skincare Brand | EP1")

    from models.schemas import PersonalizedOutreachDraft

    draft = PersonalizedOutreachDraft(
        draft_id="d_1",
        creator_id=cr_ok.id,
        recipient_name=cr_ok.title,
        recipient_email=None,
        subject_line="Collab idea for Avery: DermaGlow Botanics",
        pitch_body="Hi Avery,\n\n...\n\nOpen to a quick reply?\n\nBest,\nDermaGlow",
        personalized_hook="...",
        referenced_anchor_title="My Minimalist Barrier Repair Morning Routine",
        referenced_anchor_url="https://www.youtube.com/watch?v=sample_a01",
        call_to_action="Open to a quick reply?",
        reasoning_source="LLM",
        draft_validation_status="PASSED",
        name_source="LLM",
    )

    rep_data = build_run_report_data(
        {
            "brand_brief": _brief(),
            "discovered_creators": [cr_ok, cr_flag],
            "evaluated_creators": [cr_ok, cr_flag],
            "qualified_creators": [cr_ok],
            "enriched_review_creators": [cr_flag],
            "content_reports": {cr_ok.id: rep_ok, cr_flag.id: rep_flag},
            "outreach_drafts": [draft],
            "outreach_batches": [{"draft_id": "d_1", "approval_status": "PENDING", "delivery_status": "PENDING_APPROVAL"}],
            "result": {"stats": {"pending": 1, "manual_dm": 1, "review": 1}},
        }
    )
    md = render_markdown_report(rep_data)
    assert "PASSED" in md
    assert "name_source" in md.lower() or "LLM" in md
    assert "Building an Honest Skincare Brand | EP1" in md
    assert "## Next Actions" in md
