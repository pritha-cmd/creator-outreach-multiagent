"""Run report serialization (JSON and Markdown) with email redaction and secret scrubbing."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from database.repository import CreatorRepository
from models.schemas import BrandBrief, OutreachStatus, PersonalizedOutreachDraft
from utils.config import describe_llm_configuration
from utils.security import mask_secrets

_EMAIL_IN_TEXT_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+\.[A-Za-z]{2,10})\b")


def redact_email(email: Optional[str]) -> str:
    """Redact an email address as `j***@domain` while leaving placeholders untouched."""
    if not email:
        return "UNAVAILABLE"
    cleaned = email.strip()
    if "@" not in cleaned or cleaned.upper().startswith("UNAVAILABLE"):
        return cleaned
    local, domain = cleaned.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


def _scrub_obj(obj: Any, show_emails: bool) -> Any:
    """Recursively mask secrets and optionally redact emails across report structures."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not show_emails and k in ("email", "recipient_email") and isinstance(v, str):
                out[k] = redact_email(v)
            else:
                out[k] = _scrub_obj(v, show_emails=show_emails)
        return out
    if isinstance(obj, list):
        return [_scrub_obj(item, show_emails=show_emails) for item in obj]
    if isinstance(obj, str):
        text = mask_secrets(obj)
        if not show_emails:
            text = _EMAIL_IN_TEXT_RE.sub(lambda m: f"{m.group(1)[0]}***@{m.group(2)}", text)
        return text
    return obj


def build_run_report_data(
    final_state: dict[str, Any],
    repo: Optional[CreatorRepository] = None,
    show_emails: bool = False,
) -> dict[str, Any]:
    """Assemble structured, secret-free report payload from final LangGraph state."""
    result = final_state.get("result", {})
    brief = final_state.get("brand_brief")
    discovered = final_state.get("discovered_creators", [])
    evaluated = final_state.get("evaluated_creators", [])
    qualified = final_state.get("qualified_creators", [])
    enriched_review = final_state.get("enriched_review_creators", [])
    reports = final_state.get("content_reports", {})
    drafts = final_state.get("outreach_drafts", [])
    batches = final_state.get("outreach_batches", [])
    batches_by_id = {b.get("draft_id"): b for b in batches}

    data_source = result.get("data_source") or final_state.get("data_source") or "FIXTURE_DATA"
    source_banner = result.get("source_banner") or (
        "FIXTURE DEMO - NOT REAL CREATORS"
        if data_source == "FIXTURE_DATA"
        else "LIVE YOUTUBE API DISCOVERY"
    )
    delivery_mode = result.get("delivery_mode", "mock")

    brief_dict = brief.model_dump(mode="json") if hasattr(brief, "model_dump") else dict(brief or {})

    discovery_rows = [
        {
            "handle": f"@{c.handle}",
            "title": c.title,
            "platform": c.platform.value,
            "followers": c.follower_count,
            "data_source": c.data_source,
            "source_url": getattr(c, "source_url", ""),
            "url": c.url,
        }
        for c in discovered
    ]

    evaluation_rows = []
    for c in evaluated:
        ev_urls = [
            s.get("url")
            for s in getattr(c, "recent_content_samples", [])
            if isinstance(s, dict) and s.get("url")
        ]
        vids_cnt = (
            c.metrics.sample_video_count
            if c.metrics
            else len(getattr(c, "recent_content_samples", []))
        )
        rep_ev = reports.get(c.id) or getattr(c, "content_intelligence", None)
        evaluation_rows.append(
            {
                "handle": f"@{c.handle}",
                "title": c.title,
                "decision": c.evaluation.classification.value if c.evaluation else "UNKNOWN",
                "niche_score": c.evaluation.niche_relevance_score if c.evaluation else None,
                "views_er": c.metrics.views_based_er if c.metrics else None,
                "videos_analysed": vids_cnt,
                "evidence_urls": ev_urls,
                "own_brand_signal": rep_ev.own_brand_signal if rep_ev else "none",
                "own_brand_evidence": rep_ev.own_brand_evidence if rep_ev else None,
                "promotes_competitors": getattr(rep_ev, "promotes_competitors", "none") if rep_ev else "none",
                "promotion_evidence": getattr(rep_ev, "promotion_evidence", None) if rep_ev else None,
                "data_source": c.data_source if c.data_source != "UNSPECIFIED" else data_source,
                "reason": (
                    "; ".join(c.evaluation.rejection_reasons)
                    if (c.evaluation and c.evaluation.rejection_reasons)
                    else (c.evaluation.evidence_summary if c.evaluation else "")
                ),
                "reasoning_source": c.evaluation.reasoning_source if c.evaluation else "HEURISTIC_FALLBACK",
                "fallback_reason": c.evaluation.fallback_reason if c.evaluation else None,
            }
        )

    enrichment_rows = [
        {
            "creator": row["creator"],
            "handle": row["handle"],
            "email": row.get("email", "UNAVAILABLE") if show_emails else redact_email(row.get("email")),
            "email_status": row.get("email_status", "UNAVAILABLE"),
            "email_source": row.get("email_source") or "-",
            "manual_contact_options": row.get("manual_contact_options", []),
            "other_links": row.get("other_links", []),
            "data_source": row.get("data_source", data_source),
        }
        for row in result.get("qualified_leads", [])
    ]
    for rc in enriched_review:
        enrichment_rows.append(
            {
                "creator": f"{rc.title} [REVIEW]",
                "handle": f"@{rc.handle}",
                "email": (rc.email or "UNAVAILABLE") if show_emails else redact_email(rc.email),
                "email_status": rc.email_status.value,
                "email_source": rc.email_source or "-",
                "manual_contact_options": list(getattr(rc, "manual_contact_options", [])),
                "other_links": list(getattr(rc, "other_links", [])),
                "data_source": rc.data_source,
            }
        )

    content_rows = []
    for cid, rep in reports.items():
        content_rows.append(
            {
                "creator_id": cid,
                "display_name": getattr(rep, "display_name", None),
                "own_brand_signal": getattr(rep, "own_brand_signal", "none"),
                "own_brand_evidence": getattr(rep, "own_brand_evidence", None),
                "promotes_competitors": getattr(rep, "promotes_competitors", "none"),
                "promotion_evidence": getattr(rep, "promotion_evidence", None),
                "dominant_themes": rep.dominant_themes,
                "recurring_subjects": rep.recurring_subjects,
                "communication_style": rep.communication_style,
                "brand_alignment_score": rep.brand_alignment_score,
                "anchor_title": rep.anchor_content.title if rep.anchor_content else "N/A",
                "anchor_url": rep.anchor_content.url if rep.anchor_content else "",
                "reasoning_source": rep.reasoning_source,
                "fallback_reason": rep.fallback_reason,
            }
        )

    draft_rows = []
    creators_map = {c.id: c for c in (qualified + evaluated)}
    for d in drafts:
        batch = batches_by_id.get(d.draft_id, {})
        creator_obj = creators_map.get(d.creator_id)
        ev_urls = [
            s.get("url")
            for s in (getattr(creator_obj, "recent_content_samples", []) if creator_obj else [])
            if isinstance(s, dict) and s.get("url")
        ]
        if d.referenced_anchor_url and d.referenced_anchor_url not in ev_urls:
            ev_urls.insert(0, d.referenced_anchor_url)
        vids_cnt = (
            creator_obj.metrics.sample_video_count
            if (creator_obj and creator_obj.metrics)
            else len(getattr(creator_obj, "recent_content_samples", []) if creator_obj else [])
        )
        raw_email = d.recipient_email or "UNAVAILABLE"
        raw_approval = batch.get("approval_status", "PENDING")
        draft_rows.append(
            {
                "draft_id": d.draft_id,
                "recipient_name": d.recipient_name,
                "recipient_email": raw_email if show_emails else redact_email(raw_email),
                "manual_contact_options": (
                    list(getattr(creator_obj, "manual_contact_options", []))
                    if (creator_obj and not d.recipient_email)
                    else []
                ),
                "subject_line": d.subject_line,
                "personalized_hook": d.personalized_hook,
                "pitch_body": d.pitch_body,
                "call_to_action": d.call_to_action,
                "referenced_anchor_title": d.referenced_anchor_title,
                "referenced_anchor_url": d.referenced_anchor_url,
                "videos_analysed": vids_cnt,
                "evidence_urls": ev_urls,
                "reasoning_source": d.reasoning_source,
                "fallback_reason": d.fallback_reason,
                "draft_validation_status": getattr(d, "draft_validation_status", "PASSED"),
                "draft_validation_notes": getattr(d, "draft_validation_notes", None),
                "name_source": getattr(d, "name_source", "none"),
                "draft_label": d.draft_label,
                "data_source": (
                    creator_obj.data_source
                    if (creator_obj and creator_obj.data_source != "UNSPECIFIED")
                    else data_source
                ),
                "approval_status": getattr(raw_approval, "value", str(raw_approval)),
                "delivery_status": batch.get("delivery_status", "PENDING_APPROVAL"),
                "delivery_note": batch.get("delivery_note", "Awaiting human review."),
                "draft_saved": bool(batch.get("draft_saved", False)),
                "gateway_result_excerpt": batch.get("gateway_result_excerpt"),
            }
        )

    campaign_id = final_state.get("campaign_id")
    execution_logs = (
        repo.get_execution_logs(limit=25, campaign_id=campaign_id)
        if repo is not None
        else []
    )
    llm_info = describe_llm_configuration()

    raw_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaign_id": campaign_id,
        "source_banner": source_banner,
        "data_source": data_source,
        "delivery_mode": delivery_mode,
        "delivery_notice": (
            "SIMULATED, no email left this machine."
            if delivery_mode == "mock"
            else "Gravity Gmail gateway delivery mode."
        ),
        "llm_configured": llm_info["configured"],
        "llm_banner": llm_info["banner"],
        "queries_used": final_state.get("queries_used") or result.get("queries_used", []),
        "query_details": final_state.get("query_details") or result.get("query_details", []),
        "query_reasoning_source": final_state.get("query_reasoning_source") or result.get("query_reasoning_source", "DIRECT"),
        "rounds": final_state.get("search_rounds") or result.get("rounds", []),
        "rounds_used": final_state.get("rounds_used") or result.get("rounds_used", 1),
        "total_quota_units_used": final_state.get("total_quota_units_used") if final_state.get("total_quota_units_used") is not None else result.get("total_quota_units_used", 0),
        "stop_reason": final_state.get("stop_reason") or result.get("stop_reason"),
        "qualified_leads": result.get("qualified_leads", []),
        "review_candidates": result.get("review_candidates", []),
        "shortfall_explanation": result.get("shortfall_explanation"),
        "discovery_error": final_state.get("discovery_error"),
        "headline": result.get("headline", ""),
        "summary": result.get("summary", ""),
        "brief": brief_dict,
        "discovery": discovery_rows,
        "evaluation": evaluation_rows,
        "enrichment": enrichment_rows,
        "content_intelligence": content_rows,
        "drafts": draft_rows,
        "execution_logs": execution_logs,
        "stats": result.get("stats", {}),
        "llm_provenance": result.get("llm_provenance", []),
        "reviewer_guidance_applied": (
            final_state.get("reviewer_guidance_applied")
            if final_state.get("reviewer_guidance_applied") is not None
            else result.get("reviewer_guidance_applied", [])
        ),
    }
    return _scrub_obj(raw_payload, show_emails=show_emails)


def _md_cell(val: Any) -> str:
    return str(val or "").replace("|", "\\|").replace("\n", " ")


def render_markdown_report(report_data: dict[str, Any]) -> str:
    """Render structured report payload into readable Markdown."""
    stats = report_data.get("stats", {})
    brief = report_data.get("brief", {})
    lines: list[str] = [
        f"# Creator Intelligence & Outreach Run Report",
        "",
        f"> **Source Banner:** `{report_data['source_banner']}` (`{report_data['data_source']}`)",
        f"> **Delivery Mode:** `{report_data['delivery_mode']}` — {report_data['delivery_notice']}",
        f"> **LLM Status:** `{report_data.get('llm_banner', 'NO LLM CONFIGURED - heuristic only')}`",
        f"> **LLM Provenance:** `deterministic={stats.get('deterministic_decisions_count', 0)}`, `llm={stats.get('llm_decisions_count', 0)}`, "
        f"`heuristic={stats.get('heuristic_decisions_count', 0)}`",
        "",
        f"**Summary:** {report_data.get('summary', '')}",
        "",
    ]
    if report_data.get("discovery_error"):
        lines.append(f"**Discovery Error:** `{report_data['discovery_error']}`\n")

    guidance_applied = report_data.get("reviewer_guidance_applied") or []
    guidance_str = (
        "; ".join(str(g) for g in guidance_applied)
        if guidance_applied
        else "no prior feedback"
    )
    lines.extend([
        "## 1. Brand Brief",
        f"- **Brand:** {brief.get('brand_name', '')}",
        f"- **Category:** {brief.get('product_category', '')}",
        f"- **Target Niche:** {brief.get('target_niche', '')}",
        f"- **Country:** {brief.get('target_country', '')}",
        f"- **Followers:** {brief.get('min_followers', 0):,} – {brief.get('max_followers', 0):,}",
        f"- **Min Engagement Rate:** {brief.get('min_engagement_rate', 0)}%",
        f"- **Reviewer Guidance Applied:** {guidance_str}",
        "",
        "## 2. Discovery",
        "| Handle | Title | Platform | Followers | Source | URL |",
        "|---|---|---|---:|---|---|",
    ])
    for r in report_data.get("discovery", []):
        followers_txt = f"{r['followers']:,}" if r.get("followers") is not None else "Hidden"
        lines.append(
            f"| {_md_cell(r['handle'])} | {_md_cell(r['title'])} | {_md_cell(r['platform'])} | {followers_txt} | {_md_cell(r['data_source'])} | {_md_cell(r['url'])} |"
        )

    lines.extend([
        "",
        "## 3. Evaluation",
        "| Handle | Decision | Niche Score | Views ER | Videos | Reasoning Source | Fallback Reason | Notes |",
        "|---|---|---:|---:|---:|---|---|---|",
    ])
    for r in report_data.get("evaluation", []):
        er = f"{r['views_er']}%" if r.get("views_er") is not None else "N/A"
        lines.append(
            f"| {_md_cell(r['handle'])} | {_md_cell(r['decision'])} | {r.get('niche_score', '')} | {er} | {r.get('videos_analysed', 0)} | "
            f"{_md_cell(r['reasoning_source'])} | {_md_cell(r.get('fallback_reason') or '-')} | {_md_cell(r.get('reason', ''))} |"
        )

    lines.extend([
        "",
        "## 4. Enrichment",
        "| Creator | Handle | Email | Status | Email Source | Manual Contact Options | Other Links | Data Source |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for r in report_data.get("enrichment", []):
        mco = ", ".join(
            f"{o.get('channel')}: {o.get('value')} ({o.get('source')})"
            for o in (r.get("manual_contact_options") or [])
        ) or "-"
        oth = ", ".join(
            f"website (not confirmed as a contact page): {o.get('value')} ({o.get('source')})"
            for o in (r.get("other_links") or [])
        ) or "-"
        lines.append(
            f"| {_md_cell(r['creator'])} | {_md_cell(r['handle'])} | {_md_cell(r['email'])} | {_md_cell(r['email_status'])} | {_md_cell(r.get('email_source') or '-')} | {_md_cell(mco)} | {_md_cell(oth)} | {_md_cell(r['data_source'])} |"
        )

    lines.extend(["", "## 5. Content Intelligence"])
    for r in report_data.get("content_intelligence", []):
        coi_txt = (
            f" | Own-Brand Signal: `{r.get('own_brand_signal')}` ({r.get('own_brand_evidence') or '-'})"
            if r.get("own_brand_signal") and r.get("own_brand_signal") != "none"
            else ""
        )
        promo_txt = (
            f" | Promotes Competitors: `{r.get('promotes_competitors')}` ({r.get('promotion_evidence') or '-'})"
            if r.get("promotes_competitors") and r.get("promotes_competitors") != "none"
            else ""
        )
        lines.extend([
            f"- **{r['creator_id']}** (`{r['reasoning_source']}`"
            + (f", fallback: `{r['fallback_reason']}`" if r.get("fallback_reason") else "")
            + f"){coi_txt}{promo_txt}",
            f"  - Name (model-inferred): `{r.get('display_name') or 'None'}` | Themes: {', '.join(r.get('dominant_themes', []))}",
            f"  - Style: {r.get('communication_style', '')}",
            f"  - Anchor: \"{r.get('anchor_title', '')}\" ({r.get('anchor_url', '')})",
        ])

    lines.extend(["", "## 6. Outreach Drafts, Approvals & Delivery Outcomes"])
    for d in report_data.get("drafts", []):
        mco_draft = ", ".join(
            f"{o.get('channel')}: {o.get('value')} ({o.get('source')})"
            for o in (d.get("manual_contact_options") or [])
        )
        lines.extend([
            f"### {d['draft_id']} — {d['recipient_name']} `<{d['recipient_email']}>` [{d['draft_label']}]",
            f"- **Data Source:** `{d['data_source']}` | **Reasoning:** `{d['reasoning_source']}` | **Validator:** `{d.get('draft_validation_status', 'PASSED')}` | **Name Source:** `{d.get('name_source', 'none')}`"
            + (f" (`{d['fallback_reason']}`)" if d.get("fallback_reason") else ""),
            f"- **Approval:** `{d['approval_status']}` | **Delivery:** `{d['delivery_status']}` ({d['delivery_note']})",
            *(
                [f"- **Gateway Result Excerpt:** `{d['gateway_result_excerpt']}`"]
                if d.get("gateway_result_excerpt")
                else []
            ),
            f"- **Validated Anchor:** \"{d['referenced_anchor_title']}\" ({d['referenced_anchor_url']})",
            (f"- **Manual Contact Options:** {mco_draft}" if mco_draft else "- **Manual Contact Options:** N/A (public email present or none extracted)"),
            f"- **Subject:** {d['subject_line']}",
            "",
            "```text",
            d["pitch_body"],
            "```",
            "",
        ])

    lines.extend(["## 7. Execution Log Summary"])
    for log in report_data.get("execution_logs", []):
        lines.append(
            f"- `{log.get('agent_name')}` -> `{log.get('action')}` "
            f"(`{log.get('status')}`, {log.get('duration_ms')}ms)"
        )

    rounds_list = report_data.get("rounds") or []
    if rounds_list:
        lines.extend([
            "",
            f"### Search Rounds (`rounds_used={report_data.get('rounds_used', len(rounds_list))}`, "
            f"`stop_reason={report_data.get('stop_reason') or 'unknown'}`, "
            f"`total_quota_units_used={report_data.get('total_quota_units_used', 0)}`)",
            "| Round | Queries (Angle: New Unique) | In Range | Evaluated | Qualified Added | Quota Units |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for rd in rounds_list:
            q_summary = "; ".join(
                f"{q.get('query')} ({q.get('angle')}: {q.get('new_unique_channels', 0)})"
                for q in (rd.get("queries") or [])
            ) or "-"
            lines.append(
                f"| {rd.get('round', '')} | {_md_cell(q_summary)} | {rd.get('in_follower_range', 0)} | "
                f"{rd.get('evaluated', 0)} | {rd.get('qualified_added', 0)} | {rd.get('quota_units_used', 0)} |"
            )

    query_details = report_data.get("query_details") or []
    queries_used = report_data.get("queries_used") or []
    if query_details:
        lines.extend([
            "",
            f"### Queries Used (`{report_data.get('query_reasoning_source', 'DIRECT')}`)",
            "| Query | Angle | New Unique Channels |",
            "|---|---|---:|",
        ])
        for qd in query_details:
            lines.append(
                f"| {_md_cell(qd.get('query'))} | {_md_cell(qd.get('angle'))} | {qd.get('new_unique_channels', 0)} |"
            )
    elif queries_used:
        lines.extend([
            "",
            f"**Queries Used (`{report_data.get('query_reasoning_source', 'DIRECT')}`):** "
            + ", ".join(f"`{q}`" for q in queries_used),
        ])

    flagged_rows = [
        r for r in report_data.get("review_candidates", [])
        if r.get("own_brand_signal") in ("possible", "likely")
    ] + [
        {
            "creator": r.get("creator_id"),
            "own_brand_signal": r.get("own_brand_signal"),
            "own_brand_evidence": r.get("own_brand_evidence"),
        }
        for r in report_data.get("content_intelligence", [])
        if r.get("own_brand_signal") in ("possible", "likely")
    ]
    if flagged_rows:
        lines.extend(["", "### Competing / Own-Brand Flagged Creators"])
        for fr in flagged_rows:
            lines.append(
                f"- **{fr.get('creator') or fr.get('handle')}**: `{fr.get('own_brand_signal')}` — {fr.get('own_brand_evidence') or '-'}"
            )

    shortfall = report_data.get("shortfall_explanation")
    if shortfall:
        lines.extend([
            "",
            "## 7b. Shortfall Analysis (Why Qualified < Target)",
            f"- Qualified `{shortfall.get('qualified_count', 0)}` vs target `{shortfall.get('target_creator_count', 0)}`",
            f"- Rejection/hold counts: `{json.dumps(shortfall.get('reason_counts', {}))}`",
            "- Suggestions:",
        ])
        for s in shortfall.get("suggestions", []):
            lines.append(f"  - {s}")

    manual_dm_leads = [
        l for l in report_data.get("qualified_leads", [])
        if not l.get("email") or l.get("email") == "UNAVAILABLE"
    ]
    pending_drafts_cnt = stats.get("pending", sum(1 for d in report_data.get("drafts", []) if d.get("delivery_status") == "PENDING_APPROVAL"))
    review_cnt = stats.get("review", len(report_data.get("review_candidates", [])))
    not_approved_cnt = stats.get(
        "gateway_not_approved",
        sum(
            1
            for d in report_data.get("drafts", [])
            if d.get("delivery_status") in ("NOT_APPROVED_AT_GATEWAY", "APPROVAL_REJECTED", "APPROVAL_TIMEOUT")
        ),
    )
    saved_gmail_cnt = stats.get(
        "drafts_saved_in_gmail",
        sum(1 for d in report_data.get("drafts", []) if d.get("draft_saved")),
    )
    blocked_real_cnt = stats.get(
        "blocked_real_send_not_enabled",
        sum(1 for d in report_data.get("drafts", []) if d.get("delivery_status") == "BLOCKED_REAL_SEND_NOT_ENABLED"),
    )
    next_actions_lines = [
        "",
        "## Next Actions",
        f"1. **Approve or edit drafts:** {pending_drafts_cnt} staged outreach draft(s) awaiting reviewer decision before dispatch.",
        f"2. **DM manually:** {len(manual_dm_leads)} qualified creator(s) have no public email — use extracted `manual_contact_options`.",
        f"3. **Review flagged / held candidates:** {len(flagged_rows)} creator(s) flagged for competing own-brand signals and {review_cnt} total held in `REVIEW`.",
    ]
    action_idx = 4
    qualified_cnt = stats.get("qualified", len(report_data.get("qualified_leads", [])))
    target_cnt = int(brief.get("target_creator_count") or 0)
    stop_reason_val = report_data.get("stop_reason") or stats.get("stop_reason")
    if target_cnt > 0 and qualified_cnt < target_cnt and stop_reason_val:
        stop_explanations = {
            "max_rounds": f"reached max_search_rounds ({report_data.get('rounds_used', 1)})",
            "quota_budget": f"stopped before exceeding QUOTA_GUARD_LIMIT (used {report_data.get('total_quota_units_used', 0)} units)",
            "no_new_candidates": "latest search round yielded no new unseen channels",
            "search_error": "live YouTube search returned an error",
            "fixture_source": "fixture dataset never loops beyond round 1",
        }
        detail_msg = stop_explanations.get(str(stop_reason_val), str(stop_reason_val))
        next_actions_lines.append(
            f"{action_idx}. **Search stopped short of target (`{stop_reason_val}`):** Qualified {qualified_cnt} of {target_cnt} target creators — {detail_msg}."
        )
        action_idx += 1
    if blocked_real_cnt > 0:
        next_actions_lines.append(
            f"{action_idx}. **Live-send lock active (`BLOCKED_REAL_SEND_NOT_ENABLED`):** {blocked_real_cnt} approved live draft(s) were held because `allow_real_outreach` is `'no'`; set `allow_real_outreach='yes-send-to-creators'` (or supply `test_recipient_email`) to dispatch."
        )
        action_idx += 1
    if not_approved_cnt > 0:
        if saved_gmail_cnt >= not_approved_cnt:
            next_actions_lines.append(
                f"{action_idx}. **Review gateway-declined drafts:** {not_approved_cnt} draft(s) were not approved at the gateway; a Gmail draft was saved for each."
            )
        else:
            next_actions_lines.append(
                f"{action_idx}. **Review gateway-declined drafts:** {not_approved_cnt} draft(s) were not approved at the gateway; {saved_gmail_cnt} Gmail draft(s) saved."
            )
    lines.extend(next_actions_lines)

    lines.extend([
        "",
        "## 8. Final Stats",
        "```json",
        json.dumps(stats, indent=2),
        "```",
        "",
    ])
    return "\n".join(lines)


def write_run_reports(
    final_state: dict[str, Any],
    repo: Optional[CreatorRepository] = None,
    out_dir: str | Path = "out",
    show_emails: bool = False,
) -> tuple[Path, Path]:
    """Write secret-scrubbed run_<timestamp>.json and run_<timestamp>.md into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    report_data = build_run_report_data(final_state, repo=repo, show_emails=show_emails)

    json_file = out_path / f"run_{ts}.json"
    md_file = out_path / f"run_{ts}.md"
    json_file.write_text(json.dumps(report_data, indent=2, default=str), encoding="utf-8")
    md_file.write_text(render_markdown_report(report_data), encoding="utf-8")
    return json_file, md_file
