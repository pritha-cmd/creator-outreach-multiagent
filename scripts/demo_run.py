"""Standalone execution script demonstrating 6 specialized agents across 7 workflow stages."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Ensure src/ and repo root are on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from agents.research_agent import MAX_SEARCH_ROUNDS
from database.repository import CreatorRepository
from evals.snapshot_utils import import_snapshot_from_run_json, save_eval_snapshot
from orchestrator.graph import create_multiagent_workflow
from orchestrator.state import CreatorState
from tools.youtube_search import (
    QUOTA_GUARD_LIMIT,
    YouTubeSearchAdapter,
    estimate_handle_capture_quota,
    estimate_youtube_quota,
)
from utils.config import describe_llm_configuration, get_config
from utils.reporting import build_run_report_data, write_run_reports


async def main() -> int:
    parser = argparse.ArgumentParser(description="Creator Intelligence & Outreach Pipeline")
    parser.add_argument(
        "--source",
        choices=["fixture", "live"],
        default="fixture",
        help="Discovery data source: 'fixture' (default) or 'live' (requires YOUTUBE_API_KEY)",
    )
    parser.add_argument(
        "--delivery",
        choices=["mock", "gravity"],
        default="mock",
        help="Outreach delivery mode: 'mock' (default, simulated) or 'gravity'",
    )
    parser.add_argument(
        "--max-creators",
        type=int,
        default=5,
        help="Target maximum number of creators to request (default: 5)",
    )
    parser.add_argument(
        "--max-search-rounds",
        type=int,
        default=None,
        help=f"Maximum live search rounds (1 to {MAX_SEARCH_ROUNDS}; default uses MAX_SEARCH_ROUNDS={MAX_SEARCH_ROUNDS})",
    )
    parser.add_argument(
        "--estimate-quota",
        action="store_true",
        help="Print estimated YouTube Data API v3 quota units and exit without calling the API",
    )
    parser.add_argument(
        "--allow-high-quota",
        action="store_true",
        help=f"Override QUOTA_GUARD_LIMIT ({QUOTA_GUARD_LIMIT} units) when running high candidate volumes",
    )
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Exit non-zero if any reasoning step falls back to heuristic logic",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively on CLI to approve, edit, or reject staged drafts",
    )
    parser.add_argument(
        "--show-emails",
        action="store_true",
        help="Display unredacted creator email addresses in console & saved reports (redacted by default)",
    )
    parser.add_argument(
        "--save-snapshot",
        action="store_true",
        help="Save an anonymized creator snapshot JSON under evals/snapshots/ (no emails or keys)",
    )
    parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="Import an existing out/run_*.json file into evals/snapshots/ and report any missing fields",
    )
    parser.add_argument(
        "--snapshot-handles",
        type=str,
        default=None,
        help="Comma-separated YouTube handles to capture directly into evals/snapshots/ (requires --brief-file)",
    )
    parser.add_argument(
        "--brief-file",
        type=Path,
        default=None,
        help="Path to JSON brand brief file used with --snapshot-handles",
    )
    args = parser.parse_args()

    if args.from_run is not None:
        snap_path, warnings = import_snapshot_from_run_json(args.from_run)
        print(f"Imported snapshot: {snap_path}")
        for w in warnings:
            print(f"WARNING: {w}")
        return 0

    if args.snapshot_handles is not None:
        handles = [h.strip() for h in args.snapshot_handles.split(",") if h.strip()]
        if not handles:
            print("ERROR: --snapshot-handles must contain at least one handle.", file=sys.stderr)
            return 1
        est = estimate_handle_capture_quota(len(handles))
        if args.estimate_quota:
            print(
                f"YouTube API v3 Handle Capture Quota Estimate (handles={est['handles_count']}, "
                f"recent_videos={est['recent_video_count']}):\n"
                f"  channels.list (forHandle): {est['channels_list_calls']} call(s)  x 1 = {est['channels_list_units']} units\n"
                f"  playlistItems.list:        {est['playlist_items_calls']} call(s)  x 1 = {est['playlist_items_units']} units\n"
                f"  videos.list:               {est['videos_list_calls']} call(s)  x 1 = {est['videos_list_units']} units\n"
                f"  TOTAL ESTIMATED QUOTA:     {est['total_units']} units (QUOTA_GUARD_LIMIT={QUOTA_GUARD_LIMIT})"
            )
            return 0
        if est["total_units"] > QUOTA_GUARD_LIMIT and not args.allow_high_quota:
            print(
                f"ERROR: Estimated quota ({est['total_units']} units) exceeds QUOTA_GUARD_LIMIT "
                f"({QUOTA_GUARD_LIMIT}). Re-run with --allow-high-quota to override.",
                file=sys.stderr,
            )
            return 1
        if args.brief_file is None or not Path(args.brief_file).exists():
            print("ERROR: --snapshot-handles requires a valid --brief-file <path>.", file=sys.stderr)
            return 1
        brief_dict = json.loads(Path(args.brief_file).read_text(encoding="utf-8"))

        cfg = get_config()
        api_key = os.getenv("YOUTUBE_API_KEY") or cfg.youtube_api_key
        if not api_key:
            print("ERROR: --snapshot-handles requires YOUTUBE_API_KEY to be set in env or .env.", file=sys.stderr)
            return 1

        adapter = YouTubeSearchAdapter(api_key=api_key)
        res = await adapter.fetch_creators_by_handles(handles, api_key=api_key)
        print("[Snapshot Capture Results]")
        for h, info in res["statuses"].items():
            print(f"  - {h}: {info['status']} ({info['reason']})")

        if not res["creators"]:
            print(f"ERROR: No creators captured ({res.get('error') or 'all handles skipped'}).", file=sys.stderr)
            return 1

        data_source_label = "LIVE_API (partial)" if res["partial"] else "LIVE_API"
        snap_path = save_eval_snapshot(
            {
                "brand_brief": brief_dict,
                "discovered_creators": res["creators"],
                "data_source": data_source_label,
                "partial": res["partial"],
            },
            snapshots_dir=ROOT_DIR / "evals" / "snapshots",
        )
        print(f"Snapshot saved ({data_source_label}, {len(res['creators'])} creator(s), no emails or keys):\n  - {snap_path}")
        if res["partial"]:
            print(f"WARNING: Partial capture saved due to error: {res.get('error')}", file=sys.stderr)
        return 0

    if args.estimate_quota:
        rounds_cap = (
            max(1, min(MAX_SEARCH_ROUNDS, int(args.max_search_rounds)))
            if args.max_search_rounds is not None
            else MAX_SEARCH_ROUNDS
        )
        est_single = estimate_youtube_quota(args.max_creators, rounds=1)
        est_worst = estimate_youtube_quota(args.max_creators, rounds=rounds_cap, include_next_page=True)
        breakdown_lines = "\n".join(
            f"  Round {r['round']}: {r['search_list_calls']} search ({r['search_list_units']}u) + "
            f"{r['channels_list_calls']} channels ({r['channels_list_units']}u) + "
            f"{r['playlist_items_calls']} playlist ({r['playlist_items_units']}u) + "
            f"{r['videos_list_calls']} videos ({r['videos_list_units']}u) = {r['total_units']} units"
            for r in est_worst["per_round_breakdown"]
        )
        print(
            f"YouTube API v3 Quota Estimate (target_creators={est_single['max_creators']}, "
            f"queries={est_single['num_queries']}, survivor_cap={est_single['candidate_pool_size']}, recent_videos={est_single['recent_video_count']}):\n"
            f"  search.list (type=video): {est_single['search_list_calls']} call(s)  x 100 = {est_single['search_list_units']} units\n"
            f"  channels.list (batch 50): {est_single['channels_list_calls']} call(s)  x   1 = {est_single['channels_list_units']} units\n"
            f"  playlistItems.list:       {est_single['playlist_items_calls']} call(s)  x   1 = {est_single['playlist_items_units']} units\n"
            f"  videos.list (batched):    {est_single['videos_list_calls']} call(s)  x   1 = {est_single['videos_list_units']} units\n"
            f"  SINGLE-ROUND QUOTA:       {est_single['total_units']} units\n"
            f"  WORST-CASE QUOTA ({rounds_cap} rounds, with nextPageToken): {est_worst['worst_case_total_units']} units (QUOTA_GUARD_LIMIT={QUOTA_GUARD_LIMIT})\n"
            f"{breakdown_lines}"
        )
        return 0

    cfg = get_config()
    llm_info = describe_llm_configuration(cfg)
    print(f"[LLM Config] {llm_info['banner']}")

    if args.source == "live":
        est = estimate_youtube_quota(args.max_creators)
        if est["total_units"] > QUOTA_GUARD_LIMIT and not args.allow_high_quota:
            print(
                f"ERROR: Estimated quota ({est['total_units']} units) exceeds QUOTA_GUARD_LIMIT "
                f"({QUOTA_GUARD_LIMIT}). Re-run with --allow-high-quota to override.",
                file=sys.stderr,
            )
            return 1

    api_key = os.getenv("YOUTUBE_API_KEY") or cfg.youtube_api_key
    if args.source == "live" and not api_key:
        print(
            "ERROR: --source live requires YOUTUBE_API_KEY to be set in the environment or .env. "
            "Refusing to fall back silently to fixture data.",
            file=sys.stderr,
        )
        return 1

    repo = CreatorRepository()
    workflow = create_multiagent_workflow(repository=repo)

    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "DermaGlow Botanics",
            "brand_description": "Clean, dermatologically tested ayurvedic skincare formulating bakuchiol and ceramides for Indian skin",
            "product_category": "Skincare",
            "target_niche": "Indian skincare & clean beauty",
            "target_country": "India",
            "min_followers": 10000,
            "max_followers": 100000,
            "min_engagement_rate": 2.0,
            "target_creator_count": args.max_creators,
            "data_source": args.source,
            "delivery_mode": args.delivery,
            "allow_high_quota": args.allow_high_quota,
            "interactive": args.interactive,
            **(
                {"max_search_rounds": max(1, min(MAX_SEARCH_ROUNDS, int(args.max_search_rounds)))}
                if args.max_search_rounds is not None
                else {}
            ),
        }
    }

    final_state = await workflow.ainvoke(initial_state)
    report = build_run_report_data(final_state, repo=repo, show_emails=args.show_emails)
    json_path, md_path = write_run_reports(
        final_state,
        repo=repo,
        out_dir=ROOT_DIR / "out",
        show_emails=args.show_emails,
    )

    print("=" * 80)
    print(f"SOURCE BANNER: {report['source_banner']} (actual data_source={report['data_source']})")
    print(f"DELIVERY MODE: {report['delivery_mode']} — {report['delivery_notice']}")
    print(f"LLM STATUS:    {report.get('llm_banner', llm_info['banner'])}")
    print("=" * 80)

    print("\n--- 1. Brand Brief ---")
    for k, v in report["brief"].items():
        print(f"  {k}: {v}")

    print("\n--- 2. Discovery ---")
    for r in report["discovery"]:
        f_txt = f"{r['followers']:,}" if r.get("followers") is not None else "Hidden"
        print(f"  {r['handle']} | {r['title']} | {f_txt} | {r['data_source']} | {r['url']}")

    print("\n--- 3. Evaluation ---")
    for r in report["evaluation"]:
        print(
            f"  {r['handle']} | {r['decision']} | score={r['niche_score']} | "
            f"reasoning={r['reasoning_source']} | {r['reason']}"
        )

    print("\n--- 4. Enrichment ---")
    for r in report["enrichment"]:
        print(f"  {r['creator']} ({r['handle']}) | email={r['email']} ({r['email_status']})")

    print("\n--- 5. Content Intelligence ---")
    for r in report["content_intelligence"]:
        print(
            f"  {r['creator_id']} ({r['reasoning_source']}) | themes={', '.join(r['dominant_themes'])} | "
            f"anchor=\"{r['anchor_title']}\" ({r['anchor_url']})"
        )

    print("\n--- 6. Personalized Outreach Drafts ---")
    for d in report["drafts"]:
        print(f"\n  [{d['draft_id']}] {d['draft_label']} | {d['recipient_name']} <{d['recipient_email']}>")
        print(f"  Subject:  {d['subject_line']}")
        print(f"  Anchor:   \"{d['referenced_anchor_title']}\" ({d['referenced_anchor_url']})")
        print(f"  Approval: {d['approval_status']} | Delivery: {d['delivery_status']} ({d['delivery_note']})")
        print(f"  Body:\n{d['pitch_body']}")

    print("\n--- 7. Execution Log Summary ---")
    for l in report["execution_logs"]:
        print(f"  [{l['agent_name']}] {l['action']} -> {l['status']} ({l['duration_ms']}ms)")

    print("\n--- 8. Final Stats ---")
    print(json.dumps(report["stats"], indent=2))
    print(f"\nReports saved:\n  - {json_path}\n  - {md_path}")
    if args.save_snapshot:
        snap_path = save_eval_snapshot(final_state, snapshots_dir=ROOT_DIR / "evals" / "snapshots")
        print(f"Snapshot saved (no emails or keys):\n  - {snap_path}")

    heuristic_count = report["stats"].get("heuristic_decisions_count", 0)
    if args.require_llm and heuristic_count > 0:
        fallback_steps = [
            f"{p.get('stage')}:{p.get('creator')} ({p.get('reason') or 'unknown'})"
            for p in report.get("llm_provenance", [])
            if p.get("source") == "HEURISTIC_FALLBACK"
        ]
        print(
            f"ERROR: --require-llm failed: {heuristic_count} step(s) fell back to heuristic logic: "
            + ", ".join(fallback_steps),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
