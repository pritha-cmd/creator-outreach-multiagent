"""Phase 6.1 tests: evaluation snapshot capture by handle, no-overwrite filenames, briefs, labels & eval guard."""

import asyncio
import csv
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from agents.evaluation_agent import NicheRelevanceAssessment
from conftest import fake_secret
from models.creator import DiscoveredCreator
from models.schemas import BrandBrief, Platform
from services.llm_service import LLMService
from tools.youtube_search import QUOTA_GUARD_LIMIT, YouTubeSearchAdapter


def _sample_brief() -> BrandBrief:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
    )


def _sample_creator(handle: str = "sample_creator_a", desc: str = "Skincare creator in Mumbai.") -> DiscoveredCreator:
    return DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id="UC_SAMPLE_A_1",
        handle=handle,
        title="Sample Creator A",
        url=f"https://www.youtube.com/@{handle}",
        follower_count=45000,
        country="IN",
        language="en",
        description=desc,
        recent_content_samples=[
            {
                "id": "vid_1",
                "title": "Honest Barrier Repair Routine",
                "url": "https://www.youtube.com/watch?v=vid_1",
                "description": "Full review of ceramide moisturizers. Contact hello@sample-creator-a.invalid for PR.",
                "views": 22000,
                "likes": 1100,
                "comments": 65,
                "published_at": "2026-11-20T10:00:00Z",
            }
        ],
        data_source="LIVE_API",
    )


# ---------------------------------------------------------------------------
# Item 1: No overwrites on snapshot export & run import
# ---------------------------------------------------------------------------
def test_snapshot_never_overwrites_same_brand_and_date(tmp_path):
    from evals.snapshot_utils import import_snapshot_from_run_json, save_eval_snapshot

    snapshots_dir = tmp_path / "snapshots"
    run1 = tmp_path / "run_20261205_100000.json"
    run2 = tmp_path / "run_20261205_100000.json"
    payload = {
        "run_id": "run_20261205_100000",
        "brief": _sample_brief().model_dump(mode="json"),
        "data_source": "LIVE_API",
        "discovery": [{"handle": "@sample_creator_a", "title": "Avery", "followers": 45000, "url": "https://youtube.com/@sample_creator_a"}],
        "evaluation": [],
    }
    run1.write_text(json.dumps(payload), encoding="utf-8")

    # Import twice on the exact same brand, date, and run_id -> must produce two distinct files
    p1, _ = import_snapshot_from_run_json(run1, snapshots_dir=snapshots_dir)
    p2, _ = import_snapshot_from_run_json(run2, snapshots_dir=snapshots_dir)

    assert p1.exists() and p2.exists()
    assert p1 != p2
    files = list(snapshots_dir.glob("*.json"))
    assert len(files) == 2

    # Direct save_eval_snapshot twice on same brand/date also produces distinct files
    s1 = save_eval_snapshot({"brand_brief": _sample_brief(), "discovered_creators": [_sample_creator()], "data_source": "LIVE_API"}, snapshots_dir=snapshots_dir)
    s2 = save_eval_snapshot({"brand_brief": _sample_brief(), "discovered_creators": [_sample_creator()], "data_source": "LIVE_API"}, snapshots_dir=snapshots_dir)
    assert s1 != s2
    assert len(list(snapshots_dir.glob("*.json"))) == 4


# ---------------------------------------------------------------------------
# Item 2: Capture by handle (mocked HTTP, literal handles, partial, quota)
# ---------------------------------------------------------------------------
def test_capture_by_handles_mocked_http_success_missing_hidden_few_videos_and_partial(tmp_path):
    from evals.snapshot_utils import save_eval_snapshot

    seen_for_handles: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if path.endswith("/channels"):
            fh = params.get("forHandle", "")
            seen_for_handles.append(fh)
            if fh == "missing_handle":
                return httpx.Response(200, json={"items": []})
            if fh == "sample.creator.":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": "UC_SAMPLE_H",
                                "snippet": {
                                    "title": "Sample Creator H",
                                    "customUrl": "@sample.creator.",
                                    "description": "Routine & skincare reviews. Reach me at creator-h@sample-creator.invalid AIzaFakeSecretKey1234",
                                    "country": "IN",
                                },
                                "statistics": {"subscriberCount": "0", "hiddenSubscriberCount": True},
                                "contentDetails": {"relatedPlaylists": {"uploads": "UU_SAMPLE_H"}},
                            }
                        ]
                    },
                )
            if fh == "few_videos":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": "UC_FEW",
                                "snippet": {
                                    "title": "Few Videos Creator",
                                    "customUrl": "@few_videos",
                                    "description": "Indian skincare creator testing cleansers.",
                                    "country": "IN",
                                },
                                "statistics": {"subscriberCount": "28000", "hiddenSubscriberCount": False},
                                "contentDetails": {"relatedPlaylists": {"uploads": "UU_FEW"}},
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "UC_SAMPLE_A",
                            "snippet": {
                                "title": "Sample Creator A",
                                "customUrl": "@sample_creator_a",
                                "description": "Clean beauty creator. Collab: hello@sample-creator-a.invalid",
                                "country": "IN",
                            },
                            "statistics": {"subscriberCount": "45000", "hiddenSubscriberCount": False},
                            "contentDetails": {"relatedPlaylists": {"uploads": "UU_SAMPLE_A"}},
                        }
                    ]
                },
            )
        if path.endswith("/playlistItems"):
            pl_id = params.get("playlistId")
            if pl_id == "UU_FEW":
                return httpx.Response(200, json={"items": [{"contentDetails": {"videoId": "v_few_1"}}, {"contentDetails": {"videoId": "v_few_2"}}]})
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"contentDetails": {"videoId": "v1"}},
                        {"contentDetails": {"videoId": "v2"}},
                    ]
                },
            )
        if path.endswith("/videos"):
            ids = params.get("id", "")
            long_desc = ("Derm review of ceramides & bakuchiol. Email pr@example.invalid. " * 10)
            items = []
            for vid in ids.split(","):
                items.append(
                    {
                        "id": vid,
                        "snippet": {"title": f"Video {vid}", "description": long_desc, "publishedAt": "2026-11-28T09:00:00Z"},
                        "statistics": {"viewCount": "30000", "likeCount": "1500", "commentCount": "90"},
                    }
                )
            return httpx.Response(200, json={"items": items})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE999"), http_client=client)

    res = asyncio.run(
        adapter.fetch_creators_by_handles(
            ["sample_creator_a", "missing_handle", "sample.creator.", "few_videos"],
            api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE999"),
        )
    )
    asyncio.run(client.aclose())

    # Trailing dot on sample.creator. MUST be passed literally (never stripped)
    assert "sample.creator." in seen_for_handles
    assert res["partial"] is False
    assert len(res["creators"]) == 3
    by_handle = {c.handle: c for c in res["creators"]}
    assert "sample.creator." in by_handle
    assert by_handle["sample.creator."].follower_count is None  # hiddenSubscriberCount=True
    assert len(by_handle["few_videos"].recent_content_samples) == 2  # <3 videos kept
    assert res["statuses"]["missing_handle"]["status"] == "skipped"

    snap_path = save_eval_snapshot(
        {
            "brand_brief": _sample_brief(),
            "discovered_creators": res["creators"],
            "data_source": "LIVE_API",
            "partial": res["partial"],
        },
        snapshots_dir=tmp_path / "snapshots",
    )
    raw_txt = snap_path.read_text(encoding="utf-8")
    assert "hello@sample-creator-a.invalid" not in raw_txt
    assert "creator-h@sample-creator.invalid" not in raw_txt
    assert "pr@example.invalid" not in raw_txt
    assert "AIzaFakeSecretKey1234" not in raw_txt
    snap_data = json.loads(raw_txt)
    for c in snap_data["creators"]:
        for s in c["recent_content_samples"]:
            assert len(s["description"]) <= 300


def test_capture_by_handles_quota_error_midway_saves_partial_snapshot(tmp_path):
    from evals.snapshot_utils import save_eval_snapshot

    call_idx = {"channels": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/channels"):
            call_idx["channels"] += 1
            if call_idx["channels"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": "UC_1",
                                "snippet": {"title": "Creator One", "customUrl": "@one", "description": "Skincare tips"},
                                "statistics": {"subscriberCount": "32000", "hiddenSubscriberCount": False},
                                "contentDetails": {"relatedPlaylists": {"uploads": "UU_1"}},
                            }
                        ]
                    },
                )
            return httpx.Response(403, json={"error": {"message": "quotaExceeded"}})
        if request.url.path.endswith("/playlistItems"):
            return httpx.Response(200, json={"items": [{"contentDetails": {"videoId": "v1"}}]})
        if request.url.path.endswith("/videos"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "v1",
                            "snippet": {"title": "Clean routine", "description": "Ceramides video", "publishedAt": "2026-11-20T00:00:00Z"},
                            "statistics": {"viewCount": "20000", "likeCount": "900", "commentCount": "50"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    adapter = YouTubeSearchAdapter(api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE999"), http_client=client)

    res = asyncio.run(adapter.fetch_creators_by_handles(["one", "two"], api_key=fake_secret("AI" + "za", "FAKEFAKEFAKE999")))
    asyncio.run(client.aclose())

    assert res["partial"] is True
    assert len(res["creators"]) == 1
    assert res["statuses"]["two"]["status"] == "skipped"
    snap_path = save_eval_snapshot(
        {
            "brand_brief": _sample_brief(),
            "discovered_creators": res["creators"],
            "data_source": "LIVE_API (partial)" if res["partial"] else "LIVE_API",
            "partial": res["partial"],
        },
        snapshots_dir=tmp_path / "snapshots",
    )
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["partial"] is True
    assert "partial" in snap["data_source"].lower()


def test_demo_run_estimate_quota_and_guard_for_snapshot_handles():
    from tools.youtube_search import estimate_handle_capture_quota

    est = estimate_handle_capture_quota(9)
    assert est["channels_list_calls"] == 9
    assert est["playlist_items_calls"] == 9
    assert est["videos_list_calls"] == 9
    assert est["total_units"] == 27

    brief_path = ROOT_DIR / "evals" / "briefs" / "dermaglow.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "demo_run.py"),
            "--brief-file",
            str(brief_path),
            "--snapshot-handles",
            "sample_creator_a,sample_creator_b,sample_creator_c,sample_creator_d,sample_creator_e,sample_creator_f,sample.creator.g,sample.creator.,sample_creator_i",
            "--estimate-quota",
        ],
        cwd=str(ROOT_DIR),
        env={k: v for k, v in __import__("os").environ.items() if k != "YOUTUBE_API_KEY"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert "27" in proc.stdout
    assert "channels" in proc.stdout.lower()

    # Passing > QUOTA_GUARD_LIMIT/3 handles without --allow-high-quota must refuse before calling API
    too_many = ",".join(f"h{i}" for i in range((QUOTA_GUARD_LIMIT // 3) + 2))
    proc_guard = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "demo_run.py"),
            "--brief-file",
            str(brief_path),
            "--snapshot-handles",
            too_many,
        ],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_guard.returncode != 0
    assert "QUOTA_GUARD_LIMIT" in proc_guard.stderr


# ---------------------------------------------------------------------------
# Items 3 & 4: Brief JSONs, labels.csv, evals/README.md
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (ROOT_DIR / "evals" / "labels.csv").exists(), reason="evals/labels.csv is private (gitignored) and not in the repo")
def test_eval_briefs_labels_and_readme_exist():
    derma = json.loads((ROOT_DIR / "evals" / "briefs" / "dermaglow.json").read_text(encoding="utf-8"))
    stride = json.loads((ROOT_DIR / "evals" / "briefs" / "stridewell.json").read_text(encoding="utf-8"))

    assert derma["brand_name"] == "DermaGlow Botanics"
    assert derma["target_country"] == "India"
    assert derma["target_niche"] == "Indian skincare"
    assert derma["min_followers"] == 10000 and derma["max_followers"] == 100000
    assert derma["min_engagement_rate"] == 2.0

    assert stride["brand_name"] == "Stridewell"
    assert stride["target_country"] == "India"
    assert stride["target_niche"] == "Indian running and fitness"
    assert stride["min_followers"] == 10000 and stride["max_followers"] == 100000
    assert stride["min_engagement_rate"] == 2.0

    readme = (ROOT_DIR / "evals" / "README.md").read_text(encoding="utf-8")
    assert "--snapshot-handles" in readme
    assert "evals/labels.csv" in readme
    assert "evals/snapshots/" in readme

    with (ROOT_DIR / "evals" / "labels.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    handles = {r["handle"] for r in rows}
    assert len(handles) >= 13
    assert any(h.endswith(".") for h in handles)
    assert any("-" in h for h in handles)


# ---------------------------------------------------------------------------
# Item 5: eval_run.py skips incomplete creators & excludes from agreement_pct
# ---------------------------------------------------------------------------
def test_eval_run_skips_incomplete_creators_without_calling_llm(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    snap_file = snaps / "dermaglow_botanics_2026-12-06_test.json"
    snap_file.write_text(
        json.dumps(
            {
                "snapshot_version": 1,
                "data_source": "IMPORTED_RUN_JSON",
                "brief": _sample_brief().model_dump(mode="json"),
                "creators": [
                    {
                        "platform": "youtube",
                        "handle": "no_desc_creator",
                        "title": "No Desc",
                        "follower_count": 30000,
                        "description": "",
                        "recent_content_samples": [
                            {"id": "v1", "title": "Routine", "views": 10000, "likes": 500, "comments": 30}
                        ],
                    },
                    {
                        "platform": "youtube",
                        "handle": "no_videos_creator",
                        "title": "No Videos",
                        "follower_count": 30000,
                        "description": "Has a channel description",
                        "recent_content_samples": [],
                    },
                    {
                        "platform": "youtube",
                        "handle": "complete_creator",
                        "title": "Complete Creator",
                        "follower_count": 35000,
                        "description": "Indian clean beauty skincare reviews",
                        "recent_content_samples": [
                            {"id": "v2", "title": "Clean Ceramide Review", "views": 20000, "likes": 1200, "comments": 80}
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    labels = tmp_path / "labels.csv"
    labels.write_text(
        "snapshot,handle,human_label,note\n"
        "dermaglow_botanics.json,no_desc_creator,PASS,incomplete\n"
        "dermaglow_botanics.json,no_videos_creator,FAIL,incomplete\n"
        "dermaglow_botanics.json,complete_creator,PASS,complete\n",
        encoding="utf-8",
    )

    fake_llm = create_autospec(LLMService, instance=True)
    fake_llm.generate_structured = AsyncMock(
        return_value=NicheRelevanceAssessment(relevance_score=9.0, reasoning="Clear fit", channel_type="individual_creator")
    )

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=labels,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=fake_llm,
            db_path=tmp_path / "eval.db",
        )
    )
    assert res["evaluated_labelled"] == 1
    assert res["agreement_pct"] == 100.0
    assert len(res["skipped_insufficient_data"]) == 2
    joined = " | ".join(res["skipped_insufficient_data"]).lower()
    assert "skipped: insufficient data" in joined
    assert "no_desc_creator" in joined
    assert "no_videos_creator" in joined
    assert fake_llm.generate_structured.call_count == 1


# ---------------------------------------------------------------------------
# Item 6: Importer warning wording
# ---------------------------------------------------------------------------
def test_importer_warning_states_cannot_be_used_for_evaluation(tmp_path):
    from evals.snapshot_utils import import_snapshot_from_run_json

    run_json = tmp_path / "run_20261205_010101.json"
    run_json.write_text(
        json.dumps(
            {
                "brief": _sample_brief().model_dump(mode="json"),
                "data_source": "LIVE_API",
                "discovery": [{"handle": "@sample_creator_a", "title": "Avery", "followers": 40000, "url": "https://youtube.com/@sample_creator_a"}],
                "evaluation": [],
            }
        ),
        encoding="utf-8",
    )
    _, warnings = import_snapshot_from_run_json(run_json, snapshots_dir=tmp_path / "snapshots")
    joined = " ".join(warnings).lower()
    assert "cannot be used for evaluation" in joined
    assert "--snapshot-handles" in joined
