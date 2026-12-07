"""Phase 6.6 TDD suite: repeat-level agreement, majority vote w/ ties, threshold distances, flip classes, and cache line."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from services.llm_service import LLMService
from utils.config import SystemConfig


def _write_scripted_fixture(tmp_path: Path) -> tuple[Path, Path]:
    snaps = tmp_path / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    handles_labels = [
        ("c_stable", "PASS"),
        ("c_rf_flip", "REVIEW"),
        ("c_pr_flip", "PASS"),
        ("c_pf_flip", "PASS"),
        ("c_tie", "REVIEW"),
    ]
    creators = [
        {
            "platform": "youtube",
            "platform_id": f"UC_{h}",
            "handle": h,
            "title": f"Creator {h}",
            "url": f"https://youtube.com/@{h}",
            "follower_count": 35000,
            "description": f"PRIVATE_DESC_{h} email_{h}@example.invalid",
            "recent_content_samples": [
                {
                    "id": f"v_{h}",
                    "title": "Skincare Routine",
                    "url": f"https://www.youtube.com/watch?v=v_{h}",
                    "description": "Review",
                    "views": 20000,
                    "likes": 1200,
                    "comments": 80,
                }
            ],
        }
        for h, _ in handles_labels
    ]
    (snaps / "dermaglow_botanics_2026-12-07_p66.json").write_text(
        json.dumps(
            {
                "snapshot_version": 1,
                "data_source": "LIVE_API",
                "brief": {
                    "brand_name": "DermaGlow Botanics",
                    "brand_description": "Clean ayurvedic skincare",
                    "product_category": "Skincare",
                    "target_niche": "Indian skincare",
                    "target_country": "India",
                    "min_followers": 10000,
                    "max_followers": 100000,
                    "min_engagement_rate": 2.0,
                },
                "creators": creators,
            }
        ),
        encoding="utf-8",
    )
    rows = ["snapshot,handle,human_label,note"] + [f"dermaglow_botanics.json,{h},{lbl}," for h, lbl in handles_labels]
    lbl = tmp_path / "labels.csv"
    lbl.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return snaps, lbl


def test_repeat_agreement_majority_vote_ties_threshold_distance_and_flip_classification(tmp_path):
    from scripts.eval_run import format_eval_report, run_evaluation_harness

    snaps, lbl = _write_scripted_fixture(tmp_path)
    cache_file = tmp_path / "results" / "cache.jsonl"

    # Scripted per-repeat scores:
    # - c_stable:  [8.5, 8.7, 8.6] -> PASS, PASS, PASS (majority=PASS == gold, stable, dist=1.5)
    # - c_rf_flip: [4.2, 3.8, 4.1] -> REVIEW, FAIL, REVIEW (majority=REVIEW == gold, REVIEW<->FAIL, spans=True, dist=0.1)
    # - c_pr_flip: [7.2, 6.8, 7.1] -> PASS, REVIEW, PASS (majority=PASS == gold, PASS<->REVIEW, spans=True, dist=0.1)
    # - c_pf_flip: [8.0, 3.0, 8.2] -> PASS, FAIL, PASS (majority=PASS == gold, PASS<->FAIL, spans=True, dist=1.0)
    # - c_tie:     [8.0, 5.0, 2.0] -> PASS, REVIEW, FAIL (3-way tie -> resolves to REVIEW == gold, majority_unclear=True)
    script = {
        "c_stable": [8.5, 8.7, 8.6],
        "c_rf_flip": [4.2, 3.8, 4.1],
        "c_pr_flip": [7.2, 6.8, 7.1],
        "c_pf_flip": [8.0, 3.0, 8.2],
        "c_tie": [8.0, 5.0, 2.0],
    }
    call_idx = {h: 0 for h in script}

    class ScriptedClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    txt = str(messages[-1].content)
                    for h, scores in script.items():
                        if f"@{h}" in txt:
                            i = min(call_idx[h], len(scores) - 1)
                            call_idx[h] += 1
                            return schema(
                                relevance_score=scores[i],
                                reasoning=f"Scripted run {i+1} for {h}",
                                is_safe_for_brand=True,
                                channel_type="individual_creator",
                            )
                    raise AssertionError(f"Unexpected handle in prompt: {txt[:80]}")

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m-p66", openrouter_api_key="or-fake"))
    svc._client = ScriptedClient()

    # First run with repeats=1 so repeat 1 gets cached, then run repeats=3 so repeat 1 is from cache and 2,3 are live
    res_r1 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e1.db",
        )
    )
    assert res_r1["agreement_pct"] == 80.0  # on repeat 1 alone: c_tie scored 8.0 (PASS != REVIEW), other 4 agreed -> 4/5 = 80.0%

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=3,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e3.db",
        )
    )

    # Headline agreement MUST be majority vote (all 5 agree with gold after tie->REVIEW -> 100.0%)
    assert res["agreement_pct"] == 100.0
    assert res["unclear_majority_count"] == 1
    assert len(res["agreement_by_repeat"]) == 3
    assert res["agreement_by_repeat"][0]["agreement_pct"] == 80.0   # Repeat 1: 4/5
    assert res["agreement_by_repeat"][1]["agreement_pct"] == 40.0   # Repeat 2: 2/5 (c_stable, c_tie)
    assert res["agreement_by_repeat"][2]["agreement_pct"] == 80.0   # Repeat 3: 4/5 (all except c_tie)
    assert "repeat 1" in res["repeat_cache_summary"].lower()

    assert res["flip_class_counts"]["REVIEW<->FAIL"] == 1
    assert res["flip_class_counts"]["PASS<->REVIEW"] == 1
    assert res["flip_class_counts"]["PASS<->FAIL"] >= 1
    assert "@c_pf_flip" in res["pass_fail_flips"]

    details = {d["handle"]: d for d in res["per_creator_details"]}
    assert details["@c_stable"]["spans_threshold"] is False
    assert details["@c_stable"]["distance_to_nearest_threshold"] == 1.5
    assert details["@c_rf_flip"]["spans_threshold"] is True
    assert details["@c_rf_flip"]["flip_class"] == "REVIEW<->FAIL"
    assert details["@c_rf_flip"]["distance_to_nearest_threshold"] == 0.1
    assert details["@c_pr_flip"]["flip_class"] == "PASS<->REVIEW"
    assert details["@c_tie"]["is_tie"] is True
    assert details["@c_tie"]["majority_decision"] == "REVIEW"
    assert len(details["@c_stable"]["repeats"]) == 3
    assert details["@c_stable"]["repeats"][0]["from_cache"] is True
    assert details["@c_stable"]["repeats"][1]["from_cache"] is False
    assert details["@c_stable"]["repeats"][0]["channel_type"] == "individual_creator"

    report = format_eval_report(res)
    assert "majority vote" in report.lower()
    assert "PASS<->FAIL" in report
    assert "tie" in report.lower()
    assert "PRIVATE_DESC" not in report
    assert "example.invalid" not in report


def test_eval_agent_persists_phase66_tables_in_md_json_and_compact_result(tmp_path, monkeypatch):
    agent_py = ROOT_DIR / "evals" / "gravity_agent" / "src" / "agent.py"
    spec = importlib.util.spec_from_file_location("eval_gw_p66", agent_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv("GRAVITY_LLM_URL", "https://gateway.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok_p66")

    snaps, lbl = _write_scripted_fixture(tmp_path)
    results_dir = tmp_path / "results"
    cache_file = results_dir / "cache.jsonl"

    class FixedFlipClient:
        def __init__(self):
            self.counts = {}

        def with_structured_output(self, schema):
            parent = self

            class _R:
                async def ainvoke(self, messages):
                    txt = str(messages[-1].content)
                    if "preflight minimal check" in txt.lower():
                        return schema(relevance_score=8.0, reasoning="ok", channel_type="individual_creator")
                    if "@c_rf_flip" in txt:
                        parent.counts["rf"] = parent.counts.get("rf", 0) + 1
                        sc = 3.9 if parent.counts["rf"] == 2 else 4.2
                        return schema(relevance_score=sc, reasoning="borderline", channel_type="individual_creator")
                    return schema(relevance_score=8.5, reasoning="fit", channel_type="individual_creator")

            return _R()

    wf = asyncio.run(
        mod.graph(
            results_dir=results_dir,
            cache_path=cache_file,
            db_path=tmp_path / "gw_p66.db",
            client_factory=lambda svc: setattr(svc, "_client", FixedFlipClient()),
        )
    )
    out = asyncio.run(
        wf.ainvoke(
            {"inputs": {"repeats": 3, "min_interval_seconds": 0, "max_calls": 60, "labels_file": str(lbl), "snapshots_dir": str(snaps)}}
        )
    )
    res = out["result"]
    assert "agreement_by_repeat" in res
    assert "unclear_majority_count" in res
    assert "flip_class_counts" in res
    assert "repeat_cache_summary" in res
    assert "per_creator_details" in res

    md_file = next(results_dir.glob("eval_*.md"))
    json_file = next(results_dir.glob("eval_*.json"))
    md_txt = md_file.read_text(encoding="utf-8")
    json_data = json.loads(json_file.read_text(encoding="utf-8"))
    assert "majority vote" in md_txt.lower()
    assert "agreement_by_repeat" in json_data
    assert "per_creator_details" in json_data
    assert "PRIVATE_DESC" not in md_txt
    assert "PRIVATE_DESC" not in json.dumps(json_data)
