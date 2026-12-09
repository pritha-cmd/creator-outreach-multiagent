"""Phase 6.5 TDD suite: local-only evals/gravity_agent/ LangGraph evaluator on Gravity gateway (fake LLM only)."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from conftest import fake_secret

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_AGENT_DIR = ROOT_DIR / "evals" / "gravity_agent"


def _load_eval_agent_module():
    agent_py = EVAL_AGENT_DIR / "src" / "agent.py"
    spec = importlib.util.spec_from_file_location("eval_gravity_agent_src", agent_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_mini_eval_fixture(tmp_path: Path, *, include_rule_fail: bool = True) -> tuple[Path, Path]:
    snaps = tmp_path / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    creators = [
        {
            "platform": "youtube",
            "platform_id": "UC_GW_1",
            "handle": "gw_fit",
            "title": "GW Fit Creator",
            "url": "https://youtube.com/@gw_fit",
            "follower_count": 40000,
            "description": "SECRET_CHANNEL_DESC_DO_NOT_LEAK Email: hidden@example.invalid",
            "recent_content_samples": [
                {
                    "id": "v1",
                    "title": "Ceramide Moisturizer Review",
                    "url": "https://www.youtube.com/watch?v=v1",
                    "description": "Routine breakdown",
                    "views": 20000,
                    "likes": 1200,
                    "comments": 80,
                }
            ],
        },
        {
            "platform": "youtube",
            "platform_id": "UC_GW_2",
            "handle": "gw_miss",
            "title": "GW Disagreement Creator",
            "url": "https://youtube.com/@gw_miss",
            "follower_count": 32000,
            "description": "ANOTHER_SECRET_DESC Contact: miss@example.invalid",
            "recent_content_samples": [
                {
                    "id": "v2",
                    "title": "Clean Beauty Vlog",
                    "url": "https://www.youtube.com/watch?v=v2",
                    "description": "Vlog",
                    "views": 18000,
                    "likes": 1100,
                    "comments": 70,
                }
            ],
        },
    ]
    rows = [
        "snapshot,handle,human_label,note",
        "dermaglow_botanics.json,gw_fit,PASS,clear fit",
        "dermaglow_botanics.json,gw_miss,FAIL,disagree test",
    ]
    if include_rule_fail:
        creators.append(
            {
                "platform": "youtube",
                "platform_id": "UC_GW_RULE",
                "handle": "gw_rule_low_er",
                "title": "Low ER Rule Creator",
                "url": "https://youtube.com/@gw_rule_low_er",
                "follower_count": 35000,
                "description": "Skincare creator with low ER",
                "recent_content_samples": [
                    {
                        "id": "v3",
                        "title": "Serum Test",
                        "url": "https://www.youtube.com/watch?v=v3",
                        "description": "Test",
                        "views": 20000,
                        "likes": 20,
                        "comments": 5,
                    }
                ],
            }
        )
        rows.append("dermaglow_botanics.json,gw_rule_low_er,PASS,rule disagree")

    (snaps / "dermaglow_botanics_2026-12-07_test.json").write_text(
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
    lbl = tmp_path / "labels.csv"
    lbl.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return snaps, lbl


# ---------------------------------------------------------------------------
# Item 1 & 6: Folder files, manifest schema, .gitignore, README
# ---------------------------------------------------------------------------
def test_eval_agent_manifest_readme_requirements_and_gitignore():
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "evals/gravity_agent/.venv" in gitignore
    assert "evals/results/" in gitignore

    manifest_path = EVAL_AGENT_DIR / "manifest.yaml"
    assert manifest_path.exists()
    raw_yaml = manifest_path.read_text(encoding="utf-8")
    m = yaml.safe_load(raw_yaml)

    assert m["contract"] == "v1"
    assert m["name"] == "creator-eval"
    assert m["version"] == "0.1.0"
    assert m["runtime"]["framework"] == "langgraph"
    assert m["runtime"]["python"] == "3.12"
    assert m["runtime"]["entrypoint"] == "src/agent.py:graph"
    assert m["runtime"]["timeout_seconds"] == 900
    assert float(m["runtime"]["budget_usd"]) > 0
    assert "approvals" not in m
    assert "memory" not in m
    tools = (m.get("permissions") or {}).get("tools") or []
    assert tools == []

    inputs_by_name = {i["name"]: i for i in m["inputs"]}
    assert inputs_by_name["repeats"]["type"] == "number" and inputs_by_name["repeats"]["default"] == 1
    assert inputs_by_name["min_interval_seconds"]["type"] == "number" and inputs_by_name["min_interval_seconds"]["default"] == 2
    assert inputs_by_name["max_calls"]["type"] == "number" and inputs_by_name["max_calls"]["default"] == 60
    assert inputs_by_name["labels_file"]["type"] == "text" and inputs_by_name["labels_file"]["default"] == "../labels.csv"
    assert inputs_by_name["snapshots_dir"]["type"] == "text" and inputs_by_name["snapshots_dir"]["default"] == "../snapshots"

    assert (EVAL_AGENT_DIR / "requirements.txt").exists()
    readme_txt = (EVAL_AGENT_DIR / "README.md").read_text(encoding="utf-8").lower()
    assert "local-only" in readme_txt
    assert "gravity run --input repeats=1" in readme_txt
    assert "hosted" in readme_txt


# ---------------------------------------------------------------------------
# Item 1b & 4: Factory reads GRAVITY_* inside graph(), node result & artifacts
# ---------------------------------------------------------------------------
def test_eval_agent_graph_reads_env_inside_factory_and_writes_clean_result(tmp_path, monkeypatch):
    mod = _load_eval_agent_module()

    # Set GRAVITY_* AFTER module import to prove factory reads env lazily inside graph()
    token_secret = fake_secret("grv" + "_", "FAKEFAKEFAKEFAKEFAKE999")
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://gateway.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", token_secret)
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-26b-a4b-it:free")  # stale OpenRouter env must NOT override gateway!

    if str(ROOT_DIR / "src") not in sys.path:
        sys.path.insert(0, str(ROOT_DIR / "src"))
    from services.llm_service import LLMService

    long_reason = "Strong skincare fit. " + ("X" * 400)
    calls: list[str] = []

    class FakeGatewayClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    prompt = str(messages[-1].content)
                    calls.append(prompt)
                    if "gw_miss" in prompt:
                        return schema(relevance_score=9.2, reasoning=long_reason, channel_type="individual_creator")
                    return schema(relevance_score=8.6, reasoning="Skincare creator.", channel_type="individual_creator")

            return _R()

    snaps, lbl = _write_mini_eval_fixture(tmp_path, include_rule_fail=True)
    results_dir = tmp_path / "results"
    cache_file = results_dir / "cache.jsonl"

    # Build graph and inject fake client into factory-created LLMService
    wf = asyncio.run(
        mod.graph(
            results_dir=results_dir,
            cache_path=cache_file,
            db_path=tmp_path / "eval.db",
            client_factory=lambda svc: setattr(svc, "_client", FakeGatewayClient()),
        )
    )
    out = asyncio.run(
        wf.ainvoke(
            {
                "inputs": {
                    "repeats": 1,
                    "min_interval_seconds": 0,
                    "max_calls": 60,
                    "labels_file": str(lbl),
                    "snapshots_dir": str(snaps),
                }
            }
        )
    )

    res = out["result"]
    assert res["status"] == "COMPLETE"
    assert res["model"] == "openai/gpt-6-luna"
    assert "gravity.fast" in res["provider_host"]
    assert res["repeats"] == 1
    assert res["evaluated_of_total"] == "2 of 2"
    assert res["agreement_pct"] == 50.0
    assert "confusion_matrix" in res
    assert res["parse_mode_counts"]["strict"] >= 2
    assert res["model_calls_made"] == 3  # 1 preflight + 2 model creators; rule creator = 0 calls!
    assert len(res["rule_decided"]) == 1
    assert res["rule_decided"][0]["handle"] == "@gw_rule_low_er"
    assert len(res["disagreements"]) == 1
    dis = res["disagreements"][0]
    assert dis["handle"] == "@gw_miss"
    assert dis["human_label"] == "FAIL"
    assert dis["model_decision"] == "PASS"
    assert len(dis["reason"]) <= 300

    # No descriptions, no emails, no secrets in result or saved artifacts
    dumped = json.dumps(res)
    assert "SECRET_CHANNEL_DESC_DO_NOT_LEAK" not in dumped
    assert "ANOTHER_SECRET_DESC" not in dumped
    assert "hidden@example.invalid" not in dumped
    assert token_secret not in dumped

    md_files = list(results_dir.glob("eval_*.md"))
    json_files = list(results_dir.glob("eval_*.json"))
    assert len(md_files) == 1 and len(json_files) == 1
    assert "SECRET_CHANNEL_DESC_DO_NOT_LEAK" not in md_files[0].read_text(encoding="utf-8")
    assert token_secret not in json_files[0].read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Item 3 & 4: Preflight failure -> INVALID, max_calls -> PARTIAL, repeats>1 stability
# ---------------------------------------------------------------------------
def test_eval_agent_preflight_invalid_max_calls_partial_and_repeats_stability(tmp_path, monkeypatch):
    mod = _load_eval_agent_module()
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://gateway.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok_test")

    snaps, lbl = _write_mini_eval_fixture(tmp_path, include_rule_fail=False)

    # Case A: Preflight fails with AUTH_ERROR -> INVALID, 0 creator calls
    class DeadAuthClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    err = Exception("401 Unauthorized")
                    err.status_code = 401
                    err.response = httpx.Response(401, text="Unauthorized")
                    raise err

            return _R()

    wf_dead = asyncio.run(
        mod.graph(
            results_dir=tmp_path / "r_dead",
            cache_path=tmp_path / "r_dead" / "cache.jsonl",
            db_path=tmp_path / "dead.db",
            client_factory=lambda svc: setattr(svc, "_client", DeadAuthClient()),
        )
    )
    out_dead = asyncio.run(
        wf_dead.ainvoke(
            {"inputs": {"repeats": 1, "min_interval_seconds": 0, "max_calls": 60, "labels_file": str(lbl), "snapshots_dir": str(snaps)}}
        )
    )
    assert out_dead["result"]["status"] == "INVALID"
    assert out_dead["result"]["error_class_counts"]["AUTH_ERROR"] == 1
    assert out_dead["result"]["model_calls_made"] == 1

    # Case B: max_calls=2 -> 1 preflight + 1 creator -> PARTIAL
    class OkClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    return schema(relevance_score=8.5, reasoning="ok", channel_type="individual_creator")

            return _R()

    wf_partial = asyncio.run(
        mod.graph(
            results_dir=tmp_path / "r_part",
            cache_path=tmp_path / "r_part" / "cache.jsonl",
            db_path=tmp_path / "part.db",
            client_factory=lambda svc: setattr(svc, "_client", OkClient()),
        )
    )
    out_part = asyncio.run(
        wf_partial.ainvoke(
            {"inputs": {"repeats": 1, "min_interval_seconds": 0, "max_calls": 2, "labels_file": str(lbl), "snapshots_dir": str(snaps)}}
        )
    )
    assert out_part["result"]["status"] == "PARTIAL"

    # Case C: repeats=3 stability with decision flips reported per creator
    flip_counts: dict[str, int] = {"gw_fit": 0, "gw_miss": 0}

    class FlippingClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    txt = str(messages[-1].content)
                    if "preflight minimal check" in txt.lower():
                        return schema(relevance_score=8.5, reasoning="preflight ok", channel_type="individual_creator")
                    if "gw_fit" in txt:
                        flip_counts["gw_fit"] += 1
                        score = 3.0 if flip_counts["gw_fit"] == 2 else 9.0  # PASS, FAIL, PASS -> 2 changes
                        return schema(relevance_score=score, reasoning="flip check", channel_type="individual_creator")
                    return schema(relevance_score=3.0, reasoning="consistent fail", channel_type="individual_creator")

            return _R()

    wf_rep = asyncio.run(
        mod.graph(
            results_dir=tmp_path / "r_rep",
            cache_path=tmp_path / "r_rep" / "cache.jsonl",
            db_path=tmp_path / "rep.db",
            client_factory=lambda svc: setattr(svc, "_client", FlippingClient()),
        )
    )
    out_rep = asyncio.run(
        wf_rep.ainvoke(
            {"inputs": {"repeats": 3, "min_interval_seconds": 0, "max_calls": 60, "labels_file": str(lbl), "snapshots_dir": str(snaps)}}
        )
    )
    res_rep = out_rep["result"]
    assert res_rep["repeats"] == 3
    assert res_rep["stability_pct"] == 50.0  # 1 stable out of 2
    by_h = {row["handle"]: row for row in res_rep["per_creator_stability"]}
    assert by_h["@gw_fit"]["changed_count"] == 2
    assert by_h["@gw_miss"]["changed_count"] == 0
