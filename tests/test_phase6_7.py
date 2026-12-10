"""Phase 6.7 TDD suite: eval temperature override, UNSUPPORTED_PARAMETER, temp-scoped cache key, channel_type fallback text, FAIL cause & score spread stats."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from agents.evaluation_agent import NicheRelevanceAssessment
from services.llm_service import LLMService
from utils.config import SystemConfig


def _write_p67_fixture(tmp_path: Path) -> tuple[Path, Path]:
    snaps = tmp_path / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    creators = [
        {
            "platform": "youtube",
            "platform_id": "UC_1",
            "handle": "creator_score_fail",
            "title": "Score Fail",
            "url": "https://youtube.com/@creator_score_fail",
            "follower_count": 30000,
            "description": "Skincare tips",
            "recent_content_samples": [
                {"id": "v1", "title": "Routine", "url": "https://youtube.com/watch?v=v1", "views": 20000, "likes": 1200, "comments": 80}
            ],
        },
        {
            "platform": "youtube",
            "platform_id": "UC_2",
            "handle": "creator_brand_fail",
            "title": "Brand Store Official",
            "url": "https://youtube.com/@creator_brand_fail",
            "follower_count": 35000,
            "description": "Official brand channel",
            "recent_content_samples": [
                {"id": "v2", "title": "Brand Ad", "url": "https://youtube.com/watch?v=v2", "views": 20000, "likes": 1200, "comments": 80}
            ],
        },
    ]
    (snaps / "dermaglow_botanics_2026-12-07_p67.json").write_text(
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
    lbl.write_text(
        "snapshot,handle,human_label,note\n"
        "dermaglow_botanics.json,creator_score_fail,FAIL,\n"
        "dermaglow_botanics.json,creator_brand_fail,FAIL,\n",
        encoding="utf-8",
    )
    return snaps, lbl


# ---------------------------------------------------------------------------
# Item 1: Evaluation-only temperature override; default leaves client unchanged
# ---------------------------------------------------------------------------
def test_llm_service_temperature_override_and_unset_preserves_production(monkeypatch):
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://llm.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok")

    svc_default = LLMService()
    client_default = svc_default.get_client()
    assert client_default.temperature == 0.3
    assert svc_default.resolved_temperature() is None

    svc_zero = LLMService(temperature=0.0)
    client_zero = svc_zero.get_client()
    assert client_zero.temperature == 0.0
    assert svc_zero.resolved_temperature() == 0.0

    # Manifest must expose optional temperature input with no fixed override default
    manifest = yaml.safe_load((ROOT_DIR / "evals" / "gravity_agent" / "manifest.yaml").read_text(encoding="utf-8"))
    inputs_by_name = {i["name"]: i for i in manifest["inputs"]}
    assert "temperature" in inputs_by_name
    assert inputs_by_name["temperature"]["type"] == "number"
    assert inputs_by_name["temperature"]["required"] is False


# ---------------------------------------------------------------------------
# Item 2: Unsupported temperature rejection -> UNSUPPORTED_PARAMETER, no retries, stop preflight
# ---------------------------------------------------------------------------
def test_unsupported_temperature_classified_not_retried_and_stops_preflight(tmp_path):
    from scripts.eval_run import format_eval_report, run_evaluation_harness
    from services.llm_service import classify_llm_failure

    err = Exception("Error code: 400 - Unsupported value: 'temperature' does not support 0.0 with this model")
    err.status_code = 400
    err.response = httpx.Response(400, text="Unsupported value: 'temperature' does not support 0.0 with this model")
    diag = classify_llm_failure(err)
    assert diag["error_class"] == "UNSUPPORTED_PARAMETER"

    snaps, lbl = _write_p67_fixture(tmp_path)
    calls = {"n": 0}

    class RejectTempClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    calls["n"] += 1
                    raise err

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="gpt-temp-test", openrouter_api_key="or-x"), temperature=0.0)
    svc._client = RejectTempClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            preflight=True,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            db_path=tmp_path / "e.db",
        )
    )
    assert calls["n"] == 1  # ZERO retries and ZERO creator calls after preflight rejection
    assert res["status"] == "INVALID"
    assert res["preflight_ok"] is False
    assert res["error_class_counts"]["UNSUPPORTED_PARAMETER"] == 1
    assert "temperature override not supported by this model" in format_eval_report(res).lower()


# ---------------------------------------------------------------------------
# Item 3: Cache key includes temperature ("default" vs numeric) & legacy reuse
# ---------------------------------------------------------------------------
def test_cache_key_separates_temperature_zero_from_default_and_reuses_legacy(tmp_path):
    from agents.evaluation_agent import get_evaluation_prompt_hash
    from scripts.eval_run import run_evaluation_harness

    snaps, lbl = _write_p67_fixture(tmp_path)
    cache_file = tmp_path / "cache.jsonl"
    current_prompt_hash = get_evaluation_prompt_hash()

    # Seed legacy cache entries (no "temperature" field, no "channel_type" field) for openrouter/m1
    legacy_rows = [
        {
            "snapshot": "dermaglow_botanics_2026-12-07_p67.json",
            "handle": "creator_score_fail",
            "repeat": 0,
            "provider_host": "openrouter.ai",
            "model": "m1",
            "prompt_hash": current_prompt_hash,
            "decision": "FAIL",
            "score": 2.5,
            "reasoning_source": "LLM",
            "parse_mode": "strict",
            "reason": "old cached",
        },
        {
            "snapshot": "dermaglow_botanics_2026-12-07_p67.json",
            "handle": "creator_brand_fail",
            "repeat": 0,
            "provider_host": "openrouter.ai",
            "model": "m1",
            "prompt_hash": current_prompt_hash,
            "decision": "FAIL",
            "score": 8.0,
            "reasoning_source": "LLM",
            "parse_mode": "strict",
            "reason": "brand cached",
        },
    ]
    cache_file.write_text("\n".join(json.dumps(r) for r in legacy_rows) + "\n", encoding="utf-8")

    class CountClient:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _R:
                async def ainvoke(self, messages):
                    parent.calls += 1
                    txt = str(messages[-1].content)
                    if "creator_brand_fail" in txt:
                        return schema(relevance_score=8.0, reasoning="brand", channel_type="brand_or_business")
                    return schema(relevance_score=2.5, reasoning="off topic", channel_type="individual_creator")

            return _R()

    # 1. Running with temperature=0 MUST NOT reuse legacy default cache entries
    svc_zero = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"), temperature=0.0)
    c_zero = CountClient()
    svc_zero._client = c_zero
    res_zero = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc_zero,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_z.db",
        )
    )
    assert res_zero["cache_hits"] == 0
    assert c_zero.calls == 2

    # 2. Running with default temperature (unset=None) MUST reuse legacy entries without temperature field
    svc_def = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"), temperature=None)
    c_def = CountClient()
    svc_def._client = c_def
    res_def = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc_def,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_d.db",
        )
    )
    assert res_def["cache_hits"] == 2
    assert c_def.calls == 0


# ---------------------------------------------------------------------------
# Items 4 & 5: channel_type legacy text, FAIL causes, temperature_used, score spreads & mean abs diff
# ---------------------------------------------------------------------------
def test_channel_type_legacy_label_fail_causes_and_score_spread_summary(tmp_path):
    from agents.evaluation_agent import get_evaluation_prompt_hash
    from scripts.eval_run import format_eval_report, run_evaluation_harness

    snaps, lbl = _write_p67_fixture(tmp_path)
    cache_file = tmp_path / "cache.jsonl"

    # Seed legacy repeat 0 without channel_type on creator_score_fail only
    cache_file.write_text(
        json.dumps(
            {
                "snapshot": "dermaglow_botanics_2026-12-07_p67.json",
                "handle": "creator_score_fail",
                "repeat": 0,
                "provider_host": "openrouter.ai",
                "model": "m1",
                "prompt_hash": get_evaluation_prompt_hash(),
                "decision": "FAIL",
                "score": 2.0,
                "reasoning_source": "LLM",
                "parse_mode": "strict",
                "reason": "low relevance",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    idx_counter = {"creator_score_fail": 0, "creator_brand_fail": 0}

    class ScriptClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    txt = str(messages[-1].content)
                    if "creator_score_fail" in txt:
                        idx_counter["creator_score_fail"] += 1
                        # Cached repeat 0 had score 2.0; repeat 1 gets 3.5 -> spread = 1.5, abs diff = 1.5
                        return schema(relevance_score=3.5, reasoning="low score", channel_type="individual_creator")
                    idx_counter["creator_brand_fail"] += 1
                    # Repeat 0 gets 8.0, repeat 1 gets 8.5 -> spread = 0.5, abs diff = 0.5, brand_or_business FAIL!
                    sc = 8.0 if idx_counter["creator_brand_fail"] == 1 else 8.5
                    return schema(relevance_score=sc, reasoning="brand account", channel_type="brand_or_business")

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"), temperature=None)
    svc._client = ScriptClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=2,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_sp.db",
        )
    )

    assert "default" in str(res["temperature_used"]).lower()
    assert res["largest_score_spread"] == 1.5
    assert res["mean_abs_score_diff"] == 1.0  # mean of |3.5 - 2.0|=1.5 and |8.5 - 8.0|=0.5 -> 1.0

    details = {d["handle"]: d for d in res["per_creator_details"]}
    # Legacy cached repeat 0 lacked channel_type -> friendly string, NOT None
    assert details["@creator_score_fail"]["repeats"][0]["channel_type"] == "n/a (cached before channel_type was stored)"
    assert details["@creator_score_fail"]["repeats"][1]["channel_type"] == "individual_creator"
    assert details["@creator_score_fail"]["score_spread"] == 1.5
    assert "score band" in details["@creator_score_fail"]["fail_cause"].lower()

    assert details["@creator_brand_fail"]["score_spread"] == 0.5
    assert "channel_type=brand_or_business" in details["@creator_brand_fail"]["fail_cause"]

    txt = format_eval_report(res)
    assert "type=None" not in txt
    assert "n/a (cached before channel_type was stored)" in txt
    assert "score band" in txt.lower()
    assert "channel_type=brand_or_business" in txt
    assert "1.5" in txt and "1.0" in txt


def test_eval_agent_forwards_temperature_input_and_outputs_summary_fields(tmp_path, monkeypatch):
    agent_py = ROOT_DIR / "evals" / "gravity_agent" / "src" / "agent.py"
    spec = importlib.util.spec_from_file_location("eval_gw_p67", agent_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv("GRAVITY_LLM_URL", "https://gateway.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok_p67")
    snaps, lbl = _write_p67_fixture(tmp_path)
    results_dir = tmp_path / "results"
    captured_temps: list[float | None] = []

    class OkFailClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    return schema(relevance_score=2.0, reasoning="low fit", channel_type="individual_creator")

            return _R()

    def _inject(svc):
        captured_temps.append(svc.resolved_temperature())
        svc._client = OkFailClient()

    wf = asyncio.run(
        mod.graph(
            results_dir=results_dir,
            cache_path=results_dir / "cache.jsonl",
            db_path=tmp_path / "gw_p67.db",
            client_factory=_inject,
        )
    )
    out = asyncio.run(
        wf.ainvoke(
            {
                "inputs": {
                    "repeats": 1,
                    "min_interval_seconds": 0,
                    "max_calls": 60,
                    "temperature": 0,
                    "labels_file": str(lbl),
                    "snapshots_dir": str(snaps),
                }
            }
        )
    )
    res = out["result"]
    assert res["temperature_used"] == "0.0"
    assert len(str(res["prompt_hash"])) == 8
    assert "largest_score_spread" in res
    assert "mean_abs_score_diff" in res


# ---------------------------------------------------------------------------
# Phase 7.2: Prompt hash cache invalidation & de-contamination checks
# ---------------------------------------------------------------------------
def test_prompt_hash_invalidates_cache_on_one_char_change_and_rejects_legacy_prompt(tmp_path, monkeypatch):
    import agents.evaluation_agent as eval_mod
    from agents.evaluation_agent import EVALUATION_PROMPT_TEMPLATE, get_evaluation_prompt_hash
    from scripts.eval_run import _load_cache, format_eval_report, run_evaluation_harness

    snaps, lbl = _write_p67_fixture(tmp_path)
    cache_file = tmp_path / "cache.jsonl"

    # Seed an entry WITHOUT prompt_hash -> must load as "legacy-prompt" and NEVER be reused
    cache_file.write_text(
        json.dumps(
            {
                "snapshot": "dermaglow_botanics_2026-12-07_p67.json",
                "handle": "creator_score_fail",
                "repeat": 0,
                "provider_host": "openrouter.ai",
                "model": "m1",
                "temperature": "0.0",
                "decision": "FAIL",
                "score": 1.0,
                "reasoning_source": "LLM",
                "parse_mode": "strict",
                "reason": "legacy without prompt_hash",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = _load_cache(cache_file)
    assert any(k[-1] == "legacy-prompt" for k in loaded)

    class CountClient:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _R:
                async def ainvoke(self, messages):
                    parent.calls += 1
                    return schema(relevance_score=2.5, reasoning="off topic", channel_type="individual_creator")

            return _R()

    # 1. Run with current prompt -> misses legacy-prompt entry, writes new entries with 8-char prompt_hash
    h1 = get_evaluation_prompt_hash()
    assert len(h1) == 8 and all(c in "0123456789abcdef" for c in h1)
    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"), temperature=0.0)
    c1 = CountClient()
    svc._client = c1
    res1 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_p1.db",
        )
    )
    assert res1["cache_hits"] == 0
    assert c1.calls == 2
    assert res1["prompt_hash"] == h1
    assert f"Prompt: {h1}" in format_eval_report(res1)

    # 2. Unchanged prompt -> hits cache for both creators (0 model calls)
    c2 = CountClient()
    svc._client = c2
    res2 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_p2.db",
        )
    )
    assert res2["cache_hits"] == 2
    assert c2.calls == 0

    # 3. Change ONE character in EVALUATION_PROMPT_TEMPLATE -> hash changes & cache misses
    monkeypatch.setattr(eval_mod, "EVALUATION_PROMPT_TEMPLATE", EVALUATION_PROMPT_TEMPLATE + " ")
    h3 = get_evaluation_prompt_hash()
    assert len(h3) == 8 and h3 != h1

    c3 = CountClient()
    svc._client = c3
    res3 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e_p3.db",
        )
    )
    assert res3["cache_hits"] == 0
    assert c3.calls == 2
    assert res3["prompt_hash"] == h3
    assert f"Prompt: {h3}" in format_eval_report(res3)


def test_evaluation_and_content_prompts_exclude_real_eval_channel_names():
    from agents.evaluation_agent import EVALUATION_PROMPT_TEMPLATE

    eval_src = (ROOT_DIR / "src" / "agents" / "evaluation_agent.py").read_text(encoding="utf-8")
    content_src = (ROOT_DIR / "src" / "agents" / "content_agent.py").read_text(encoding="utf-8")
    assert "Run With Bala" not in EVALUATION_PROMPT_TEMPLATE
    assert "Sample Runner Diaries" in EVALUATION_PROMPT_TEMPLATE
    for src_text in (eval_src, content_src):
        assert "Run With Bala" not in src_text
        assert "RunWithBala" not in src_text

