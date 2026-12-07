"""Phase 6.4 TDD suite: error diagnosis, class retry policies, opt-in format example, lenient parsing, preflight, breaker, provider flexibility, reasoning safety, and gateway invariance."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from agents.evaluation_agent import EvaluationAgent, EvaluationInput, NicheRelevanceAssessment
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import DiscoveredCreator
from models.schemas import BrandBrief, Platform, QualificationCategory
from services.llm_service import LLMService
from utils.config import SystemConfig


def _brief() -> BrandBrief:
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


def _cand(handle: str, er_high: bool = True) -> DiscoveredCreator:
    return DiscoveredCreator(
        platform=Platform.YOUTUBE,
        platform_id=f"UC_{handle}",
        handle=handle,
        title=f"Creator {handle}",
        url=f"https://youtube.com/@{handle}",
        follower_count=35000,
        description="Indian skincare creator reviewing gentle cleansers and ceramide moisturizers.",
        recent_content_samples=[
            {
                "id": f"v_{handle}",
                "title": "Barrier Repair Skincare Routine",
                "url": f"https://www.youtube.com/watch?v=v_{handle}",
                "description": "Routine breakdown.",
                "views": 20000,
                "likes": 1200 if er_high else 40,
                "comments": 80 if er_high else 10,
            }
        ],
        data_source="EVAL_SNAPSHOT",
    )


def _write_snap_and_labels(tmp_path: Path, creators: list[dict], labels: list[tuple[str, str]]) -> tuple[Path, Path]:
    snaps = tmp_path / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    snap_file = snaps / "dermaglow_botanics_2026-12-06_t64.json"
    snap_file.write_text(
        json.dumps({"snapshot_version": 1, "data_source": "LIVE_API", "brief": _brief().model_dump(mode="json"), "creators": creators}),
        encoding="utf-8",
    )
    rows = ["snapshot,handle,human_label,note"] + [f"dermaglow_botanics.json,{h},{lbl}," for h, lbl in labels]
    lbl_file = tmp_path / "labels.csv"
    lbl_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return snaps, lbl_file


def _creator_dict(handle: str, er_high: bool = True) -> dict:
    return {
        "platform": "youtube",
        "platform_id": f"UC_{handle}",
        "handle": handle,
        "title": f"Creator {handle}",
        "url": f"https://youtube.com/@{handle}",
        "follower_count": 35000,
        "description": "Indian skincare reviews and tutorials.",
        "recent_content_samples": [
            {
                "id": f"v_{handle}",
                "title": "Skincare Routine Review",
                "url": f"https://www.youtube.com/watch?v=v_{handle}",
                "description": "Full review.",
                "views": 20000,
                "likes": 1200 if er_high else 40,
                "comments": 80 if er_high else 10,
            }
        ],
    }


class _FakeAPIError(Exception):
    def __init__(self, status_code: int, body: dict | str, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.body = body
        text = json.dumps(body) if isinstance(body, dict) else str(body)
        super().__init__(f"Error code: {status_code} - {text}")
        self.response = httpx.Response(status_code, text=text, headers=headers or {})


# ---------------------------------------------------------------------------
# Item 1: Error diagnosis, matching rules table, headers/metadata/masking
# ---------------------------------------------------------------------------
def test_error_diagnosis_table_extracts_status_headers_metadata_and_masks():
    from services.llm_service import ERROR_CLASS_RULES, classify_llm_failure

    assert isinstance(ERROR_CLASS_RULES, (tuple, dict, list))

    daily = classify_llm_failure(
        _FakeAPIError(
            429,
            {"error": {"message": "Rate limit exceeded: free-models-per-day", "metadata": {"raw": "Quota hit user@secret.com"}}},
            headers={"X-RateLimit-Remaining-Requests": "0", "Retry-After": "3600"},
        )
    )
    assert daily["error_class"] == "DAILY_LIMIT"
    assert daily["http_status"] == 429
    assert daily["headers"].get("Retry-After") == "3600"
    assert daily["headers"].get("X-RateLimit-Remaining-Requests") == "0"
    assert "user@secret.com" not in daily["body_excerpt"]
    assert len(daily["body_excerpt"]) <= 300

    minute = classify_llm_failure(
        _FakeAPIError(
            429,
            {"error": {"message": "Rate limit exceeded: free-models-per-min", "metadata": {"raw": "RPM exceeded"}}},
            headers={"X-RateLimit-Limit-Requests": "20", "Retry-After": "25"},
        )
    )
    assert minute["error_class"] == "MINUTE_LIMIT"
    assert minute["headers"].get("X-RateLimit-Limit-Requests") == "20"

    provider_known = classify_llm_failure(
        _FakeAPIError(429, {"error": {"message": "Provider returned error", "metadata": {"raw": "upstream 503 with key sk-secret123"}}})
    )
    assert provider_known["error_class"] == "PROVIDER_ERROR"
    assert "upstream 503" in provider_known["body_excerpt"]
    assert "sk-secret123" not in provider_known["body_excerpt"]

    # Unknown 429 wording maps to PROVIDER_ERROR
    unknown_429 = classify_llm_failure(_FakeAPIError(429, {"error": {"message": "completely unrecognized throttle wording xyz"}}))
    assert unknown_429["error_class"] == "PROVIDER_ERROR"

    auth = classify_llm_failure(_FakeAPIError(401, {"error": {"message": "Invalid API key Bearer sk-9999"}}))
    assert auth["error_class"] == "AUTH_ERROR"

    parse = classify_llm_failure(ValueError("truncated JSON response"))
    assert parse["error_class"] == "PARSE_ERROR"

    other = classify_llm_failure(RuntimeError("unexpected division error"))
    assert other["error_class"] == "OTHER"


# ---------------------------------------------------------------------------
# Item 2: Retry policy by class & hard caps (no JSON retry on 429/5xx/timeout)
# ---------------------------------------------------------------------------
def test_retry_policies_by_error_class_and_creator_caps():
    from services.llm_service import (
        MAX_MODEL_CALLS_PER_CREATOR,
        MAX_WAIT_SECONDS_PER_CREATOR,
        LLMFailureError,
    )

    assert MAX_WAIT_SECONDS_PER_CREATOR == 90.0
    assert MAX_MODEL_CALLS_PER_CREATOR == 4

    async def _run_case(exc_factory, expected_calls: int, expected_sleeps: list[float], expect_msg_substr: str | None = None):
        sleeps: list[float] = []
        calls = {"structured": 0, "text": 0}

        async def fake_sleep(sec: float):
            sleeps.append(sec)

        class Client:
            def with_structured_output(self, schema):
                class _R:
                    async def ainvoke(self, messages):
                        calls["structured"] += 1
                        res = exc_factory(calls["structured"])
                        if isinstance(res, Exception):
                            raise res
                        return schema.model_validate(res)

                return _R()

            async def ainvoke(self, messages, **kwargs):
                calls["text"] += 1
                raise AssertionError("generate_text fallback must NEVER be called for 429/5xx/auth")

        cfg = SystemConfig(llm_provider="openrouter", llm_model="google/gemma-4-31b-it:free", openrouter_api_key="or-k")
        svc = LLMService(config=cfg, sleep_fn=fake_sleep)
        svc._client = Client()

        with pytest.raises(LLMFailureError) as err_info:
            await svc.generate_structured("prompt", NicheRelevanceAssessment)
        assert calls["structured"] == expected_calls
        assert calls["text"] == 0
        assert sleeps == expected_sleeps
        if expect_msg_substr:
            assert expect_msg_substr in str(err_info.value)

    # DAILY_LIMIT: 0 retries, clear message
    asyncio.run(
        _run_case(
            lambda _n: _FakeAPIError(429, {"error": {"message": "free-models-per-day"}}),
            expected_calls=1,
            expected_sleeps=[],
            expect_msg_substr="DAILY LIMIT REACHED for google/gemma-4-31b-it:free",
        )
    )
    # MINUTE_LIMIT without Retry-After: waits 30s then 30s (at most 2 retries = 3 attempts)
    asyncio.run(
        _run_case(
            lambda _n: _FakeAPIError(429, {"error": {"message": "free-models-per-min"}}),
            expected_calls=3,
            expected_sleeps=[30.0, 30.0],
        )
    )
    # MINUTE_LIMIT with Retry-After > 65: capped at 65s; 2nd wait would exceed 90s cap -> stops early!
    asyncio.run(
        _run_case(
            lambda _n: _FakeAPIError(429, {"error": {"message": "free-models-per-min"}}, headers={"Retry-After": "120"}),
            expected_calls=2,
            expected_sleeps=[65.0],  # second 65s sleep (total 130s > 90s cap) prevented!
        )
    )
    # PROVIDER_ERROR ("Provider returned error"): max 2 retries, backoff [10.0, 20.0]
    asyncio.run(
        _run_case(
            lambda _n: _FakeAPIError(429, {"error": {"message": "Provider returned error"}}),
            expected_calls=3,
            expected_sleeps=[10.0, 20.0],
        )
    )
    # AUTH_ERROR: 0 retries
    asyncio.run(
        _run_case(
            lambda _n: _FakeAPIError(401, {"error": {"message": "Unauthorized"}}),
            expected_calls=1,
            expected_sleeps=[],
        )
    )


# ---------------------------------------------------------------------------
# Item 3: Opt-in format example (OFF by default, ON in eval_run/env/fallback)
# ---------------------------------------------------------------------------
def test_opt_in_format_example_gateway_identical_by_default_and_on_when_opted_in(monkeypatch):
    from services.llm_service import build_schema_example

    example = build_schema_example(NicheRelevanceAssessment)
    validated = NicheRelevanceAssessment.model_validate(example)
    assert validated.relevance_score == 5.0  # midpoint of [0.0, 10.0]
    assert validated.reasoning == "string"
    assert validated.channel_type == "individual_creator"  # first enum/Literal member

    recorded_prompts: list[str] = []

    class CaptureClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    recorded_prompts.append(str(messages[-1].content))
                    return schema(relevance_score=8.0, reasoning="ok", channel_type="individual_creator")

            return _R()

    # Default gateway path: byte-identical prompt, NO example
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://llm.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok")
    monkeypatch.delenv("LLM_FORMAT_EXAMPLE", raising=False)
    svc_default = LLMService()
    svc_default._client = CaptureClient()
    asyncio.run(svc_default.generate_structured("RAW PROMPT ONLY", NicheRelevanceAssessment))
    assert recorded_prompts[-1] == "RAW PROMPT ONLY"

    # Case (b): env flag LLM_FORMAT_EXAMPLE=1
    monkeypatch.setenv("LLM_FORMAT_EXAMPLE", "1")
    svc_env = LLMService(config=SystemConfig(llm_provider="openrouter", llm_format_example=True, openrouter_api_key="k"))
    svc_env._client = CaptureClient()
    asyncio.run(svc_env.generate_structured("RAW PROMPT ONLY", NicheRelevanceAssessment))
    assert "RAW PROMPT ONLY" in recorded_prompts[-1]
    assert '"relevance_score": 5.0' in recorded_prompts[-1]

    # Case (a): opt-in via LLMService(include_format_example=True)
    monkeypatch.delenv("LLM_FORMAT_EXAMPLE", raising=False)
    svc_opt = LLMService(config=SystemConfig(llm_provider="openrouter", openrouter_api_key="k"), include_format_example=True)
    svc_opt._client = CaptureClient()
    asyncio.run(svc_opt.generate_structured("RAW PROMPT ONLY", NicheRelevanceAssessment))
    assert '"relevance_score": 5.0' in recorded_prompts[-1]

    # Case (c): PARSE_ERROR single fallback call injects format example
    fallback_prompts: list[str] = []

    class ParseFailThenTextClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    raise ValueError("structured output failed json parse")

            return _R()

        async def ainvoke(self, messages, **kwargs):
            fallback_prompts.append(str(messages[-1].content))
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "relevance_score": 7.5,
                        "reasoning": "Skincare tutorial creator.",
                        "is_safe_for_brand": True,
                        "channel_type": "individual_creator",
                    }
                )
            )

    svc_fb = LLMService(config=SystemConfig(llm_provider="openrouter", openrouter_api_key="k"))
    svc_fb._client = ParseFailThenTextClient()
    res = asyncio.run(svc_fb.generate_structured("RAW PROMPT ONLY", NicheRelevanceAssessment))
    assert res.relevance_score == 7.5
    assert len(fallback_prompts) == 1
    assert '"relevance_score": 5.0' in fallback_prompts[0]


# ---------------------------------------------------------------------------
# Item 4 & Item 8: Lenient parsing, reasoning-block stripping, truncation = PARSE_ERROR
# ---------------------------------------------------------------------------
def test_lenient_parsing_and_reasoning_stripping_and_truncation():
    from services.llm_service import STRUCTURED_CALL_MAX_TOKENS, LLMFailureError, parse_structured_text

    assert STRUCTURED_CALL_MAX_TOKENS >= 4096

    # Real numbered list output from OpenRouter log
    numbered = (
        "1. relevance_score: 9.5\n"
        "2. reasoning: Consistent skincare product reviews in Hindi and English.\n"
        "3. is_safe_for_brand: true\n"
        "4. channel_type: individual_creator\n"
    )
    obj, mode = parse_structured_text(numbered, NicheRelevanceAssessment)
    assert mode == "lines"
    assert obj.relevance_score == 9.5
    assert obj.channel_type == "individual_creator"

    # Fenced JSON & prose + JSON -> json_extract
    fenced = 'Sure! Here is my rating:\n```json\n{"relevance_score": 8.2, "reasoning": "Clean beauty channel", "is_safe_for_brand": true, "channel_type": "individual_creator"}\n```\nHope that helps!'
    obj2, mode2 = parse_structured_text(fenced, NicheRelevanceAssessment)
    assert mode2 == "json_extract"
    assert obj2.relevance_score == 8.2

    # Reasoning <think>...</think> stripped before strict JSON
    with_think = '<think>Let me analyze this channel carefully... {"wrong": 1}</think>\n{"relevance_score": 8.0, "reasoning": "Skincare tips", "is_safe_for_brand": true, "channel_type": "individual_creator"}'
    obj3, mode3 = parse_structured_text(with_think, NicheRelevanceAssessment)
    assert mode3 == "strict"
    assert obj3.relevance_score == 8.0

    # Schema echo MUST be rejected
    schema_echo = json.dumps(NicheRelevanceAssessment.model_json_schema())
    with pytest.raises(LLMFailureError) as exc_schema:
        parse_structured_text(schema_echo, NicheRelevanceAssessment)
    assert exc_schema.value.diagnosis["error_class"] == "PARSE_ERROR"

    # Missing required field MUST be rejected
    missing_field = "1. relevance_score: 8.0\n2. is_safe_for_brand: true\n3. channel_type: individual_creator"
    with pytest.raises(LLMFailureError):
        parse_structured_text(missing_field, NicheRelevanceAssessment)

    # Out-of-range score MUST be rejected
    bad_range = "1. relevance_score: 14.0\n2. reasoning: Good fit\n3. is_safe_for_brand: true\n4. channel_type: individual_creator"
    with pytest.raises(LLMFailureError):
        parse_structured_text(bad_range, NicheRelevanceAssessment)

    # Truncated reasoning/JSON -> PARSE_ERROR, not a model rejection
    truncated = "<think>Thinking about skincare videos and never finishing"
    with pytest.raises(LLMFailureError) as exc_trunc:
        parse_structured_text(truncated, NicheRelevanceAssessment)
    assert exc_trunc.value.diagnosis["error_class"] == "PARSE_ERROR"


# ---------------------------------------------------------------------------
# Items 5, 6, 9: Preflight failure, breaker stop -> PARTIAL (exit 2), --max-calls, interleaving
# ---------------------------------------------------------------------------
def test_preflight_failure_stops_before_creator_calls(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    snaps, lbl_file = _write_snap_and_labels(tmp_path, [_creator_dict("c1"), _creator_dict("c2")], [("c1", "PASS"), ("c2", "FAIL")])
    calls = {"n": 0}

    class DeadProviderClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    calls["n"] += 1
                    raise _FakeAPIError(401, {"error": {"message": "Invalid key"}})

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"))
    svc._client = DeadProviderClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            preflight=True,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            db_path=tmp_path / "eval.db",
        )
    )
    assert calls["n"] == 1  # ONLY preflight ran; 0 creator calls!
    assert res["status"] == "INVALID"
    assert res["exit_code"] == 1
    assert res["preflight_ok"] is False


def test_circuit_breaker_and_interleaved_order_and_partial_status(tmp_path):
    from scripts.eval_run import format_eval_report, run_evaluation_harness

    # Rule item (c_rule), plus 6 model items across PASS, REVIEW, FAIL
    creators = [
        _creator_dict("c_rule", er_high=False),
        _creator_dict("p1"),
        _creator_dict("p2"),
        _creator_dict("r1"),
        _creator_dict("f1"),
        _creator_dict("p3"),
        _creator_dict("p4"),
    ]
    labels = [
        ("c_rule", "PASS"),
        ("p1", "PASS"),
        ("p2", "PASS"),
        ("r1", "REVIEW"),
        ("f1", "FAIL"),
        ("p3", "PASS"),
        ("p4", "PASS"),
    ]
    snaps, lbl_file = _write_snap_and_labels(tmp_path, creators, labels)
    seen_handles: list[str] = []

    async def no_sleep(_s: float):
        pass

    class BreakerAfterTwoClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    txt = str(messages[-1].content)
                    if "preflight minimal check" in txt.lower():
                        return schema(relevance_score=8.0, reasoning="preflight ok", channel_type="individual_creator")
                    for h in ("p1", "p2", "r1", "f1", "p3", "p4"):
                        if f"@{h}" in txt:
                            seen_handles.append(h)
                            break
                    # First 2 succeed (p1, r1 in interleaved order!), next 3 fail with PROVIDER_ERROR -> breaker trips!
                    if len(seen_handles) <= 2:
                        return "1. relevance_score: 9.0\n2. reasoning: Great creator fit\n3. is_safe_for_brand: true\n4. channel_type: individual_creator"
                    raise _FakeAPIError(429, {"error": {"message": "Provider returned error"}})

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"), sleep_fn=no_sleep)
    svc._client = BreakerAfterTwoClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            preflight=True,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            sleep_fn=no_sleep,
            db_path=tmp_path / "eval.db",
        )
    )
    # Interleaved order before failures: PASS (p1), REVIEW (r1), FAIL (f1), PASS (p2), PASS (p3)
    assert seen_handles[:3] == ["p1", "r1", "f1"]
    assert res["evaluated_labelled"] == 2
    assert res["status"] == "PARTIAL"
    assert res["exit_code"] == 2
    assert res["parse_mode_counts"]["lines"] == 2
    assert res["error_class_counts"]["PROVIDER_ERROR"] == 3
    assert len(res["not_attempted_items"]) == 1  # p4 never reached

    txt = format_eval_report(res)
    assert "PROVIDER UNAVAILABLE" in txt
    assert "PARTIAL RESULT: not representative of all labelled creators" in txt
    assert "2 of 6 creators evaluated by a model" in txt


def test_max_calls_budget_stops_cleanly_as_partial(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    snaps, lbl_file = _write_snap_and_labels(
        tmp_path,
        [_creator_dict("c1"), _creator_dict("c2"), _creator_dict("c3")],
        [("c1", "PASS"), ("c2", "REVIEW"), ("c3", "FAIL")],
    )

    class AlwaysOKClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    return schema(relevance_score=8.5, reasoning="ok", channel_type="individual_creator")

            return _R()

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-x"))
    svc._client = AlwaysOKClient()

    # Budget=2 (1 preflight + 1 creator) -> stops cleanly before c2/c3
    res = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            preflight=True,
            max_calls=2,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            db_path=tmp_path / "eval.db",
        )
    )
    assert res["status"] == "PARTIAL"
    assert res["exit_code"] == 2
    assert res["evaluated_labelled"] == 1
    assert res["model_calls_made"] == 2
    assert len(res["not_attempted_items"]) == 2


# ---------------------------------------------------------------------------
# Item 7: Custom provider flags (--base-url, --model, --api-key-env) & README doc
# ---------------------------------------------------------------------------
def test_custom_openai_compatible_provider_flags_and_cache_isolation(tmp_path, monkeypatch):
    from scripts.eval_run import format_eval_report, resolve_eval_llm_config, run_evaluation_harness

    readme_txt = (ROOT_DIR / "evals" / "README.md").read_text(encoding="utf-8")
    assert "--base-url" in readme_txt
    assert "--api-key-env" in readme_txt

    secret_val = "custom-provider-secret-98765"
    monkeypatch.setenv("MY_CUSTOM_LLM_KEY", secret_val)

    svc, desc = resolve_eval_llm_config(
        base_url="https://custom.provider.example/v1",
        model="custom/free-model-1",
        api_key_env="MY_CUSTOM_LLM_KEY",
    )
    provider, model = svc.resolve_provider_and_model()
    assert model == "custom/free-model-1"
    assert "custom.provider.example" in svc.resolved_provider_host()
    assert secret_val not in desc

    # Fake client returning clean verdict; test cache key includes provider_host + model
    snaps, lbl_file = _write_snap_and_labels(tmp_path, [_creator_dict("c1")], [("c1", "PASS")])
    cache_file = tmp_path / "cache.jsonl"

    class OkClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    return schema(relevance_score=9.0, reasoning="ok", channel_type="individual_creator")

            return _R()

    svc._client = OkClient()
    res1 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            preflight=False,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e1.db",
        )
    )
    assert res1["cache_hits"] == 0
    assert res1["status"] == "COMPLETE"
    assert secret_val not in format_eval_report(res1)

    # Same model on a DIFFERENT base_url host -> cache MISS!
    svc2, _ = resolve_eval_llm_config(
        base_url="https://other.provider.example/v1",
        model="custom/free-model-1",
        api_key_env="MY_CUSTOM_LLM_KEY",
    )
    svc2._client = OkClient()
    res2 = asyncio.run(
        run_evaluation_harness(
            labels_path=lbl_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc2,
            preflight=False,
            cache_path=cache_file,
            min_interval=0.0,
            db_path=tmp_path / "e2.db",
        )
    )
    assert res2["cache_hits"] == 0  # host changed -> re-evaluated!


# ---------------------------------------------------------------------------
# Item 10: Gateway prompt invariance & identical evaluation results
# ---------------------------------------------------------------------------
def test_gateway_prompt_invariance_and_clean_json_evaluation_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAVITY_LLM_URL", "https://llm.nonprod.gravity.fast/v1")
    monkeypatch.setenv("GRAVITY_RUN_TOKEN", "grv_tok")
    monkeypatch.delenv("LLM_FORMAT_EXAMPLE", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    seen_messages: list[tuple[str, str]] = []

    class GatewayFakeClient:
        def with_structured_output(self, schema):
            class _R:
                async def ainvoke(self, messages):
                    seen_messages.append((str(messages[0].content), str(messages[1].content)))
                    return schema(
                        relevance_score=8.7,
                        reasoning="Matches Indian skincare routine niche.",
                        is_safe_for_brand=True,
                        channel_type="individual_creator",
                    )

            return _R()

    svc = LLMService()
    svc._client = GatewayFakeClient()

    db = DatabaseConnection(str(tmp_path / "inv.db"))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    agent = EvaluationAgent(llm_service=svc, repository=repo)

    out = asyncio.run(agent.run(EvaluationInput(brand_brief=_brief(), candidates=[_cand("c_gw")], campaign_id="gw_1")))
    assert len(out.passed) == 1
    ev = out.passed[0].evaluation
    assert ev.classification == QualificationCategory.PASS
    assert ev.niche_relevance_score == 8.7
    assert ev.reasoning_source == "LLM"
    assert ev.parse_mode == "strict"

    sys_txt, user_txt = seen_messages[0]
    assert "never invent facts" in sys_txt.lower()
    assert "Example valid JSON" not in user_txt
    assert "relevance_score: Float between 0.0 and 10.0" in user_txt
