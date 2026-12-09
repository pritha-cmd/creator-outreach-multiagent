"""Phase 6.3 TDD suite: evaluation harness honesty, 429 rate-limit backoff, resume cache, rule separation, header & order."""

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

from conftest import fake_secret
from models.schemas import BrandBrief
from services.llm_service import LLMService
from utils.config import SystemConfig


def _brief_dict() -> dict:
    return BrandBrief(
        brand_name="DermaGlow Botanics",
        brand_description="Clean ayurvedic skincare formulating bakuchiol and ceramides",
        product_category="Skincare",
        target_niche="Indian skincare",
        target_country="India",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
    ).model_dump(mode="json")


def _write_snapshot_and_labels(tmp_path: Path, creators: list[dict], labels: list[tuple[str, str, str]]) -> tuple[Path, Path]:
    snaps = tmp_path / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    snap_file = snaps / "dermaglow_botanics_2026-12-06_test.json"
    snap_file.write_text(
        json.dumps(
            {
                "snapshot_version": 1,
                "data_source": "LIVE_API",
                "brief": _brief_dict(),
                "creators": creators,
            }
        ),
        encoding="utf-8",
    )
    lines = ["snapshot,handle,human_label,note"]
    for h, lbl, note in labels:
        lines.append(f"dermaglow_botanics.json,{h},{lbl},{note}")
    labels_file = tmp_path / "labels.csv"
    labels_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return snaps, labels_file


def _good_creator(handle: str, er_high: bool = True) -> dict:
    likes = 1200 if er_high else 50  # 20000 views -> 6.4% if high, 0.35% if low (< 2.0%)
    comments = 80 if er_high else 20
    return {
        "platform": "youtube",
        "platform_id": f"UC_{handle}",
        "handle": handle,
        "title": f"Creator {handle}",
        "url": f"https://youtube.com/@{handle}",
        "follower_count": 35000,
        "description": "Indian skincare reviews and barrier repair tutorials.",
        "recent_content_samples": [
            {
                "id": f"v_{handle}",
                "title": "Ceramide Moisturizer Honest Review",
                "url": f"https://www.youtube.com/watch?v=v_{handle}",
                "description": "Testing gentle skincare routine.",
                "views": 20000,
                "likes": likes,
                "comments": comments,
            }
        ],
    }


class _RateLimitHTTP429(Exception):
    def __init__(self, msg: str = "Error code: 429 - free-models-per-min", retry_after: str | None = None):
        super().__init__(msg)
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.status_code = 429
        self.response = httpx.Response(429, headers=headers)


# ---------------------------------------------------------------------------
# Item 1: Fallback results never count; RESULT INVALID exits non-zero; --allow-heuristic banner
# ---------------------------------------------------------------------------
def test_fallback_excluded_from_agreement_and_marks_result_invalid(tmp_path, capsys):
    from scripts.eval_run import format_eval_report, run_evaluation_harness

    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c_llm"), _good_creator("c_fb")],
        [("c_llm", "PASS", "fit"), ("c_fb", "PASS", "fit")],
    )

    fake_err_secret = fake_secret("sk" + "-", "FAKEFAKEFAKEFAKEFAKE")

    class FakeClient:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _Runner:
                async def ainvoke(self, messages):
                    parent.calls += 1
                    prompt_txt = str(messages[-1].content)
                    if "c_fb" in prompt_txt:
                        raise RuntimeError(f"API failure with secret {fake_err_secret} and https://openrouter.ai/api/v1")
                    return schema(relevance_score=9.0, reasoning="Strong skincare fit", channel_type="individual_creator")

            return _Runner()

        async def ainvoke(self, messages, **kwargs):
            raise RuntimeError(f"Should fail JSON fallback too {fake_err_secret}")

    cfg = SystemConfig(
        llm_provider="openrouter",
        llm_model="meta-llama/llama-3.3-70b-instruct",
        openrouter_api_key=fake_secret("sk-" + "or-", "FAKEFAKE12"),
    )
    svc = LLMService(config=cfg)
    svc._client = FakeClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            db_path=tmp_path / "eval.db",
        )
    )
    assert res["evaluated_labelled"] == 1
    assert res["agreement_pct"] == 100.0
    assert sum(sum(r.values()) for r in res["confusion_matrix"].values()) == 1
    assert res["result_invalid"] is True
    assert len(res["fallback_items"]) == 1
    assert "c_fb" in res["fallback_items"][0]["handle"]
    assert fake_err_secret not in res["fallback_items"][0]["reason"]
    assert "openrouter.ai" not in res["fallback_items"][0]["reason"]

    report_txt = format_eval_report(res)
    assert "fell back (not evaluated)" in report_txt.lower()
    assert "RESULT INVALID: 1 of 2 model-judged creators fell back" in report_txt


def test_allow_heuristic_labels_header_and_every_line(tmp_path, monkeypatch):
    from scripts.eval_run import async_main

    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c_heur")],
        [("c_heur", "PASS", "fit")],
    )
    for k in ("GRAVITY_DEV_TOKEN", "GRAVITY_RUN_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_run.py",
            "--labels",
            str(labels_file),
            "--snapshots-dir",
            str(snaps),
            "--repeats",
            "1",
            "--allow-heuristic",
            "--min-interval",
            "0",
            "--cache-file",
            str(tmp_path / "cache.jsonl"),
        ],
    )

    from io import StringIO
    buf = StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    rc = asyncio.run(async_main())
    out = buf.getvalue()
    assert rc == 0
    assert "HEURISTIC ONLY - NOT A MODEL EVALUATION" in out
    assert "RESULT INVALID" not in out
    non_empty = [ln for ln in out.splitlines() if ln.strip()]
    assert all("HEURISTIC ONLY - NOT A MODEL EVALUATION" in ln for ln in non_empty)


# ---------------------------------------------------------------------------
# Item 2: Rate-limit backoff (429 -> no JSON retry, Retry-After, max 5 attempts, min-interval, request_count)
# ---------------------------------------------------------------------------
def test_rate_limit_retries_exponential_and_no_json_parse_retry():
    from agents.evaluation_agent import NicheRelevanceAssessment

    sleeps: list[float] = []

    async def fake_sleep(sec: float):
        sleeps.append(sec)

    class Fake429Client:
        def __init__(self):
            self.structured_calls = 0
            self.text_calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _Runner:
                async def ainvoke(self, messages):
                    parent.structured_calls += 1
                    if parent.structured_calls <= 2:
                        raise _RateLimitHTTP429()
                    return schema(relevance_score=8.5, reasoning="ok", channel_type="individual_creator")

            return _Runner()

        async def ainvoke(self, messages, **kwargs):
            self.text_calls += 1
            return SimpleNamespace(content="{}")

    cfg = SystemConfig(llm_provider="openrouter", llm_model="free/model", openrouter_api_key="or-fake")
    svc = LLMService(config=cfg, sleep_fn=fake_sleep)
    fake_client = Fake429Client()
    svc._client = fake_client

    out = asyncio.run(svc.generate_structured("prompt", NicheRelevanceAssessment))
    assert out.relevance_score == 8.5
    assert fake_client.text_calls == 0  # MUST NOT invoke JSON-parse retry on 429
    assert fake_client.structured_calls == 3
    assert svc.request_count == 3
    assert sleeps == [30.0, 30.0]


def test_rate_limit_honours_retry_after_header():
    from agents.evaluation_agent import NicheRelevanceAssessment

    sleeps: list[float] = []

    async def fake_sleep(sec: float):
        sleeps.append(sec)

    class FakeRetryAfterClient:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _Runner:
                async def ainvoke(self, messages):
                    parent.calls += 1
                    if parent.calls == 1:
                        raise _RateLimitHTTP429(retry_after="4.5")
                    return schema(relevance_score=7.5, reasoning="ok", channel_type="individual_creator")

            return _Runner()

        async def ainvoke(self, messages, **kwargs):
            raise AssertionError("No JSON-parse retry on 429")

    svc = LLMService(config=SystemConfig(llm_provider="openrouter", openrouter_api_key="or-fake"), sleep_fn=fake_sleep)
    svc._client = FakeRetryAfterClient()

    out = asyncio.run(svc.generate_structured("prompt", NicheRelevanceAssessment))
    assert out.relevance_score == 7.5
    assert sleeps == [4.5]


def test_always_429_hits_max_5_attempts_and_ends_invalid(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    sleeps: list[float] = []

    async def fake_sleep(sec: float):
        sleeps.append(sec)

    class Always429Client:
        def __init__(self):
            self.structured_calls = 0
            self.text_calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _Runner:
                async def ainvoke(self, messages):
                    parent.structured_calls += 1
                    raise _RateLimitHTTP429()

            return _Runner()

        async def ainvoke(self, messages, **kwargs):
            self.text_calls += 1
            raise AssertionError("No JSON fallback retry allowed on 429")

    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c_429")],
        [("c_429", "PASS", "fit")],
    )
    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="free/model", openrouter_api_key="or-fake"), sleep_fn=fake_sleep)
    fake_client = Always429Client()
    svc._client = fake_client

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            sleep_fn=fake_sleep,
            db_path=tmp_path / "eval.db",
        )
    )
    assert fake_client.text_calls == 0
    assert fake_client.structured_calls == 3
    assert svc.request_count == 3
    assert sleeps == [30.0, 30.0]
    assert res["result_invalid"] is True
    assert res["model_calls_made"] == 3
    assert len(res["fallback_items"]) == 1


def test_min_interval_enforced_between_model_calls(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    clock = {"now": 100.0}
    harness_sleeps: list[float] = []

    def fake_time() -> float:
        return clock["now"]

    async def fake_sleep(sec: float):
        harness_sleeps.append(sec)
        clock["now"] += sec

    class FastClient:
        def with_structured_output(self, schema):
            class _Runner:
                async def ainvoke(self, messages):
                    clock["now"] += 1.0  # simulate 1s API latency
                    return schema(relevance_score=8.5, reasoning="ok", channel_type="individual_creator")

            return _Runner()

    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c1"), _good_creator("c2")],
        [("c1", "PASS", "fit"), ("c2", "PASS", "fit")],
    )
    svc = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="m1", openrouter_api_key="or-fake"))
    svc._client = FastClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=8.0,
            sleep_fn=fake_sleep,
            time_fn=fake_time,
            db_path=tmp_path / "eval.db",
        )
    )
    assert res["model_calls_made"] == 2
    assert harness_sleeps == [8.0]  # full 8.0s cooldown enforced after first call completes


# ---------------------------------------------------------------------------
# Item 3: Resume cache (model-scoped key, --fresh, .gitignore)
# ---------------------------------------------------------------------------
def test_resume_cache_skips_completed_model_changes_fresh_and_gitignore(tmp_path):
    from scripts.eval_run import run_evaluation_harness

    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "evals/results/" in gitignore

    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c1"), _good_creator("c2")],
        [("c1", "PASS", "fit"), ("c2", "PASS", "fit")],
    )
    cache_file = tmp_path / "results" / "cache.jsonl"

    class CountingClient:
        def __init__(self, fail_c2: bool):
            self.fail_c2 = fail_c2
            self.calls = 0

        def with_structured_output(self, schema):
            parent = self

            class _Runner:
                async def ainvoke(self, messages):
                    parent.calls += 1
                    if parent.fail_c2 and "c2" in str(messages[-1].content):
                        raise _RateLimitHTTP429()
                    return schema(relevance_score=8.8, reasoning="Fit", channel_type="individual_creator")

            return _Runner()

    async def no_sleep(_s: float):
        pass

    # Run 1: c1 succeeds (cached), c2 always 429 -> fallback (NOT cached)
    c1_cfg = SystemConfig(llm_provider="openrouter", llm_model="model-A", openrouter_api_key="or-secret")
    svc1 = LLMService(config=c1_cfg, sleep_fn=no_sleep)
    svc1._client = CountingClient(fail_c2=True)
    res1 = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc1,
            cache_path=cache_file,
            min_interval=0.0,
            sleep_fn=no_sleep,
            db_path=tmp_path / "eval1.db",
        )
    )
    assert res1["result_invalid"] is True
    assert cache_file.exists()
    cached_lines = [json.loads(ln) for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cached_lines) == 1
    assert cached_lines[0]["handle"] == "c1"
    assert cached_lines[0]["model"] == "model-A"

    # Run 2 (resume same model): c1 hit from cache, ONLY c2 hits API
    svc2 = LLMService(config=c1_cfg, sleep_fn=no_sleep)
    client2 = CountingClient(fail_c2=False)
    svc2._client = client2
    res2 = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc2,
            cache_path=cache_file,
            min_interval=0.0,
            sleep_fn=no_sleep,
            db_path=tmp_path / "eval2.db",
        )
    )
    assert res2["cache_hits"] == 1
    assert res2["model_calls_made"] == 1
    assert client2.calls == 1
    assert res2["result_invalid"] is False

    # Run 3 (different LLM_MODEL): cache key misses, evaluates BOTH creators
    svc3 = LLMService(config=SystemConfig(llm_provider="openrouter", llm_model="model-B", openrouter_api_key="or-secret"), sleep_fn=no_sleep)
    client3 = CountingClient(fail_c2=False)
    svc3._client = client3
    res3 = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc3,
            cache_path=cache_file,
            min_interval=0.0,
            sleep_fn=no_sleep,
            db_path=tmp_path / "eval3.db",
        )
    )
    assert res3["cache_hits"] == 0
    assert res3["model_calls_made"] == 2
    assert client3.calls == 2

    # Run 4 (--fresh on model-A): ignores cache and evaluates BOTH
    svc4 = LLMService(config=c1_cfg, sleep_fn=no_sleep)
    client4 = CountingClient(fail_c2=False)
    svc4._client = client4
    res4 = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=1,
            llm_service=svc4,
            cache_path=cache_file,
            fresh=True,
            min_interval=0.0,
            sleep_fn=no_sleep,
            db_path=tmp_path / "eval4.db",
        )
    )
    assert res4["cache_hits"] == 0
    assert res4["model_calls_made"] == 2


# ---------------------------------------------------------------------------
# Items 4, 5 & 6: Separate rule-decided table, order (rules first -> 0 LLM calls), header w/o keys
# ---------------------------------------------------------------------------
def test_rule_decided_separated_evaluated_first_and_header_no_keys(tmp_path):
    from scripts.eval_run import format_eval_report, run_evaluation_harness

    # c_low_er has human_label=PASS, ER=0.35% < 2.0% -> DETERMINISTIC_RULE FAIL
    # c_model has human_label=PASS, ER=6.4% -> LLM PASS
    snaps, labels_file = _write_snapshot_and_labels(
        tmp_path,
        [_good_creator("c_low_er", er_high=False), _good_creator("c_model", er_high=True)],
        [("c_low_er", "PASS", "good bio despite low ER"), ("c_model", "PASS", "fit")],
    )

    call_handles: list[str] = []

    class TrackingClient:
        def with_structured_output(self, schema):
            class _Runner:
                async def ainvoke(self, messages):
                    call_handles.append(str(messages[-1].content))
                    return schema(relevance_score=9.0, reasoning="Skincare creator", channel_type="individual_creator")

            return _Runner()

    secret_key = fake_secret("sk-" + "or-v1-", "FAKEFAKEFAKEFAKE1")
    cfg = SystemConfig(llm_provider="openrouter", llm_model="meta-llama/llama-3.3-70b-instruct", openrouter_api_key=secret_key)
    svc = LLMService(config=cfg)
    svc._client = TrackingClient()

    res = asyncio.run(
        run_evaluation_harness(
            labels_path=labels_file,
            snapshots_dir=snaps,
            repeats=2,
            llm_service=svc,
            cache_path=tmp_path / "cache.jsonl",
            min_interval=0.0,
            db_path=tmp_path / "eval.db",
        )
    )
    # Rule-decided creator made 0 LLM calls; model-judged ran twice (repeats=2)
    assert len(call_handles) == 2
    assert all("c_low_er" not in p for p in call_handles)
    assert res["evaluated_labelled"] == 1  # model-evaluated count
    assert res["agreement_pct"] == 100.0  # NOT lowered by c_low_er rule disagreement!
    assert len(res["rule_decided_items"]) == 1
    assert res["rule_decided_items"][0]["handle"] == "@c_low_er"
    assert res["rule_decided_items"][0]["human_label"] == "PASS"
    assert res["rule_decided_items"][0]["predicted"] == "FAIL"
    assert "engagement" in res["rule_decided_items"][0]["reason"].lower()

    report_txt = format_eval_report(res)
    assert "decided by deterministic rule" in report_txt.lower()
    assert "policy question" in report_txt.lower()
    assert "not a model error" in report_txt.lower()
    assert "meta-llama/llama-3.3-70b-instruct" in report_txt
    assert "openrouter" in report_txt.lower()
    assert "repeats" in report_txt.lower()
    assert "model calls" in report_txt.lower()
    assert "cache hits" in report_txt.lower()
    assert secret_key not in report_txt
