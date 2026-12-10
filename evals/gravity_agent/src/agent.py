"""Local-only Gravity entrypoint wrapping scripts/eval_run.py for offline snapshot evaluation."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph

AGENT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = AGENT_DIR.parent.parent


class EvalAgentState(TypedDict, total=False):
    inputs: dict[str, Any]
    result: dict[str, Any]


def _resolve_local_path(raw_path: str, default_rel: str) -> Path:
    p = Path((raw_path or default_rel).strip())
    return p if p.is_absolute() else (AGENT_DIR / p).resolve()


async def graph(
    *,
    results_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
    client_factory: Optional[Callable[[Any], None]] = None,
):
    """Async graph factory reading GRAVITY_* env inside the function, never at import time."""
    for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from eval_run import format_eval_report, run_evaluation_harness
    from services.llm_service import LLMService, mask_sensitive_error_text
    from utils.config import SystemConfig, reload_config
    from utils.logging import logger

    token = (os.getenv("GRAVITY_RUN_TOKEN") or "").strip()
    llm_url = (os.getenv("GRAVITY_LLM_URL") or "").strip()
    gateway_url = (os.getenv("GRAVITY_GATEWAY_URL") or "").strip()

    logger.info(
        f"[creator-eval] Initializing graph (token={'set' if token else 'unset'}, "
        f"llm_url={llm_url or 'default'}, gateway_url={gateway_url or 'default'})"
    )

    cfg = reload_config()
    if token and llm_url:
        env_model = (os.getenv("LLM_MODEL") or cfg.llm_model or "").strip()
        gw_model = env_model if (env_model and ":free" not in env_model and env_model != "meta-llama/llama-3.3-70b-instruct") else "openai/gpt-6-luna"
        eval_cfg = SystemConfig(
            llm_provider="gravity",
            llm_model=gw_model,
            gravity_llm_url=llm_url,
            gravity_run_token=token,
            llm_format_example=True,
        )
        llm_service = LLMService(config=eval_cfg, include_format_example=True)
    else:
        llm_service = LLMService(include_format_example=True)

    if client_factory is not None:
        client_factory(llm_service)

    effective_results_dir = Path(results_dir) if results_dir is not None else (REPO_ROOT / "evals" / "results")
    effective_cache = Path(cache_path) if cache_path is not None else (effective_results_dir / "cache.jsonl")

    async def evaluate_node(state: EvalAgentState) -> dict[str, Any]:
        inp = state.get("inputs") or {}
        repeats = max(1, int(inp.get("repeats", 1) if inp.get("repeats") is not None else 1))
        min_interval = float(inp.get("min_interval_seconds", 2) if inp.get("min_interval_seconds") is not None else 2)
        max_calls = int(inp.get("max_calls", 60) if inp.get("max_calls") is not None else 60)
        labels_path = _resolve_local_path(str(inp.get("labels_file") or ""), "../labels.csv")
        snapshots_dir = _resolve_local_path(str(inp.get("snapshots_dir") or ""), "../snapshots")
        raw_temp = inp.get("temperature")
        temp_override = float(raw_temp) if raw_temp not in (None, "") else None
        if temp_override != getattr(llm_service, "_temperature_override", None):
            llm_service._temperature_override = temp_override
            if client_factory is None:
                llm_service._client = None

        raw = await run_evaluation_harness(
            labels_path=labels_path,
            snapshots_dir=snapshots_dir,
            repeats=repeats,
            llm_service=llm_service,
            cache_path=effective_cache,
            min_interval=min_interval,
            max_calls=max_calls,
            preflight=True,
            db_path=db_path,
        )

        # Sanitized output contract: never include channel descriptions or emails
        disagreements = [
            {
                "handle": str(d.get("handle", "")),
                "human_label": str(d.get("human_label", "")),
                "model_decision": str(d.get("predicted", "")),
                "reason": mask_sensitive_error_text(str(d.get("reason", "")), max_len=300),
            }
            for d in (raw.get("disagreements") or [])
        ]
        rule_decided = [
            {
                "handle": str(r.get("handle", "")),
                "human_label": str(r.get("human_label", "")),
                "rule_decision": str(r.get("predicted", "")),
                "reason": mask_sensitive_error_text(str(r.get("reason", "")), max_len=300),
            }
            for r in (raw.get("rule_decided_items") or [])
        ]

        result_payload: dict[str, Any] = {
            "status": raw.get("status", "INVALID"),
            "model": raw.get("model", "unknown"),
            "provider_host": raw.get("provider_host", "unknown"),
            "temperature_used": raw.get("temperature_used", "default (0.3)"),
            "prompt_hash": raw.get("prompt_hash", "unknown"),
            "repeats": raw.get("repeats", repeats),
            "evaluated_of_total": f"{raw.get('evaluated_labelled', 0)} of {raw.get('model_judged_count', 0)}",
            "agreement_pct": raw.get("agreement_pct", 0.0),
            "agreement_by_repeat": raw.get("agreement_by_repeat", []),
            "unclear_majority_count": raw.get("unclear_majority_count", 0),
            "repeat_cache_summary": raw.get("repeat_cache_summary", ""),
            "stability_pct": raw.get("stability_pct", 0.0),
            "largest_score_spread": raw.get("largest_score_spread", 0.0),
            "mean_abs_score_diff": raw.get("mean_abs_score_diff", 0.0),
            "flip_class_counts": raw.get("flip_class_counts", {}),
            "pass_fail_flips": raw.get("pass_fail_flips", []),
            "confusion_matrix": raw.get("confusion_matrix", {}),
            "parse_mode_counts": raw.get("parse_mode_counts", {}),
            "error_class_counts": raw.get("error_class_counts", {}),
            "model_calls_made": raw.get("model_calls_made", 0),
            "cache_hits": raw.get("cache_hits", 0),
            "rule_decided": rule_decided,
            "disagreements": disagreements,
            "per_creator_stability": raw.get("per_creator_stability", []),
            "per_creator_details": raw.get("per_creator_details", []),
            "not_attempted": raw.get("not_attempted_items", []),
            "preflight_ok": raw.get("preflight_ok", False),
            "stop_reason": raw.get("stop_reason"),
        }

        report_md = format_eval_report(raw)
        try:
            effective_results_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            (effective_results_dir / f"eval_{ts}.md").write_text(report_md + "\n", encoding="utf-8")
            (effective_results_dir / f"eval_{ts}.json").write_text(
                json.dumps(result_payload, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning(f"[creator-eval] Failed to write eval artifacts: {mask_sensitive_error_text(str(exc))}")

        return {"result": result_payload}

    wf = StateGraph(EvalAgentState)
    wf.add_node("evaluate", evaluate_node)
    wf.set_entry_point("evaluate")
    wf.add_edge("evaluate", END)
    return wf.compile()
