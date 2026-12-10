"""Evaluation harness CLI: scores EvaluationAgent against human-labelled snapshots."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from agents.evaluation_agent import (
    LLM_PASS_MIN_SCORE,
    LLM_REVIEW_MIN_SCORE,
    EvaluationAgent,
    EvaluationInput,
    NicheRelevanceAssessment,
    get_evaluation_prompt_hash,
)
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.creator import DiscoveredCreator
from models.schemas import BrandBrief, Platform
from services.llm_service import LLMService, classify_llm_failure, mask_sensitive_error_text
from utils.config import SystemConfig, _ensure_dotenv_loaded
from utils.security import mask_secrets

DEFAULT_GRAVITY_DEV_LLM_URL = "https://gateway.nonprod.gravity.fast/v1"
DEFAULT_MIN_INTERVAL_SECONDS = 8.0
DEFAULT_MAX_CALLS = 40
DEFAULT_CACHE_PATH = ROOT_DIR / "evals" / "results" / "cache.jsonl"
LABELS = ("PASS", "REVIEW", "FAIL")
ERROR_CLASSES = (
    "DAILY_LIMIT",
    "MINUTE_LIMIT",
    "PROVIDER_ERROR",
    "AUTH_ERROR",
    "UNSUPPORTED_PARAMETER",
    "PARSE_ERROR",
    "OTHER",
)
PARSE_MODES = ("strict", "json_extract", "lines")
HEURISTIC_BANNER = "HEURISTIC ONLY - NOT A MODEL EVALUATION"


def resolve_eval_llm_config(
    allow_heuristic: bool = False,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
    include_format_example: bool = True,
    temperature: Optional[float] = None,
) -> tuple[Optional[LLMService], str]:
    """Select configured eval LLM (custom OpenAI-compatible, Gravity gateway, OpenRouter, or OpenAI)."""
    if allow_heuristic:
        cfg = SystemConfig(llm_provider="openrouter", openrouter_api_key="", llm_model="HEURISTIC_ONLY")
        return LLMService(config=cfg), "HEURISTIC_ONLY (--allow-heuristic)"

    _ensure_dotenv_loaded(override=False)

    if base_url or api_key_env:
        key_var = (api_key_env or "OPENAI_API_KEY").strip()
        resolved_key = (os.getenv(key_var) or "").strip()
        if api_key_env and not resolved_key:
            raise RuntimeError(f"Environment variable '{api_key_env}' specified via --api-key-env is unset or empty.")
        if not resolved_key:
            resolved_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
        if not resolved_key:
            raise RuntimeError(f"No API key found in '{key_var}' (or OPENROUTER_API_KEY).")
        resolved_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1").strip()
        resolved_model = (model or os.getenv("LLM_MODEL") or "gpt-4o-mini").strip()
        cfg = SystemConfig(
            llm_provider="openai",
            llm_model=resolved_model,
            openai_base_url=resolved_url,
            openai_api_key=resolved_key,
            llm_format_example=include_format_example,
        )
        host = urlparse(resolved_url).netloc or "custom"
        return (
            LLMService(config=cfg, include_format_example=include_format_example, temperature=temperature),
            f"custom ({host}, env={key_var})",
        )

    run_tok = (os.getenv("GRAVITY_RUN_TOKEN") or "").strip()
    dev_tok = (os.getenv("GRAVITY_DEV_TOKEN") or "").strip()
    gravity_tok = run_tok or dev_tok
    if gravity_tok:
        tok_src = "GRAVITY_RUN_TOKEN" if run_tok else "GRAVITY_DEV_TOKEN"
        resolved_url = (os.getenv("GRAVITY_LLM_URL") or DEFAULT_GRAVITY_DEV_LLM_URL).strip()
        cfg = SystemConfig(
            llm_provider="gravity",
            llm_model=model or os.getenv("LLM_MODEL") or "openai/gpt-6-luna",
            gravity_llm_url=resolved_url,
            gravity_run_token=gravity_tok,
            llm_format_example=include_format_example,
        )
        return (
            LLMService(config=cfg, include_format_example=include_format_example, temperature=temperature),
            f"gravity ({tok_src})",
        )

    or_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if or_key:
        cfg = SystemConfig(
            llm_provider="openrouter",
            llm_model=model or os.getenv("LLM_MODEL") or "meta-llama/llama-3.3-70b-instruct",
            openrouter_api_key=or_key,
            llm_format_example=include_format_example,
        )
        return (
            LLMService(config=cfg, include_format_example=include_format_example, temperature=temperature),
            "openrouter (OPENROUTER_API_KEY)",
        )

    oa_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if oa_key:
        cfg = SystemConfig(
            llm_provider="openai",
            llm_model=model or os.getenv("LLM_MODEL") or "gpt-4o-mini",
            openai_api_key=oa_key,
            llm_format_example=include_format_example,
        )
        return (
            LLMService(config=cfg, include_format_example=include_format_example, temperature=temperature),
            "openai (OPENAI_API_KEY)",
        )

    raise RuntimeError(
        "No LLM credentials available (GRAVITY_DEV_TOKEN, GRAVITY_RUN_TOKEN, OPENROUTER_API_KEY, OPENAI_API_KEY, or --api-key-env). "
        "Set credentials or pass --allow-heuristic."
    )


def _find_snapshot_file(snapshots_dir: Path, snapshot_name: str) -> Optional[Path]:
    direct = snapshots_dir / snapshot_name
    if direct.exists():
        return direct
    stem = Path(snapshot_name).stem.lower()
    matches = [
        p
        for p in sorted(snapshots_dir.glob("*.json"))
        if p.stem.lower() == stem or p.stem.lower().startswith(f"{stem}_")
    ]
    return matches[-1] if matches else None


def _resolve_provider_and_model(
    llm_service: Any,
    source_desc: str,
    allow_heuristic: bool,
) -> tuple[str, str, str]:
    """Return (provider, provider_host, model_name) without leaking credentials."""
    if allow_heuristic and ("HEURISTIC_ONLY" in source_desc):
        return "heuristic", "heuristic", "HEURISTIC_ONLY"
    provider = "injected_llm"
    model = str(source_desc or "injected_llm")
    resolver = getattr(llm_service, "resolve_provider_and_model", None)
    if callable(resolver):
        try:
            res = resolver()
            if isinstance(res, tuple) and len(res) == 2 and all(isinstance(x, str) for x in res):
                provider, model = res[0], res[1]
        except Exception:
            pass
    else:
        cfg = getattr(llm_service, "config", None)
        if cfg is not None:
            provider = str(getattr(cfg, "llm_provider", "unknown"))
            model = str(getattr(cfg, "llm_model", "unknown"))

    host = provider
    host_fn = getattr(llm_service, "resolved_provider_host", None)
    if callable(host_fn):
        try:
            h_res = host_fn()
            if isinstance(h_res, str) and h_res.strip():
                host = h_res.strip().lower()
        except Exception:
            pass
    return provider, host, model


def _temp_cache_tag_and_display(llm_service: Any) -> tuple[str, str]:
    """Return (cache_key_temperature_tag, human_readable_temperature_used)."""
    fn = getattr(llm_service, "resolved_temperature", None)
    temp_val = fn() if callable(fn) else None
    if not isinstance(temp_val, (int, float)):
        eff_fn = getattr(llm_service, "effective_temperature", None)
        eff = eff_fn() if callable(eff_fn) else 0.3
        eff_str = f"{float(eff)}" if isinstance(eff, (int, float)) else "0.3"
        return "default", f"default ({eff_str})"
    tag = str(float(temp_val))
    return tag, tag


def _normalize_cached_temp(raw_temp: Any) -> str:
    if raw_temp in (None, "", "default"):
        return "default"
    try:
        return str(float(raw_temp))
    except (TypeError, ValueError):
        return str(raw_temp)


def _cache_key(
    snapshot: str,
    handle: str,
    repeat: int,
    model: str,
    provider_host: str = "",
    temperature_tag: str = "default",
    prompt_hash: str = "legacy-prompt",
) -> tuple[str, str, int, str, str, str, str]:
    normalized_prompt_hash = str(prompt_hash or "").strip() or "legacy-prompt"
    return (
        snapshot,
        handle.strip().lstrip("@").lower(),
        int(repeat),
        provider_host.strip().lower(),
        model,
        temperature_tag,
        normalized_prompt_hash,
    )


def _load_cache(
    cache_path: Optional[Path], default_host: str = ""
) -> dict[tuple[str, str, int, str, str, str, str], dict[str, Any]]:
    entries: dict[tuple[str, str, int, str, str, str, str], dict[str, Any]] = {}
    if cache_path is None or not Path(cache_path).exists():
        return entries
    for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if rec.get("reasoning_source") != "LLM":
            continue
        raw_prompt_hash = str(rec.get("prompt_hash") or "").strip()
        key = _cache_key(
            str(rec.get("snapshot", "")),
            str(rec.get("handle", "")),
            int(rec.get("repeat", 0)),
            str(rec.get("model", "")),
            str(rec.get("provider_host", default_host)),
            _normalize_cached_temp(rec.get("temperature")),
            raw_prompt_hash or "legacy-prompt",
        )
        entries[key] = rec
    return entries


def _append_cache(cache_path: Optional[Path], record: dict[str, Any]) -> None:
    if cache_path is None:
        return
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _interleave_by_label(
    model_items: list[tuple[str, BrandBrief, DiscoveredCreator, str, str]],
) -> list[tuple[str, BrandBrief, DiscoveredCreator, str, str]]:
    """Order model-judged creators round-robin across PASS, REVIEW, FAIL so partial runs cover all labels."""
    buckets: dict[str, list[tuple[str, BrandBrief, DiscoveredCreator, str, str]]] = {}
    for item in model_items:
        lbl = item[3]
        buckets.setdefault(lbl, []).append(item)
    order_keys = [k for k in LABELS if k in buckets] + sorted(k for k in buckets if k not in LABELS)
    interleaved: list[tuple[str, BrandBrief, DiscoveredCreator, str, str]] = []
    while any(buckets[k] for k in order_keys):
        for k in order_keys:
            if buckets[k]:
                interleaved.append(buckets[k].pop(0))
    return interleaved


def _extract_error_class(reason: str) -> str:
    txt = str(reason or "").strip()
    for ec in ERROR_CLASSES:
        if txt.startswith(ec):
            return ec
    if "DAILY LIMIT REACHED" in txt:
        return "DAILY_LIMIT"
    return "OTHER"


async def run_evaluation_harness(
    *,
    labels_path: Path,
    snapshots_dir: Path,
    repeats: int = 3,
    llm_service: Optional[LLMService] = None,
    allow_heuristic: bool = False,
    db_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    fresh: bool = False,
    min_interval: float = 0.0,
    max_calls: Optional[int] = None,
    preflight: Optional[bool] = None,
    sleep_fn: Optional[Callable[[float], Awaitable[Any]]] = None,
    time_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """Run EvaluationAgent across labelled snapshot creators with error diagnosis, preflight & breaker."""
    source_desc = "injected_llm"
    injected = llm_service is not None
    if llm_service is None:
        llm_service, source_desc = resolve_eval_llm_config(allow_heuristic=allow_heuristic)

    extra_secrets: list[str] = []
    cfg_obj = getattr(llm_service, "config", None)
    if cfg_obj is not None:
        for attr in ("openrouter_api_key", "openai_api_key", "gravity_run_token"):
            v = getattr(cfg_obj, attr, None)
            if isinstance(v, str) and len(v) >= 4:
                extra_secrets.append(v)

    def _scrub(txt: str) -> str:
        return mask_sensitive_error_text(mask_secrets(txt or "", extra_secrets=extra_secrets))

    provider_name, provider_host, model_name = _resolve_provider_and_model(llm_service, source_desc, allow_heuristic)
    temp_cache_tag, temperature_used = _temp_cache_tag_and_display(llm_service)
    prompt_hash = get_evaluation_prompt_hash()
    sleeper = sleep_fn or asyncio.sleep
    clock = time_fn or time.monotonic
    heuristic_only_mode = bool(allow_heuristic and provider_name == "heuristic")
    run_preflight = (not heuristic_only_mode) and (preflight if preflight is not None else (not injected))

    with Path(labels_path).open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    labelled_rows = [r for r in all_rows if (r.get("human_label") or "").strip()]
    skipped_empty = len(all_rows) - len(labelled_rows)

    snap_cache: dict[str, tuple[str, dict[str, Any]]] = {}
    items: list[tuple[str, BrandBrief, DiscoveredCreator, str, str]] = []
    missing_items: list[str] = []
    skipped_insufficient: list[str] = []

    for row in labelled_rows:
        snap_name = (row.get("snapshot") or "").strip()
        handle = (row.get("handle") or "").strip().lstrip("@").lower()
        human_label = (row.get("human_label") or "").strip().upper()
        note = (row.get("note") or "").strip()
        if human_label not in LABELS:
            missing_items.append(f"{snap_name}/@{handle}: invalid human_label '{human_label}'")
            continue

        if snap_name not in snap_cache:
            snap_file = _find_snapshot_file(snapshots_dir, snap_name)
            if snap_file is None:
                snap_cache[snap_name] = ("", {})
            else:
                snap_cache[snap_name] = (snap_file.name, json.loads(snap_file.read_text(encoding="utf-8")))

        resolved_snap_name, snap_data = snap_cache.get(snap_name) or ("", {})
        if not snap_data:
            missing_items.append(f"{snap_name}/@{handle}: snapshot file not found in {snapshots_dir}")
            continue

        brief_d = snap_data.get("brief") or {}
        brief = BrandBrief(
            brand_name=brief_d.get("brand_name", "Eval Brand"),
            brand_description=brief_d.get("brand_description", "Evaluation snapshot brief"),
            product_category=brief_d.get("product_category", "Consumer Goods"),
            target_niche=brief_d.get("target_niche", "Product reviews"),
            target_country=brief_d.get("target_country", "India"),
            min_followers=int(brief_d.get("min_followers", 10000)),
            max_followers=int(brief_d.get("max_followers", 100000)),
            min_engagement_rate=float(brief_d.get("min_engagement_rate", 2.0)),
        )

        match_c = next(
            (
                c
                for c in (snap_data.get("creators") or [])
                if str(c.get("handle", "")).strip().lstrip("@").lower() == handle
            ),
            None,
        )
        if not match_c:
            missing_items.append(f"{snap_name}/@{handle}: creator missing in snapshot")
            continue

        desc_text = (match_c.get("description") or "").strip()
        samples = match_c.get("recent_content_samples") or []
        if not desc_text or not samples:
            reasons = []
            if not desc_text:
                reasons.append("missing channel description")
            if not samples:
                reasons.append("missing recent_content_samples")
            msg = f"{snap_name}/@{handle}: skipped: insufficient data ({', '.join(reasons)})"
            skipped_insufficient.append(msg)
            missing_items.append(msg)
            continue

        cand = DiscoveredCreator(
            platform=Platform(match_c.get("platform", "youtube")),
            platform_id=match_c.get("platform_id") or f"UC_{handle}",
            handle=match_c.get("handle", handle),
            title=match_c.get("title") or handle,
            url=match_c.get("url") or f"https://youtube.com/@{handle}",
            follower_count=match_c.get("follower_count"),
            country=match_c.get("country"),
            language=match_c.get("language"),
            description=match_c.get("description", ""),
            recent_content_samples=match_c.get("recent_content_samples") or [],
            data_source="EVAL_SNAPSHOT",
        )
        items.append((resolved_snap_name, brief, cand, human_label, note))

    db_file = db_path or (ROOT_DIR / "data" / "eval_harness.db")
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db = DatabaseConnection(str(db_file))
    init_database(db)
    repo = CreatorRepository(db_conn=db)
    agent = EvaluationAgent(llm_service=llm_service, repository=repo)

    # Item 6a: Rule-decided creators first (0 LLM calls), model-judged interleaved by label
    rule_items: list[tuple[str, BrandBrief, DiscoveredCreator, str, str]] = []
    model_items: list[tuple[str, BrandBrief, DiscoveredCreator, str, str]] = []
    for item in items:
        _snap, brief, cand, _gold, _note = item
        if agent.check_deterministic_gates(cand, brief)["settled"]:
            rule_items.append(item)
        else:
            model_items.append(item)
    model_items = _interleave_by_label(model_items)

    rule_decided_items: list[dict[str, str]] = []
    for idx, (_snap, brief, cand, gold, note) in enumerate(rule_items):
        out = await agent.run(
            EvaluationInput(candidates=[cand], brand_brief=brief, campaign_id=f"eval_rule_{idx}")
        )
        ev = (out.passed + out.review + out.failed)[0].evaluation
        pred = ev.classification.value if ev else "UNKNOWN"
        reason = (
            "; ".join(ev.rejection_reasons)
            if (ev and ev.rejection_reasons)
            else (ev.evidence_summary if ev else "")
        )
        rule_decided_items.append(
            {
                "handle": f"@{cand.handle}",
                "human_label": gold,
                "predicted": pred,
                "reason": _scrub(reason),
                "note": note,
            }
        )

    cache_entries = {} if (fresh or cache_path is None) else _load_cache(cache_path, default_host=provider_host)
    cache_hits = 0
    raw_req_start = getattr(llm_service, "request_count", None)
    start_req_count = raw_req_start if isinstance(raw_req_start, int) else 0
    agent_dispatches = 0
    preflight_dispatches = 0
    max_calls_per_creator = 0
    last_call_ts: Optional[float] = None
    parse_mode_counts: dict[str, int] = {m: 0 for m in PARSE_MODES}
    error_class_counts: dict[str, int] = {c: 0 for c in ERROR_CLASSES}

    preflight_ok = True
    preflight_error: Optional[str] = None
    stopped_early = False
    stopped_by_auth = False
    stop_reason: Optional[str] = None

    def _current_calls() -> int:
        cur_req = getattr(llm_service, "request_count", None)
        if isinstance(cur_req, int) and cur_req > start_req_count:
            return cur_req - start_req_count
        return preflight_dispatches + agent_dispatches

    # Item 5a: Preflight check
    if run_preflight and model_items:
        if max_calls is not None and max_calls <= 0:
            stopped_early = True
            stop_reason = f"budget reached (--max-calls {max_calls})"
        else:
            preflight_dispatches += 1
            try:
                await llm_service.generate_structured(
                    prompt="Preflight minimal check: evaluate a skincare creator channel and return one valid JSON schema instance.",
                    schema=NicheRelevanceAssessment,
                    system_prompt="Return a valid schema instance.",
                )
                last_call_ts = clock()
            except Exception as exc:
                last_call_ts = clock()
                diag = classify_llm_failure(exc, model=model_name)
                ec = diag["error_class"]
                error_class_counts[ec] = error_class_counts.get(ec, 0) + 1
                preflight_ok = False
                if ec == "UNSUPPORTED_PARAMETER":
                    preflight_error = _scrub(str(exc) if "not supported" in str(exc).lower() else diag["message"])
                    stop_reason = f"preflight failed ({preflight_error})"
                else:
                    preflight_error = _scrub(f"{ec}: {diag['body_excerpt']}")
                    stop_reason = f"preflight failed ({preflight_error})"

    num_repeats = max(1, repeats)
    per_model_verdicts: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(model_items))}
    consecutive_non_parse_failures = 0

    if preflight_ok and not stopped_early:
        for rep_idx in range(num_repeats):
            for idx, (snap_filename, brief, cand, _gold, _note) in enumerate(model_items):
                key = _cache_key(
                    snap_filename,
                    cand.handle,
                    rep_idx,
                    model_name,
                    provider_host=provider_host,
                    temperature_tag=temp_cache_tag,
                    prompt_hash=prompt_hash,
                )
                cached = cache_entries.get(key)
                if cached is not None:
                    cache_hits += 1
                    pmode = cached.get("parse_mode") or "strict"
                    if pmode in parse_mode_counts:
                        parse_mode_counts[pmode] += 1
                    sc_val = float(cached.get("score") if cached.get("score") is not None else 0.0)
                    raw_ct = cached.get("channel_type")
                    ct_display = raw_ct if raw_ct else "n/a (cached before channel_type was stored)"
                    per_model_verdicts[idx].append(
                        {
                            "repeat": rep_idx + 1,
                            "decision": str(cached.get("decision", "UNKNOWN")),
                            "score": sc_val,
                            "channel_type": ct_display,
                            "raw_channel_type": raw_ct,
                            "parse_mode": pmode,
                            "reasoning_source": "LLM",
                            "reason": str(cached.get("reason", "")),
                            "from_cache": True,
                            "distance_to_nearest_threshold": round(
                                min(abs(sc_val - LLM_PASS_MIN_SCORE), abs(sc_val - LLM_REVIEW_MIN_SCORE)), 3
                            ),
                        }
                    )
                    continue

                if max_calls is not None and _current_calls() >= max_calls:
                    stopped_early = True
                    stop_reason = f"budget reached (--max-calls {max_calls})"
                    break

                if min_interval > 0.0 and last_call_ts is not None:
                    elapsed = clock() - last_call_ts
                    if elapsed < min_interval:
                        await sleeper(min_interval - elapsed)

                req_before = getattr(llm_service, "request_count", 0)
                if not isinstance(req_before, int):
                    req_before = 0
                agent_dispatches += 1
                out = await agent.run(
                    EvaluationInput(candidates=[cand], brand_brief=brief, campaign_id=f"eval_r{rep_idx}_{idx}")
                )
                last_call_ts = clock()
                req_after = getattr(llm_service, "request_count", 0)
                if isinstance(req_after, int) and req_after > req_before:
                    creator_calls = req_after - req_before
                else:
                    creator_calls = 1
                max_calls_per_creator = max(max_calls_per_creator, creator_calls)

                ev = (out.passed + out.review + out.failed)[0].evaluation
                pred = ev.classification.value if ev else "UNKNOWN"
                src = ev.reasoning_source if ev else "HEURISTIC_FALLBACK"
                pmode = getattr(ev, "parse_mode", None) if ev else None
                sc_val = float(ev.niche_relevance_score) if ev else 0.0
                ch_type = ev.channel_type if ev else None
                reason = (
                    "; ".join(ev.rejection_reasons)
                    if (ev and ev.rejection_reasons)
                    else (ev.evidence_summary if ev else "")
                )
                if src == "HEURISTIC_FALLBACK":
                    reason = _scrub(ev.fallback_reason if (ev and ev.fallback_reason) else reason)
                per_model_verdicts[idx].append(
                    {
                        "repeat": rep_idx + 1,
                        "decision": pred,
                        "score": sc_val,
                        "channel_type": ch_type,
                        "raw_channel_type": ch_type,
                        "parse_mode": pmode,
                        "reasoning_source": src,
                        "reason": reason,
                        "from_cache": False,
                        "distance_to_nearest_threshold": round(
                            min(abs(sc_val - LLM_PASS_MIN_SCORE), abs(sc_val - LLM_REVIEW_MIN_SCORE)), 3
                        ),
                    }
                )

                if src == "LLM":
                    consecutive_non_parse_failures = 0
                    eff_mode = pmode or "strict"
                    if eff_mode in parse_mode_counts:
                        parse_mode_counts[eff_mode] += 1
                    if cache_path is not None:
                        rec = {
                            "snapshot": snap_filename,
                            "handle": cand.handle.strip().lstrip("@").lower(),
                            "repeat": rep_idx,
                            "provider_host": provider_host,
                            "model": model_name,
                            "temperature": temp_cache_tag,
                            "prompt_hash": prompt_hash,
                            "decision": pred,
                            "score": sc_val,
                            "channel_type": ch_type,
                            "reasoning_source": "LLM",
                            "parse_mode": eff_mode,
                            "reason": reason,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        _append_cache(cache_path, rec)
                        cache_entries[key] = rec
                else:
                    ec = _extract_error_class(reason)
                    error_class_counts[ec] = error_class_counts.get(ec, 0) + 1
                    if ec == "DAILY_LIMIT":
                        stopped_early = True
                        stop_reason = f"DAILY LIMIT REACHED for {model_name}: try again after the reset, or use another provider/model"
                        break
                    if ec in ("AUTH_ERROR", "UNSUPPORTED_PARAMETER"):
                        stopped_by_auth = True
                        stop_reason = reason
                        break
                    if ec != "PARSE_ERROR":
                        consecutive_non_parse_failures += 1
                        if consecutive_non_parse_failures >= 3:
                            stopped_early = True
                            stop_reason = (
                                f"PROVIDER UNAVAILABLE after {_current_calls()} calls ({ec}): "
                                "stopped to preserve quota; resume later with the same command (results so far are cached)"
                            )
                            break
                    else:
                        consecutive_non_parse_failures = 0

            if stopped_early or stopped_by_auth:
                break

    model_calls_made = _current_calls()

    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in LABELS} for g in LABELS}
    disagreements: list[dict[str, str]] = []
    fallback_items: list[dict[str, str]] = []
    not_attempted_items: list[str] = []
    per_creator_stability: list[dict[str, Any]] = []
    per_creator_details: list[dict[str, Any]] = []
    evaluated_runs_with_gold: list[tuple[str, list[dict[str, Any]]]] = []
    flip_class_counts: dict[str, int] = {"REVIEW<->FAIL": 0, "PASS<->REVIEW": 0, "PASS<->FAIL": 0}
    pass_fail_flips: list[str] = []
    agree_count = 0
    stable_count = 0
    unclear_majority_count = 0
    model_evaluated_count = 0

    for idx, (_snap, _brief, cand, gold, note) in enumerate(model_items):
        runs = per_model_verdicts[idx]
        if not runs:
            not_attempted_items.append(f"@{cand.handle}")
            continue

        fb_run = next((r for r in runs if r["reasoning_source"] == "HEURISTIC_FALLBACK"), None)
        if fb_run is not None:
            fallback_items.append(
                {
                    "handle": f"@{cand.handle}",
                    "human_label": gold,
                    "reason": _scrub(fb_run["reason"] or "fallback"),
                }
            )
            continue

        model_evaluated_count += 1
        evaluated_runs_with_gold.append((gold, runs))
        decisions = [r["decision"] for r in runs]
        scores = [float(r["score"]) for r in runs]

        # Majority vote across repeats (ties resolve toward REVIEW and flag unclear majority)
        vote_counts: dict[str, int] = {}
        for dec in decisions:
            vote_counts[dec] = vote_counts.get(dec, 0) + 1
        top_votes = max(vote_counts.values())
        winners = [d for d, cnt in vote_counts.items() if cnt == top_votes]
        is_tie = len(winners) > 1
        majority_decision = "REVIEW" if is_tie else winners[0]
        if is_tie:
            unclear_majority_count += 1

        if majority_decision in confusion[gold]:
            confusion[gold][majority_decision] += 1
        if majority_decision == gold:
            agree_count += 1
        else:
            rep_reason = next((r["reason"] for r in runs if r["decision"] == majority_decision), runs[0]["reason"])
            disagreements.append(
                {
                    "handle": f"@{cand.handle}",
                    "human_label": gold,
                    "predicted": majority_decision,
                    "reasoning_source": runs[0]["reasoning_source"],
                    "reason": _scrub(rep_reason),
                    "note": note,
                }
            )

        changed_count = sum(1 for a, b in zip(decisions, decisions[1:]) if a != b)
        unique_dec = set(decisions)
        is_stable = len(unique_dec) == 1
        if is_stable:
            stable_count += 1

        flip_class: Optional[str] = None
        if not is_stable:
            if "PASS" in unique_dec and "FAIL" in unique_dec:
                flip_class = "PASS<->FAIL"
                pass_fail_flips.append(f"@{cand.handle}")
            elif "PASS" in unique_dec and "REVIEW" in unique_dec:
                flip_class = "PASS<->REVIEW"
            elif "REVIEW" in unique_dec and "FAIL" in unique_dec:
                flip_class = "REVIEW<->FAIL"
            if flip_class:
                flip_class_counts[flip_class] += 1

        min_sc = min(scores)
        max_sc = max(scores)
        score_spread = round(max_sc - min_sc, 3)
        dist_nearest = round(
            min(min(abs(s - LLM_PASS_MIN_SCORE), abs(s - LLM_REVIEW_MIN_SCORE)) for s in scores),
            3,
        )
        spans_threshold = (min_sc < LLM_REVIEW_MIN_SCORE <= max_sc) or (min_sc < LLM_PASS_MIN_SCORE <= max_sc)

        fail_reasons_list: list[str] = []
        for r in runs:
            if r["decision"] == "FAIL":
                r_score = float(r["score"])
                raw_ct = r.get("raw_channel_type")
                if r_score < LLM_REVIEW_MIN_SCORE and raw_ct == "brand_or_business":
                    c_desc = f"score band (<{LLM_REVIEW_MIN_SCORE}) and channel_type=brand_or_business"
                elif raw_ct == "brand_or_business":
                    c_desc = "channel_type=brand_or_business"
                elif r_score < LLM_REVIEW_MIN_SCORE:
                    c_desc = f"score band (<{LLM_REVIEW_MIN_SCORE})"
                else:
                    c_desc = "channel_type=brand_or_business (inferred; cached channel_type missing)"
                if c_desc not in fail_reasons_list:
                    fail_reasons_list.append(c_desc)
        fail_cause = "; ".join(fail_reasons_list) if fail_reasons_list else None

        per_creator_stability.append(
            {
                "handle": f"@{cand.handle}",
                "decisions": decisions,
                "changed_count": changed_count,
                "distinct_decisions": len(unique_dec),
                "stable": is_stable,
                "flip_class": flip_class,
                "majority_decision": majority_decision,
                "is_tie": is_tie,
                "score_spread": score_spread,
                "fail_cause": fail_cause,
            }
        )
        per_creator_details.append(
            {
                "handle": f"@{cand.handle}",
                "human_label": gold,
                "majority_decision": majority_decision,
                "is_tie": is_tie,
                "majority_unclear": is_tie,
                "stable": is_stable,
                "changed_count": changed_count,
                "flip_class": flip_class,
                "score_spread": score_spread,
                "fail_cause": fail_cause,
                "distance_to_nearest_threshold": dist_nearest,
                "spans_threshold": spans_threshold,
                "repeats": [
                    {
                        "repeat": r["repeat"],
                        "decision": r["decision"],
                        "score": r["score"],
                        "channel_type": r["channel_type"],
                        "parse_mode": r["parse_mode"],
                        "from_cache": r["from_cache"],
                        "distance_to_nearest_threshold": r["distance_to_nearest_threshold"],
                    }
                    for r in runs
                ],
            }
        )

    agreement_by_repeat: list[dict[str, Any]] = []
    cache_line_parts: list[str] = []
    for rep_idx in range(num_repeats):
        rep_total = 0
        rep_agree = 0
        rep_cached = 0
        for gold, runs in evaluated_runs_with_gold:
            if rep_idx < len(runs):
                rep_total += 1
                if runs[rep_idx]["decision"] == gold:
                    rep_agree += 1
                if runs[rep_idx]["from_cache"]:
                    rep_cached += 1
        rep_pct = round((rep_agree / rep_total) * 100.0, 1) if rep_total else 0.0
        agreement_by_repeat.append(
            {
                "repeat": rep_idx + 1,
                "agree_count": rep_agree,
                "total": rep_total,
                "agreement_pct": rep_pct,
                "cached_count": rep_cached,
                "fresh_count": rep_total - rep_cached,
            }
        )
        if rep_total == 0:
            src_lbl = "not run"
        elif rep_cached == rep_total:
            src_lbl = f"cached ({rep_cached}/{rep_total})"
        elif rep_cached == 0:
            src_lbl = f"live (0/{rep_total} cached)"
        else:
            src_lbl = f"mixed ({rep_cached}/{rep_total} cached)"
        cache_line_parts.append(f"repeat {rep_idx + 1}={src_lbl}")

    repeat_cache_summary = "Repeats from cache: " + ", ".join(cache_line_parts)
    agreement_pct = round((agree_count / model_evaluated_count) * 100.0, 1) if model_evaluated_count else 0.0
    stability_pct = round((stable_count / model_evaluated_count) * 100.0, 1) if model_evaluated_count else 0.0

    largest_score_spread = round(
        max((float(c["score_spread"]) for c in per_creator_details), default=0.0), 3
    )
    pairwise_diffs: list[float] = []
    for c in per_creator_details:
        c_scores = [float(r["score"]) for r in c["repeats"]]
        for i in range(len(c_scores)):
            for j in range(i + 1, len(c_scores)):
                pairwise_diffs.append(abs(c_scores[j] - c_scores[i]))
    mean_abs_score_diff = round(sum(pairwise_diffs) / len(pairwise_diffs), 3) if pairwise_diffs else 0.0

    # Status & Exit code rules (Item 6b)
    if heuristic_only_mode:
        status = "COMPLETE"
        exit_code = 0
    elif (not preflight_ok) or stopped_by_auth or (len(model_items) > 0 and model_evaluated_count == 0):
        status = "INVALID"
        exit_code = 1
    elif stopped_early:
        status = "PARTIAL"
        exit_code = 2
    elif len(fallback_items) > 0 and not allow_heuristic:
        status = "INVALID"
        exit_code = 1
    else:
        status = "COMPLETE"
        exit_code = 0

    result_invalid = status == "INVALID"

    return {
        "llm_source": _scrub(source_desc),
        "provider": provider_name,
        "provider_host": provider_host,
        "model": model_name,
        "temperature_used": temperature_used,
        "prompt_hash": prompt_hash,
        "largest_score_spread": largest_score_spread,
        "mean_abs_score_diff": mean_abs_score_diff,
        "allow_heuristic": allow_heuristic,
        "heuristic_only_mode": heuristic_only_mode,
        "preflight_ok": preflight_ok,
        "preflight_error": preflight_error,
        "status": status,
        "exit_code": exit_code,
        "stop_reason": _scrub(stop_reason) if stop_reason else None,
        "result_invalid": result_invalid,
        "total_rows": len(all_rows),
        "skipped_empty_labels": skipped_empty,
        "evaluated_labelled": model_evaluated_count,
        "model_judged_count": len(model_items),
        "deterministic_rule_count": len(rule_decided_items),
        "llm_or_heuristic_count": model_evaluated_count,
        "fallback_count": len(fallback_items),
        "not_attempted_count": len(not_attempted_items),
        "model_calls_made": model_calls_made,
        "max_calls_per_creator": max_calls_per_creator,
        "cache_hits": cache_hits,
        "parse_mode_counts": parse_mode_counts,
        "error_class_counts": {k: v for k, v in error_class_counts.items() if v > 0},
        "agreement_pct": agreement_pct,
        "agreement_by_repeat": agreement_by_repeat,
        "unclear_majority_count": unclear_majority_count,
        "repeat_cache_summary": repeat_cache_summary,
        "flip_class_counts": flip_class_counts,
        "pass_fail_flips": pass_fail_flips,
        "stability_pct": stability_pct,
        "repeats": num_repeats,
        "confusion_matrix": confusion,
        "disagreements": disagreements,
        "rule_decided_items": rule_decided_items,
        "fallback_items": fallback_items,
        "not_attempted_items": not_attempted_items,
        "per_creator_stability": per_creator_stability,
        "per_creator_details": per_creator_details,
        "missing_items": missing_items,
        "skipped_insufficient_data": skipped_insufficient,
    }


def format_eval_report(res: dict[str, Any]) -> str:
    """Format the evaluation report with separate rule/fallback tables, parse/error counts, and honesty banner."""
    heuristic_flag = bool(res.get("heuristic_only_mode") or res.get("allow_heuristic"))
    lines: list[str] = []

    if heuristic_flag:
        lines.append(HEURISTIC_BANNER)

    pf_txt = "OK" if res.get("preflight_ok", True) else f"FAILED ({res.get('preflight_error') or 'unknown'})"
    lines.append(
        f"[eval_run] Model: {res.get('model', 'unknown')} | Provider: {res.get('provider', 'unknown')} "
        f"(host={res.get('provider_host', 'unknown')}) | Temperature: {res.get('temperature_used', 'default (0.3)')} | "
        f"Prompt: {res.get('prompt_hash', 'unknown')} | "
        f"Repeats: {res.get('repeats', 1)} | Model calls: {res.get('model_calls_made', 0)} "
        f"(max/creator={res.get('max_calls_per_creator', 0)}) | Cache hits: {res.get('cache_hits', 0)} | "
        f"Preflight: {pf_txt} | Status: {res.get('status', 'COMPLETE')}"
    )
    if res.get("stop_reason"):
        lines.append(f"Stopped early: {res['stop_reason']}")

    pm = res.get("parse_mode_counts") or {}
    lines.append(
        f"Parse modes: strict={pm.get('strict', 0)}, json_extract={pm.get('json_extract', 0)}, lines={pm.get('lines', 0)}"
    )
    if res.get("error_class_counts"):
        err_parts = ", ".join(f"{k}={v}" for k, v in sorted(res["error_class_counts"].items()))
        lines.append(f"Error classes: {err_parts}")

    m_total = res.get("model_judged_count", res["evaluated_labelled"])
    n_eval = res["evaluated_labelled"]
    lines.append(
        f"{n_eval} of {m_total} creators evaluated by a model "
        f"(rule-decided: {res['deterministic_rule_count']}, fell back: {res.get('fallback_count', 0)}, "
        f"not attempted: {res.get('not_attempted_count', 0)}, skipped empty: {res['skipped_empty_labels']})"
    )
    lines.append(
        f"Model Agreement (majority vote, ties -> REVIEW): {res['agreement_pct']}% | "
        f"Unclear majorities (ties): {res.get('unclear_majority_count', 0)} | "
        f"Stability ({res['repeats']}x repeats): {res['stability_pct']}%"
    )
    if res.get("repeats", 1) > 1 or res.get("largest_score_spread", 0.0) > 0:
        lines.append(
            f"Score stability: largest_spread={res.get('largest_score_spread', 0.0)}, "
            f"mean_abs_diff={res.get('mean_abs_score_diff', 0.0)}"
        )
    if res.get("agreement_by_repeat"):
        rep_str = ", ".join(
            f"repeat {r['repeat']}={r['agreement_pct']}% ({r['agree_count']}/{r['total']})"
            for r in res["agreement_by_repeat"]
        )
        lines.append(f"Agreement by repeat: {rep_str}")
    if res.get("repeat_cache_summary"):
        lines.append(str(res["repeat_cache_summary"]))
    flips = res.get("flip_class_counts") or {}
    if any(flips.values()):
        lines.append(
            f"Flips by class: REVIEW<->FAIL={flips.get('REVIEW<->FAIL', 0)}, "
            f"PASS<->REVIEW={flips.get('PASS<->REVIEW', 0)}, PASS<->FAIL={flips.get('PASS<->FAIL', 0)}"
        )
    if res.get("pass_fail_flips"):
        lines.append(f"WARNING: PASS<->FAIL flips detected: {', '.join(res['pass_fail_flips'])}")
    lines.append("Model Confusion Matrix (majority vote; rows=human, cols=predicted):")
    lines.append("         PASS  REVIEW  FAIL")
    for g in LABELS:
        row = res["confusion_matrix"][g]
        lines.append(f"  {g:<6}  {row['PASS']:>4}  {row['REVIEW']:>6}  {row['FAIL']:>4}")

    if res.get("disagreements"):
        lines.append("Model Disagreements (majority vote vs human):")
        for d in res["disagreements"]:
            lines.append(
                f"  - {d['handle']}: human={d['human_label']} predicted={d['predicted']} "
                f"[{d['reasoning_source']}] reason={d['reason']}"
            )

    if res.get("per_creator_details"):
        lines.append("Per-Creator Repeat Details (thresholds: PASS>=7.0, REVIEW>=4.0):")
        for c in res["per_creator_details"]:
            tie_tag = " [TIE->REVIEW]" if c.get("is_tie") else ""
            span_tag = " [SPANS_THRESHOLD]" if c.get("spans_threshold") else ""
            flip_tag = f" [FLIP:{c['flip_class']}]" if c.get("flip_class") else ""
            lines.append(
                f"  - {c['handle']}: human={c['human_label']} majority={c['majority_decision']}{tie_tag} "
                f"spread={c.get('score_spread', 0.0)} dist_threshold={c['distance_to_nearest_threshold']}{span_tag}{flip_tag}"
            )
            if c.get("fail_cause"):
                lines.append(f"      FAIL cause: {c['fail_cause']}")
            for rp in c.get("repeats") or []:
                c_tag = "cached" if rp.get("from_cache") else "live"
                lines.append(
                    f"      repeat {rp['repeat']}: {rp['decision']} score={rp['score']} "
                    f"type={rp.get('channel_type')} parse={rp.get('parse_mode')} "
                    f"dist={rp.get('distance_to_nearest_threshold')} ({c_tag})"
                )

    if res.get("rule_decided_items"):
        lines.append(
            f"Decided by Deterministic Rule ({len(res['rule_decided_items'])} creator(s) - excluded from model agreement):"
        )
        lines.append("  Note: Any disagreement here is a policy question (gates/thresholds), not a model error.")
        for r in res["rule_decided_items"]:
            lines.append(
                f"  - {r['handle']}: your_label={r['human_label']} | rule_decision={r['predicted']} | reason={r['reason']}"
            )

    if res.get("fallback_items"):
        lines.append(f"Fell back (not evaluated) ({len(res['fallback_items'])} creator(s)):")
        for fb in res["fallback_items"]:
            lines.append(f"  - {fb['handle']} (human={fb['human_label']}): {fb['reason']}")

    if res.get("not_attempted_items"):
        lines.append(f"Not attempted ({len(res['not_attempted_items'])} creator(s)): {', '.join(res['not_attempted_items'])}")

    if res.get("missing_items"):
        lines.append("Skipped/Missing:")
        for m in res["missing_items"]:
            lines.append(f"  - {m}")

    if res.get("status") == "PARTIAL":
        lines.append("PARTIAL RESULT: not representative of all labelled creators")

    if res.get("result_invalid"):
        lines.append(
            f"RESULT INVALID: {res['fallback_count']} of {m_total} model-judged creators fell back"
        )

    if heuristic_flag:
        lines = [f"[{HEURISTIC_BANNER}] {ln}" if ln != HEURISTIC_BANNER else ln for ln in lines]

    return "\n".join(lines)


async def async_main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate EvaluationAgent against labelled snapshots.")
    parser.add_argument("--labels", type=Path, default=ROOT_DIR / "evals" / "labels.csv")
    parser.add_argument("--snapshots-dir", type=Path, default=ROOT_DIR / "evals" / "snapshots")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-heuristic", action="store_true")
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_SECONDS)
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    parser.add_argument("--fresh", action="store_true", help="Ignore evals/results/cache.jsonl and re-evaluate")
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible chat completions base URL")
    parser.add_argument("--model", type=str, default=None, help="Override LLM model identifier")
    parser.add_argument(
        "--api-key-env",
        type=str,
        default=None,
        help="Environment variable NAME holding the provider API key (never pass the key itself)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature override for evaluation runs (omit to keep production default 0.3)",
    )
    args = parser.parse_args()

    try:
        llm_service, source_desc = resolve_eval_llm_config(
            allow_heuristic=args.allow_heuristic,
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            include_format_example=True,
            temperature=args.temperature,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    res = await run_evaluation_harness(
        labels_path=args.labels,
        snapshots_dir=args.snapshots_dir,
        repeats=args.repeats,
        llm_service=llm_service,
        allow_heuristic=args.allow_heuristic,
        cache_path=args.cache_file,
        fresh=args.fresh,
        min_interval=args.min_interval,
        max_calls=args.max_calls,
        preflight=True,
    )
    print(format_eval_report(res))
    return int(res.get("exit_code", 1 if res.get("result_invalid") else 0))


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
