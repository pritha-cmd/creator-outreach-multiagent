"""Evaluation snapshot exporter and importer (strips all emails and secrets)."""

from datetime import datetime, timezone
import json
import re
from pathlib import Path
from typing import Any, Optional

from utils.security import _EMAIL_IN_TEXT_RE, mask_secrets

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOTS_DIR = ROOT_DIR / "evals" / "snapshots"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "brand").strip().lower()).strip("_")
    return slug or "brand"


def _strip_emails_and_secrets(text: str, max_len: Optional[int] = None) -> str:
    """Mask API keys/tokens and redact all email addresses without leaving raw domains."""
    if not text:
        return ""
    masked = mask_secrets(str(text))
    masked = _EMAIL_IN_TEXT_RE.sub("[REDACTED_EMAIL]", masked)
    if max_len is not None and len(masked) > max_len:
        return masked[:max_len]
    return masked


def _next_snapshot_path(
    target_dir: Path,
    brand_slug: str,
    date_str: str,
    run_id: Optional[str] = None,
) -> Path:
    """Allocate a non-overwriting snapshot path using run_id or HHMMSS plus collision suffix."""
    if run_id:
        tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(run_id)).strip("_")
    else:
        tag = datetime.now(timezone.utc).strftime("%H%M%S")
    stem = f"{brand_slug}_{date_str}_{tag}" if tag else f"{brand_slug}_{date_str}"
    candidate = target_dir / f"{stem}.json"
    idx = 2
    while candidate.exists():
        candidate = target_dir / f"{stem}_{idx}.json"
        idx += 1
    return candidate


def _clean_samples(samples: list[Any]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for s in samples or []:
        if not isinstance(s, dict):
            continue
        views_val = s.get("views") if s.get("views") is not None else s.get("view_count")
        cleaned.append(
            {
                "id": s.get("id") or s.get("video_id") or "",
                "title": s.get("title", ""),
                "url": s.get("url", ""),
                "description": _strip_emails_and_secrets(str(s.get("description", "") or ""), max_len=300),
                "views": views_val,
                "likes": s.get("likes"),
                "comments": s.get("comments"),
                "published_at": s.get("published_at"),
            }
        )
    return cleaned


def save_eval_snapshot(
    state_or_report: dict[str, Any],
    snapshots_dir: Optional[Path] = None,
) -> Path:
    """Write evals/snapshots/<brand-slug>_<date>.json without any emails or secrets."""
    target_dir = Path(snapshots_dir) if snapshots_dir else DEFAULT_SNAPSHOTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    brief = state_or_report.get("brand_brief") or state_or_report.get("brief") or {}
    if hasattr(brief, "model_dump"):
        brief_dict = brief.model_dump(mode="json")
    else:
        brief_dict = dict(brief)

    raw_creators = (
        state_or_report.get("discovered_creators")
        or state_or_report.get("evaluated_creators")
        or []
    )
    creators_payload: list[dict[str, Any]] = []
    for c in raw_creators:
        if hasattr(c, "model_dump"):
            d = c.model_dump(mode="json")
        else:
            d = dict(c)
        creators_payload.append(
            {
                "platform": d.get("platform", "youtube"),
                "platform_id": d.get("platform_id", ""),
                "handle": d.get("handle", ""),
                "title": d.get("title", ""),
                "url": d.get("url", ""),
                "follower_count": d.get("follower_count"),
                "country": d.get("country"),
                "language": d.get("language"),
                "description": _strip_emails_and_secrets(str(d.get("description", "") or "")),
                "recent_content_samples": _clean_samples(d.get("recent_content_samples") or []),
            }
        )

    brand_slug = _slugify(str(brief_dict.get("brand_name", "brand")))
    now_utc = datetime.now(timezone.utc)
    date_str = now_utc.strftime("%Y-%m-%d")
    out_path = _next_snapshot_path(
        target_dir,
        brand_slug,
        date_str,
        run_id=state_or_report.get("run_id"),
    )

    snapshot_obj = {
        "snapshot_version": 1,
        "created_at": now_utc.isoformat(),
        "data_source": state_or_report.get("data_source", "UNKNOWN"),
        "partial": bool(state_or_report.get("partial", False)),
        "brief": brief_dict,
        "creators": creators_payload,
    }
    out_path.write_text(json.dumps(snapshot_obj, indent=2, default=str), encoding="utf-8")
    return out_path


def import_snapshot_from_run_json(
    run_json_path: Path,
    snapshots_dir: Optional[Path] = None,
) -> tuple[Path, list[str]]:
    """Best-effort import of an existing out/run_*.json into evals/snapshots/, noting missing fields."""
    raw = json.loads(Path(run_json_path).read_text(encoding="utf-8"))
    brief = raw.get("brief") or {}
    discovery = raw.get("discovery") or []
    eval_by_handle = {str(r.get("handle", "")).lstrip("@"): r for r in (raw.get("evaluation") or [])}

    creators: list[dict[str, Any]] = []
    missing_descriptions = 0
    missing_samples = 0

    for d_row in discovery:
        handle = str(d_row.get("handle", "")).lstrip("@")
        ev_row = eval_by_handle.get(handle, {})
        ev_urls = ev_row.get("evidence_urls") or []
        samples = [
            {"id": "", "title": "", "url": u, "description": "", "view_count": None, "likes": None, "comments": None}
            for u in ev_urls
        ]
        # out/run_*.json does not store channel descriptions or per-video titles/stats
        missing_descriptions += 1
        if not samples or all(not s.get("title") for s in samples):
            missing_samples += 1

        creators.append(
            {
                "platform": d_row.get("platform", "youtube"),
                "platform_id": "",
                "handle": handle,
                "title": d_row.get("title", ""),
                "url": d_row.get("url", ""),
                "follower_count": d_row.get("followers"),
                "country": None,
                "language": None,
                "description": "",
                "recent_content_samples": samples,
            }
        )

    warnings: list[str] = []
    if not creators:
        warnings.append(f"{run_json_path.name} contains 0 discovery rows.")
    if missing_descriptions > 0:
        warnings.append(
            f"{run_json_path.name} lacks channel descriptions for {missing_descriptions}/{len(creators)} creator(s) (not saved in out/run_*.json)."
        )
    if missing_samples > 0:
        warnings.append(
            f"{run_json_path.name} lacks recent video titles and per-video stats (views/likes/comments) for {missing_samples}/{len(creators)} creator(s)."
        )
    if missing_descriptions > 0 or missing_samples > 0 or not creators:
        warnings.append(
            "This imported snapshot cannot be used for evaluation; capture complete creator data with "
            "`python scripts/demo_run.py --brief-file <brief.json> --snapshot-handles \"<h1>,<h2>\"`."
        )

    out_path = save_eval_snapshot(
        {
            "run_id": raw.get("run_id") or Path(run_json_path).stem,
            "brand_brief": brief,
            "discovered_creators": creators,
            "data_source": raw.get("data_source", "IMPORTED_RUN_JSON"),
        },
        snapshots_dir=snapshots_dir,
    )
    return out_path, warnings
