"""Reviewer feedback persistence across runs: SQLite locally, gravity.memory when hosted."""

from datetime import datetime, timezone
import re
from typing import Any, Optional, Protocol
import uuid

from database.repository import CreatorRepository
from utils.logging import logger
from utils.security import mask_secrets

try:
    import gravity
    from gravity import MemoryQuotaError
except ImportError:
    gravity = None

    class MemoryQuotaError(Exception):
        """Fallback placeholder when gravity SDK is not installed locally."""


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,10}\b")
_URL_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
DEFAULT_MAX_FEEDBACK_ITEMS = 500
DEFAULT_MAX_REASON_LEN = 240


def _brand_key(brand_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (brand_name or "").strip().lower()).strip("_")
    return slug or "default_brand"


def sanitize_feedback_text(text: str, max_len: int = DEFAULT_MAX_REASON_LEN) -> str:
    """Strip emails, URLs, and tokens from reviewer feedback text and cap length."""
    if not text:
        return ""
    cleaned = mask_secrets(str(text), mask_urls=True)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _URL_RE.sub("[REDACTED_URL]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


class ReviewerFeedbackMemory(Protocol):
    """Interface for persisting and retrieving brand-scoped reviewer feedback."""

    def record_rejection_feedback(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        reason: str,
        campaign_id: str = "",
    ) -> Optional[dict[str, Any]]:
        ...

    def record_gateway_decline_event(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        status: str,
        campaign_id: str = "",
    ) -> None:
        ...

    def get_recent_rejection_feedback(
        self, brand_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        ...


class SqliteReviewerFeedbackMemory:
    """Local persistent reviewer feedback store backed by SQLite (500-item cap)."""

    def __init__(self, repo: CreatorRepository, max_items: int = DEFAULT_MAX_FEEDBACK_ITEMS):
        self.repo = repo
        self.max_items = max_items

    def record_rejection_feedback(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        reason: str,
        campaign_id: str = "",
    ) -> Optional[dict[str, Any]]:
        cleaned = sanitize_feedback_text(reason)
        if not cleaned:
            return None
        return self.repo.save_reviewer_feedback(
            brand_name=brand_name,
            draft_id=draft_id,
            creator_id=creator_id,
            campaign_id=campaign_id,
            event_kind="reviewer_rejection",
            reason=cleaned,
            max_items=self.max_items,
        )

    def record_gateway_decline_event(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        status: str,
        campaign_id: str = "",
    ) -> None:
        # Gateway declines never store prompt guidance text.
        self.repo.save_reviewer_feedback(
            brand_name=brand_name,
            draft_id=draft_id,
            creator_id=creator_id,
            campaign_id=campaign_id,
            event_kind="gateway_decline",
            reason=None,
            max_items=self.max_items,
        )

    def get_recent_rejection_feedback(
        self, brand_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        return self.repo.get_recent_reviewer_feedback(brand_name=brand_name, limit=limit)


class GravityReviewerFeedbackMemory:
    """Hosted persistent reviewer feedback backed by gravity.memory.collection('reviewer_feedback')."""

    def __init__(
        self,
        collection_name: str = "reviewer_feedback",
        memory_client: Any = None,
        max_items: int = DEFAULT_MAX_FEEDBACK_ITEMS,
    ):
        self._memory = memory_client or (gravity.memory if gravity is not None else None)
        self._collection_name = collection_name
        self.max_items = max_items

    def _collection(self):
        if self._memory is None:
            raise RuntimeError("gravity.memory is unavailable in this runtime")
        return self._memory.collection(self._collection_name)

    def _enforce_cap(self, col: Any) -> None:
        try:
            current = col.count()
            if current >= self.max_items:
                existing = col.find(limit=self.max_items)
                if existing and len(existing) >= self.max_items:
                    # find() returns newest first; delete oldest items at tail
                    for old_key, _ in existing[self.max_items - 1 :]:
                        col.delete(old_key)
        except Exception:
            pass

    def record_rejection_feedback(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        reason: str,
        campaign_id: str = "",
    ) -> Optional[dict[str, Any]]:
        cleaned = sanitize_feedback_text(reason)
        if not cleaned:
            return None
        col = self._collection()
        self._enforce_cap(col)
        now_iso = datetime.now(timezone.utc).isoformat()
        b_key = _brand_key(brand_name)
        item_key = f"{b_key}:{draft_id}:{uuid.uuid4().hex[:6]}"[:500]
        payload = {
            "brand_key": b_key,
            "brand_name": brand_name,
            "draft_id": draft_id,
            "creator_id": creator_id,
            "campaign_id": campaign_id,
            "event_kind": "reviewer_rejection",
            "reason": cleaned,
            "created_at": now_iso,
        }
        try:
            col.put(item_key, payload)
        except MemoryQuotaError as exc:
            logger.warning(f"[GravityReviewerFeedbackMemory] Quota exceeded writing {item_key}: {exc}")
            return None
        return payload

    def record_gateway_decline_event(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        status: str,
        campaign_id: str = "",
    ) -> None:
        col = self._collection()
        self._enforce_cap(col)
        b_key = _brand_key(brand_name)
        item_key = f"gw:{b_key}:{draft_id}:{uuid.uuid4().hex[:6]}"[:500]
        payload = {
            "brand_key": b_key,
            "brand_name": brand_name,
            "draft_id": draft_id,
            "creator_id": creator_id,
            "campaign_id": campaign_id,
            "event_kind": "gateway_decline",
            "gateway_status": status,
            "reason": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            col.put(item_key, payload)
        except MemoryQuotaError as exc:
            logger.warning(f"[GravityReviewerFeedbackMemory] Quota exceeded recording event {item_key}: {exc}")

    def get_recent_rejection_feedback(
        self, brand_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        col = self._collection()
        b_key = _brand_key(brand_name)
        rows = col.find(
            where={"brand_key": b_key, "event_kind": "reviewer_rejection"},
            limit=max(limit * 3, 25),
        )
        out: list[dict[str, Any]] = []
        for _k, val in rows or []:
            if isinstance(val, dict) and val.get("reason") and val.get("event_kind") == "reviewer_rejection":
                out.append(val)
                if len(out) >= limit:
                    break
        return out


def get_feedback_memory(repo: CreatorRepository) -> ReviewerFeedbackMemory:
    """Select GravityReviewerFeedbackMemory when hosted on Gravity, else SqliteReviewerFeedbackMemory."""
    if gravity is not None and getattr(gravity, "memory", None) is not None:
        return GravityReviewerFeedbackMemory()
    return SqliteReviewerFeedbackMemory(repo)
