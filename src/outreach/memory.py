"""Duplicate-prevention memory abstraction: SQLite locally, gravity.memory when hosted."""

from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from database.repository import CreatorRepository
from utils.logging import logger

try:
    import gravity
    from gravity import MemoryQuotaError
except ImportError:
    gravity = None

    class MemoryQuotaError(Exception):
        """Fallback placeholder when gravity SDK is not installed locally."""


class ContactMemory(Protocol):
    """Interface for checking and recording contacted creators."""

    def is_contacted(self, platform: str, platform_id: str) -> bool:
        ...

    def mark_contacted(self, platform: str, platform_id: str, metadata: dict[str, Any]) -> None:
        ...


class SqliteContactMemory:
    """Local persistent contact store backed by SQLite."""

    def __init__(self, repo: CreatorRepository):
        self.repo = repo

    def is_contacted(self, platform: str, platform_id: str) -> bool:
        return self.repo.is_creator_contacted(platform, platform_id)

    def mark_contacted(self, platform: str, platform_id: str, metadata: dict[str, Any]) -> None:
        # SQLite records SENT messages via repo.record_email_sent(); nothing extra needed here.
        return None


class GravityContactMemory:
    """Hosted persistent contact store backed by gravity.memory.collection.

    Note: Hosted Gravity container disk does not persist across runs, so
    contacted creator state must be stored in a declared gravity.memory collection.
    """

    def __init__(self, collection_name: str = "contacted_creators", memory_client: Any = None):
        self._memory = memory_client or (gravity.memory if gravity is not None else None)
        self._collection_name = collection_name

    def _collection(self):
        if self._memory is None:
            raise RuntimeError("gravity.memory is unavailable in this runtime")
        return self._memory.collection(self._collection_name)

    @staticmethod
    def _key(platform: str, platform_id: str) -> str:
        return f"{platform}:{platform_id}"

    def is_contacted(self, platform: str, platform_id: str) -> bool:
        key = self._key(platform, platform_id)
        col = self._collection()
        found = col.has_many([key])
        if isinstance(found, dict):
            return key in found
        return key in set(found or [])

    def mark_contacted(self, platform: str, platform_id: str, metadata: dict[str, Any]) -> None:
        key = self._key(platform, platform_id)
        payload = {
            "platform": platform,
            "platform_id": platform_id,
            "contacted_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }
        try:
            self._collection().put(key, payload)
        except MemoryQuotaError as exc:
            logger.warning(f"[GravityContactMemory] Quota exceeded recording {key}: {exc}")


def get_contact_memory(repo: CreatorRepository) -> ContactMemory:
    """Select GravityContactMemory when hosted on Gravity, else SqliteContactMemory."""
    if gravity is not None and getattr(gravity, "memory", None) is not None:
        return GravityContactMemory()
    return SqliteContactMemory(repo)
