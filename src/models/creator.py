"""Creator domain model and candidate representations."""

import uuid
from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field

from models.schemas import (
    ApprovalRecord,
    ContentIntelligenceReport,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
)


class DiscoveredCreator(BaseModel):
    """Raw candidate creator returned by the Research & Discovery Agent."""
    platform: Platform
    platform_id: str = Field(..., description="Unique platform identifier (channel ID or profile handle)")
    handle: str
    title: str
    url: str
    follower_count: Optional[int] = Field(default=None, ge=0)
    description: str = ""
    country: Optional[str] = None
    language: Optional[str] = None
    thumbnail_url: Optional[str] = None
    recent_content_samples: list[dict] = Field(default_factory=list)
    source_url: str = ""
    data_source: str = "UNSPECIFIED"
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def composite_id(self) -> str:
        """Stable deduplication key: <platform>:<platform_id>"""
        return f"{self.platform.value}:{self.platform_id}"


class EnrichedCreator(BaseModel):
    """Creator enriched with public contact and bio details."""
    platform: Platform
    platform_id: str
    handle: str
    title: str
    url: str
    follower_count: Optional[int] = Field(default=None, ge=0)
    description: str = ""
    country: Optional[str] = None
    language: Optional[str] = None
    email: Optional[str] = None
    email_status: EmailStatus = EmailStatus.UNAVAILABLE
    email_source: Optional[str] = None
    social_links: list[str] = Field(default_factory=list)
    enriched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def composite_id(self) -> str:
        return f"{self.platform.value}:{self.platform_id}"


class Creator(BaseModel):
    """Comprehensive creator profile spanning discovery through outreach."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    platform: Platform
    platform_id: str
    handle: str
    title: str
    url: str
    follower_count: Optional[int] = Field(default=None, ge=0)
    country: Optional[str] = None
    language: Optional[str] = None
    description: str = ""
    email: Optional[str] = None
    email_status: EmailStatus = EmailStatus.UNAVAILABLE
    email_source: Optional[str] = None
    social_links: list[str] = Field(default_factory=list)
    manual_contact_options: list[dict[str, str]] = Field(default_factory=list)
    other_links: list[dict[str, str]] = Field(default_factory=list)
    recent_content_samples: list[dict] = Field(default_factory=list)
    outreach_status: OutreachStatus = OutreachStatus.DISCOVERED
    metrics: Optional[EngagementMetrics] = None
    evaluation: Optional[EvaluationResult] = None
    content_intelligence: Optional[ContentIntelligenceReport] = None
    outreach_draft: Optional[PersonalizedOutreachDraft] = None
    approval: Optional[ApprovalRecord] = None
    data_source: str = "UNSPECIFIED"
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def composite_id(self) -> str:
        return f"{self.platform.value}:{self.platform_id}"
