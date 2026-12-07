"""SQLite Repository providing typed CRUD operations and query helpers."""

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from database.connection import DatabaseConnection
from database.migrations import init_database
from models.creator import Creator, DiscoveredCreator, EnrichedCreator
from models.schemas import (
    ApprovalStatus,
    BrandBrief,
    ContentAnchor,
    ContentIntelligenceReport,
    EmailStatus,
    EngagementMetrics,
    EvaluationResult,
    OutreachStatus,
    PersonalizedOutreachDraft,
    Platform,
    QualificationCategory,
)
from utils.logging import ExecutionStep, logger


class CreatorRepository:
    """Repository managing persistence for creators, campaigns, and outreach."""

    def __init__(self, db_conn: Optional[DatabaseConnection] = None):
        self.db = db_conn or DatabaseConnection()
        # Ensure tables exist
        init_database(self.db)

    def _follower_column_allows_null(self, conn: Any) -> bool:
        """Check whether creators.follower_count permits NULL on pre-existing DB schemas."""
        cols = conn.execute("PRAGMA table_info(creators)").fetchall()
        for col in cols:
            if col[1] == "follower_count":
                return col[3] == 0
        return True

    # --------------------------------------------------------------------------
    # Creators Management
    # --------------------------------------------------------------------------

    def upsert_creator(self, creator: Creator) -> str:
        """Insert or update creator preserving stable ID on duplicate composite key."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self.db.session() as conn:
            cursor = conn.cursor()
            db_followers: Optional[int] = creator.follower_count
            if db_followers is None and not self._follower_column_allows_null(conn):
                db_followers = -1
            # Check existing
            cursor.execute(
                "SELECT id FROM creators WHERE platform = ? AND platform_id = ?",
                (creator.platform.value, creator.platform_id),
            )
            row = cursor.fetchone()
            if row:
                creator_id = row["id"]
                cursor.execute(
                    """
                    UPDATE creators SET
                        handle = ?,
                        title = ?,
                        url = ?,
                        follower_count = ?,
                        country = ?,
                        language = ?,
                        description = ?,
                        email = coalesce(?, email),
                        email_status = ?,
                        email_source = coalesce(?, email_source),
                        social_links_json = ?,
                        outreach_status = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        creator.handle,
                        creator.title,
                        creator.url,
                        db_followers,
                        creator.country,
                        creator.language,
                        creator.description,
                        creator.email,
                        creator.email_status.value,
                        creator.email_source,
                        json.dumps(creator.social_links),
                        creator.outreach_status.value,
                        now_str,
                        creator_id,
                    ),
                )
                return creator_id
            else:
                creator_id = creator.id or str(uuid.uuid4())
                cursor.execute(
                    """
                    INSERT INTO creators (
                        id, platform, platform_id, handle, title, url,
                        follower_count, country, language, description,
                        email, email_status, email_source, social_links_json, outreach_status,
                        discovered_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        creator_id,
                        creator.platform.value,
                        creator.platform_id,
                        creator.handle,
                        creator.title,
                        creator.url,
                        db_followers,
                        creator.country,
                        creator.language,
                        creator.description,
                        creator.email,
                        creator.email_status.value,
                        creator.email_source,
                        json.dumps(creator.social_links),
                        creator.outreach_status.value,
                        creator.discovered_at.isoformat(),
                        now_str,
                    ),
                )
                return creator_id

    def get_creator_by_platform_id(self, platform: str, platform_id: str) -> Optional[Creator]:
        """Fetch creator by platform and platform_id."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM creators WHERE platform = ? AND platform_id = ?",
                (platform, platform_id),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_creator(row)

    def get_creator_by_id(self, creator_id: str) -> Optional[Creator]:
        """Fetch creator by primary key."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM creators WHERE id = ?", (creator_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_creator(row)

    def list_creators(
        self,
        platform: Optional[str] = None,
        outreach_status: Optional[str] = None,
        limit: int = 100,
    ) -> list[Creator]:
        """Query creators with optional status and platform filters."""
        query = "SELECT * FROM creators WHERE 1=1"
        params: list[Any] = []
        if platform:
            query += " AND platform = ?"
            params.append(platform)
        if outreach_status:
            query += " AND outreach_status = ?"
            params.append(outreach_status)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)

        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [self._row_to_creator(r) for r in rows]

    def is_creator_contacted(self, platform: str, platform_id: str) -> bool:
        """Check if creator was previously contacted to avoid duplicate outreach."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT m.id FROM outreach_messages m
                JOIN creators c ON m.creator_id = c.id
                WHERE c.platform = ? AND c.platform_id = ?
                  AND m.delivery_status = 'SENT'
                LIMIT 1
                """,
                (platform, platform_id),
            )
            return cursor.fetchone() is not None

    # --------------------------------------------------------------------------
    # Evaluations Management
    # --------------------------------------------------------------------------

    def save_evaluation(self, creator_id: str, evaluation: EvaluationResult) -> str:
        """Save deterministic evaluation and update creator status."""
        eval_id = str(uuid.uuid4())
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO evaluations (
                    id, creator_id, views_based_er, subscriber_based_er,
                    classification, niche_relevance_score, follower_count_fit,
                    engagement_fit, rejection_reasons_json, evidence_summary, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    creator_id,
                    None,  # will be stored from metrics
                    None,
                    evaluation.classification.value,
                    evaluation.niche_relevance_score,
                    1 if evaluation.follower_count_fit else 0,
                    1 if evaluation.engagement_fit else 0,
                    json.dumps(evaluation.rejection_reasons),
                    evaluation.evidence_summary,
                    evaluation.evaluated_at.isoformat(),
                ),
            )
            # Update creator outreach status
            new_status = (
                OutreachStatus.QUALIFIED
                if evaluation.classification == QualificationCategory.PASS
                else (
                    OutreachStatus.NEEDS_REVIEW
                    if evaluation.classification == QualificationCategory.REVIEW
                    else OutreachStatus.REJECTED
                )
            )
            cursor.execute(
                "UPDATE creators SET outreach_status = ?, updated_at = ? WHERE id = ?",
                (new_status.value, datetime.now(timezone.utc).isoformat(), creator_id),
            )
        return eval_id

    # --------------------------------------------------------------------------
    # Content Intelligence
    # --------------------------------------------------------------------------

    def save_content_intelligence(self, report: ContentIntelligenceReport) -> str:
        """Save or replace content intelligence for a creator."""
        intel_id = str(uuid.uuid4())
        now_str = datetime.now(timezone.utc).isoformat()
        with self.db.session() as conn:
            cursor = conn.cursor()
            # Ensure creator exists to preserve foreign key constraint
            cursor.execute("SELECT id FROM creators WHERE id = ?", (report.creator_id,))
            if not cursor.fetchone():
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO creators (
                        id, platform, platform_id, handle, title, url,
                        follower_count, email_status, outreach_status, discovered_at, updated_at
                    ) VALUES (?, 'youtube', ?, ?, ?, ?, 0, 'UNAVAILABLE', 'DISCOVERED', ?, ?)
                    """,
                    (
                        report.creator_id,
                        report.creator_id,
                        f"creator_{report.creator_id[:8]}",
                        f"Creator {report.creator_id[:8]}",
                        "https://youtube.com",
                        now_str,
                        now_str,
                    ),
                )

            cursor.execute(
                """
                INSERT OR REPLACE INTO content_intelligence (
                    id, creator_id, dominant_themes_json, recurring_subjects_json,
                    communication_style, brand_alignment_score, brand_safety_flag,
                    anchor_content_json, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    intel_id,
                    report.creator_id,
                    json.dumps(report.dominant_themes),
                    json.dumps(report.recurring_subjects),
                    report.communication_style,
                    report.brand_alignment_score,
                    1 if report.brand_safety_flag else 0,
                    report.anchor_content.model_dump_json() if report.anchor_content else "{}",
                    report.analyzed_at.isoformat(),
                ),
            )
        return intel_id

    # --------------------------------------------------------------------------
    # Campaigns & Outreach Management
    # --------------------------------------------------------------------------

    def create_campaign(self, brief: BrandBrief) -> str:
        """Create a new brand campaign record."""
        campaign_id = str(uuid.uuid4())
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO campaigns (
                    id, brand_name, brand_description, product_category,
                    target_niche, target_country, budget_tier, collaboration_type,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    campaign_id,
                    brief.brand_name,
                    brief.brand_description,
                    brief.product_category,
                    brief.target_niche,
                    brief.target_country,
                    brief.budget_tier,
                    brief.preferred_collaboration_type,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return campaign_id

    def save_outreach_draft(
        self, campaign_id: str, draft: PersonalizedOutreachDraft
    ) -> str:
        """Save a personalized outreach draft awaiting approval."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self.db.session() as conn:
            cursor = conn.cursor()
            # Ensure campaign exists
            cursor.execute("SELECT id FROM campaigns WHERE id = ?", (campaign_id,))
            if not cursor.fetchone():
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO campaigns (
                        id, brand_name, brand_description, product_category,
                        target_niche, target_country, budget_tier, collaboration_type,
                        created_at
                    ) VALUES (?, 'Default Brand', 'Collaboration campaign', 'General', 'General', 'India', 'Standard', 'Review', ?)
                    """,
                    (campaign_id, now_str),
                )

            # Ensure creator exists
            cursor.execute("SELECT id FROM creators WHERE id = ?", (draft.creator_id,))
            if not cursor.fetchone():
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO creators (
                        id, platform, platform_id, handle, title, url,
                        follower_count, email, email_status, outreach_status, discovered_at, updated_at
                    ) VALUES (?, 'youtube', ?, ?, ?, ?, 0, ?, 'UNAVAILABLE', 'DRAFT_READY', ?, ?)
                    """,
                    (
                        draft.creator_id,
                        draft.creator_id,
                        draft.recipient_name.lower().replace(" ", "_"),
                        draft.recipient_name,
                        draft.referenced_anchor_url,
                        draft.recipient_email,
                        now_str,
                        now_str,
                    ),
                )

            cursor.execute(
                """
                INSERT INTO outreach_messages (
                    id, campaign_id, creator_id, recipient_name, recipient_email,
                    subject, body, personalized_hook, anchor_title, anchor_url,
                    approval_status, delivery_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    recipient_email = excluded.recipient_email,
                    subject = excluded.subject,
                    body = excluded.body
                """,
                (
                    draft.draft_id,
                    campaign_id,
                    draft.creator_id,
                    draft.recipient_name,
                    draft.recipient_email,
                    draft.subject_line,
                    draft.pitch_body,
                    draft.personalized_hook,
                    draft.referenced_anchor_title,
                    draft.referenced_anchor_url,
                    ApprovalStatus.PENDING.value,
                    "DRAFT",
                    draft.created_at.isoformat(),
                ),
            )
            # Update creator outreach status to DRAFT_READY unless already approved/sent
            cursor.execute(
                """
                UPDATE creators SET outreach_status = ?
                WHERE id = ? AND outreach_status NOT IN (?, ?)
                """,
                (
                    OutreachStatus.DRAFT_READY.value,
                    draft.creator_id,
                    OutreachStatus.APPROVED.value,
                    OutreachStatus.SENT.value,
                ),
            )
        return draft.draft_id

    def update_outreach_approval(
        self,
        message_id: str,
        status: ApprovalStatus,
        reviewed_by: str,
        notes: Optional[str] = None,
    ) -> bool:
        """Update approval status for an outreach message."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE outreach_messages SET
                    approval_status = ?,
                    reviewed_by = ?,
                    reviewed_at = ?,
                    review_notes = ?
                WHERE id = ?
                """,
                (status.value, reviewed_by, now_str, notes, message_id),
            )
            if cursor.rowcount == 0:
                return False

            # Update creator status
            cursor.execute(
                "SELECT creator_id FROM outreach_messages WHERE id = ?", (message_id,)
            )
            row = cursor.fetchone()
            if row:
                if status == ApprovalStatus.APPROVED:
                    c_status = OutreachStatus.APPROVED
                elif status == ApprovalStatus.REJECTED:
                    c_status = OutreachStatus.REJECTED
                else:
                    c_status = OutreachStatus.PENDING_APPROVAL
                cursor.execute(
                    "UPDATE creators SET outreach_status = ? WHERE id = ?",
                    (c_status.value, row["creator_id"]),
                )
        return True

    def is_draft_sent(self, message_id: str) -> bool:
        """Check if a specific outreach draft has already been confirmed SENT or SIMULATED_SENT."""
        return self.get_draft_delivery_status(message_id) in ("SENT", "SIMULATED_SENT", "TEST_SENT")

    def get_outreach_approval_details(
        self, message_id: str
    ) -> tuple[Optional[ApprovalStatus], Optional[str], Optional[str]]:
        """Return persisted (ApprovalStatus, reviewed_by, review_notes) for a draft."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT approval_status, reviewed_by, review_notes FROM outreach_messages WHERE id = ? LIMIT 1",
                (message_id,),
            )
            row = cursor.fetchone()
            if not row or not row["approval_status"]:
                return None, None, None
            return ApprovalStatus(row["approval_status"]), row["reviewed_by"], row["review_notes"]

    def get_draft_delivery_status(self, message_id: str) -> Optional[str]:
        """Return persisted delivery_status for a draft if already finalized."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT delivery_status FROM outreach_messages WHERE id = ? LIMIT 1",
                (message_id,),
            )
            row = cursor.fetchone()
            return row["delivery_status"] if row else None

    def get_outreach_approval_status(self, message_id: str) -> Optional[ApprovalStatus]:
        """Return persisted ApprovalStatus for a draft, or None if not staged."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT approval_status FROM outreach_messages WHERE id = ? LIMIT 1",
                (message_id,),
            )
            row = cursor.fetchone()
            if not row or not row["approval_status"]:
                return None
            return ApprovalStatus(row["approval_status"])

    def update_outreach_draft_content(self, message_id: str, subject: str, body: str) -> bool:
        """Persist human edits to an outreach draft's subject or body."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE outreach_messages SET subject = ?, body = ? WHERE id = ?",
                (subject, body, message_id),
            )
            return cursor.rowcount > 0

    def record_email_sent(
        self,
        message_id: str,
        delivery_status: str,
        error_message: Optional[str] = None,
    ) -> bool:
        """Record transmission outcome of an approved email."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE outreach_messages SET
                    delivery_status = ?,
                    sent_at = ?,
                    last_contact_at = ?,
                    error_message = ?
                WHERE id = ?
                """,
                (delivery_status, now_str, now_str, error_message, message_id),
            )
            if cursor.rowcount == 0:
                return False

            if delivery_status == "SENT":
                cursor.execute(
                    """
                    UPDATE creators SET outreach_status = ?
                    WHERE id = (SELECT creator_id FROM outreach_messages WHERE id = ?)
                    """,
                    (OutreachStatus.SENT.value, message_id),
                )
        return True

    def list_outreach_messages(
        self,
        campaign_id: Optional[str] = None,
        approval_status: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List outreach messages with creator and campaign metadata."""
        query = """
            SELECT m.*, c.handle, c.title as creator_title, c.platform, c.url as creator_url
            FROM outreach_messages m
            JOIN creators c ON m.creator_id = c.id
            WHERE 1=1
        """
        params: list[Any] = []
        if campaign_id:
            query += " AND m.campaign_id = ?"
            params.append(campaign_id)
        if approval_status:
            query += " AND m.approval_status = ?"
            params.append(approval_status)
        query += " ORDER BY m.created_at DESC"

        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    # --------------------------------------------------------------------------
    # Execution Logs
    # --------------------------------------------------------------------------

    def log_execution_step(self, step: ExecutionStep) -> None:
        """Record an agent execution event for auditability."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO execution_logs (
                    step_id, campaign_id, agent_name, action, status, duration_ms,
                    input_summary, output_summary, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step.step_id,
                    step.campaign_id,
                    step.agent_name,
                    step.action,
                    step.status,
                    step.duration_ms,
                    step.input_summary,
                    step.output_summary,
                    step.error_message,
                    step.timestamp.isoformat(),
                ),
            )

    def get_execution_logs(
        self, limit: int = 50, campaign_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Retrieve recent agent execution traces, optionally scoped to one campaign."""
        with self.db.session() as conn:
            cursor = conn.cursor()
            if campaign_id:
                cursor.execute(
                    "SELECT * FROM execution_logs WHERE campaign_id = ? ORDER BY id DESC LIMIT ?",
                    (campaign_id, limit),
                )
            else:
                cursor.execute(
                    "SELECT * FROM execution_logs ORDER BY id DESC LIMIT ?", (limit,)
                )
            return [dict(r) for r in cursor.fetchall()]

    # Reviewer Feedback Loop (local SQLite fallback for gravity.memory)
    # --------------------------------------------------------------------------

    def save_reviewer_feedback(
        self,
        brand_name: str,
        draft_id: str,
        creator_id: str,
        event_kind: str = "reviewer_rejection",
        reason: Optional[str] = None,
        campaign_id: str = "",
        max_items: int = 500,
    ) -> dict[str, Any]:
        """Persist reviewer feedback or gateway decline event, keeping at most `max_items` rows."""
        now_iso = datetime.now(timezone.utc).isoformat()
        brand_key = re.sub(r"[^a-z0-9]+", "_", (brand_name or "").strip().lower()).strip("_") or "default_brand"
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO reviewer_feedback (brand_key, brand_name, draft_id, creator_id, campaign_id, event_kind, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (brand_key, brand_name, draft_id, creator_id, campaign_id, event_kind, reason, now_iso),
            )
            cursor.execute("SELECT COUNT(*) FROM reviewer_feedback")
            total = int(cursor.fetchone()[0])
            if total > max_items:
                excess = total - max_items
                cursor.execute(
                    "DELETE FROM reviewer_feedback WHERE id IN (SELECT id FROM reviewer_feedback ORDER BY id ASC LIMIT ?)",
                    (excess,),
                )
        return {
            "brand_key": brand_key,
            "brand_name": brand_name,
            "draft_id": draft_id,
            "creator_id": creator_id,
            "campaign_id": campaign_id,
            "event_kind": event_kind,
            "reason": reason,
            "created_at": now_iso,
        }

    def get_recent_reviewer_feedback(
        self, brand_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Return up to `limit` most recent non-empty reviewer rejection reasons for `brand_name`."""
        brand_key = re.sub(r"[^a-z0-9]+", "_", (brand_name or "").strip().lower()).strip("_") or "default_brand"
        with self.db.session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT brand_key, brand_name, draft_id, creator_id, campaign_id, event_kind, reason, created_at
                FROM reviewer_feedback
                WHERE brand_key = ?
                  AND event_kind = 'reviewer_rejection'
                  AND reason IS NOT NULL
                  AND TRIM(reason) != ''
                ORDER BY id DESC
                LIMIT ?
                """,
                (brand_key, limit),
            )
            return [dict(r) for r in cursor.fetchall()]

    # --------------------------------------------------------------------------
    # Internal Helpers
    # --------------------------------------------------------------------------

    def _row_to_creator(self, row: Any) -> Creator:
        """Convert a database row into a validated Creator Pydantic model."""
        raw_email_status = row["email_status"]
        if raw_email_status == "VERIFIED":
            raw_email_status = EmailStatus.FOUND_PUBLIC.value
        raw_followers = row["follower_count"]
        followers = None if (raw_followers is None or int(raw_followers) < 0) else int(raw_followers)
        return Creator(
            id=row["id"],
            platform=Platform(row["platform"]),
            platform_id=row["platform_id"],
            handle=row["handle"],
            title=row["title"],
            url=row["url"],
            follower_count=followers,
            country=row["country"],
            language=row["language"],
            description=row["description"],
            email=row["email"],
            email_status=EmailStatus(raw_email_status),
            email_source=row["email_source"] if "email_source" in row.keys() else None,
            social_links=json.loads(row["social_links_json"] or "[]"),
            outreach_status=OutreachStatus(row["outreach_status"]),
            discovered_at=datetime.fromisoformat(row["discovered_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
