"""Database schema migrations and table definitions for SQLite."""

from database.connection import DatabaseConnection
from utils.logging import logger

SCHEMA_V1 = """
-- Creators Table: Master catalog of discovered creators
CREATE TABLE IF NOT EXISTS creators (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    platform_id TEXT NOT NULL,
    handle TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    follower_count INTEGER,
    country TEXT,
    language TEXT,
    description TEXT DEFAULT '',
    email TEXT,
    email_status TEXT NOT NULL DEFAULT 'UNAVAILABLE',
    email_source TEXT,
    social_links_json TEXT DEFAULT '[]',
    outreach_status TEXT NOT NULL DEFAULT 'DISCOVERED',
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(platform, platform_id)
);

CREATE INDEX IF NOT EXISTS idx_creators_platform_id ON creators(platform, platform_id);
CREATE INDEX IF NOT EXISTS idx_creators_outreach_status ON creators(outreach_status);

-- Evaluations Table: Deterministic evaluation and scoring results
CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL,
    views_based_er REAL,
    subscriber_based_er REAL,
    sample_video_count INTEGER DEFAULT 0,
    classification TEXT NOT NULL, -- 'PASS', 'REVIEW', 'FAIL'
    niche_relevance_score REAL NOT NULL,
    follower_count_fit INTEGER NOT NULL, -- 0 or 1
    engagement_fit INTEGER NOT NULL, -- 0 or 1
    rejection_reasons_json TEXT DEFAULT '[]',
    evidence_summary TEXT DEFAULT '',
    evaluated_at TEXT NOT NULL,
    FOREIGN KEY(creator_id) REFERENCES creators(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_evaluations_creator_id ON evaluations(creator_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_classification ON evaluations(classification);

-- Content Intelligence Table: Extracted themes, style, and anchor content
CREATE TABLE IF NOT EXISTS content_intelligence (
    id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL UNIQUE,
    dominant_themes_json TEXT DEFAULT '[]',
    recurring_subjects_json TEXT DEFAULT '[]',
    communication_style TEXT NOT NULL,
    brand_alignment_score REAL NOT NULL DEFAULT 0.0,
    brand_safety_flag INTEGER NOT NULL DEFAULT 0,
    anchor_content_json TEXT DEFAULT '{}',
    analyzed_at TEXT NOT NULL,
    FOREIGN KEY(creator_id) REFERENCES creators(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_content_intel_creator_id ON content_intelligence(creator_id);

-- Campaigns Table: Brand collaboration campaigns
CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    brand_name TEXT NOT NULL,
    brand_description TEXT NOT NULL,
    product_category TEXT NOT NULL,
    target_niche TEXT NOT NULL,
    target_country TEXT NOT NULL,
    budget_tier TEXT NOT NULL,
    collaboration_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Outreach Messages Table: Personalized drafts and send history
CREATE TABLE IF NOT EXISTS outreach_messages (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    recipient_name TEXT NOT NULL,
    recipient_email TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    personalized_hook TEXT NOT NULL,
    anchor_title TEXT NOT NULL,
    anchor_url TEXT NOT NULL,
    approval_status TEXT NOT NULL DEFAULT 'PENDING', -- 'PENDING', 'APPROVED', 'REJECTED'
    reviewed_by TEXT,
    reviewed_at TEXT,
    review_notes TEXT,
    delivery_status TEXT NOT NULL DEFAULT 'DRAFT', -- 'DRAFT', 'SENT', 'FAILED'
    sent_at TEXT,
    follow_up_count INTEGER NOT NULL DEFAULT 0,
    last_contact_at TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(campaign_id) REFERENCES campaigns(id) ON DELETE CASCADE,
    FOREIGN KEY(creator_id) REFERENCES creators(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_outreach_campaign_creator ON outreach_messages(campaign_id, creator_id);
CREATE INDEX IF NOT EXISTS idx_outreach_approval_status ON outreach_messages(approval_status);

-- Execution Logs Table: Trace history of agent execution steps
CREATE TABLE IF NOT EXISTS execution_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    step_id TEXT NOT NULL,
    campaign_id TEXT,
    agent_name TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL,
    input_summary TEXT,
    output_summary TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_logs_agent_name ON execution_logs(agent_name);

-- Reviewer Feedback Table: Per-brand rejection reasons and decline events (capped at 500)
CREATE TABLE IF NOT EXISTS reviewer_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_key TEXT NOT NULL,
    brand_name TEXT NOT NULL,
    draft_id TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    campaign_id TEXT DEFAULT '',
    event_kind TEXT NOT NULL DEFAULT 'reviewer_rejection',
    reason TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reviewer_feedback_brand_kind ON reviewer_feedback(brand_key, event_kind);
"""


def init_database(db_conn: DatabaseConnection) -> None:
    """Execute schema initialization and migrations."""
    logger.info(f"Initializing database at: {db_conn.db_path}")
    with db_conn.session() as conn:
        conn.executescript(SCHEMA_V1)
        creator_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(creators)").fetchall()
        }
        if "email_source" not in creator_cols:
            conn.execute("ALTER TABLE creators ADD COLUMN email_source TEXT")
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(execution_logs)").fetchall()
        }
        if "campaign_id" not in existing_cols:
            conn.execute("ALTER TABLE execution_logs ADD COLUMN campaign_id TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_logs_campaign_id ON execution_logs(campaign_id)")
        conn.execute(
            "UPDATE creators SET email_status = 'FOUND_PUBLIC' WHERE email_status = 'VERIFIED'"
        )
    logger.info("Database schema initialized successfully.")
