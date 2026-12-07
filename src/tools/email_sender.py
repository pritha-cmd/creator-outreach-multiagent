"""Human-gated email outreach dispatcher wrapper.

Strictly rejects any attempt to dispatch unapproved outreach messages.
Delegates delivery to MockSender or GravityGmailSender; custom SMTP code has been removed.
"""

from datetime import datetime, timezone
from typing import Any, Optional

from models.schemas import ApprovalStatus
from outreach.senders import UnauthorizedOutreachError
from utils.config import get_config
from utils.logging import logger


class EmailSender:
    """Synchronous mock-safe outreach helper retained for unit compatibility."""

    def __init__(self, config=None):
        self._explicit_config = config

    @property
    def config(self):
        return self._explicit_config or get_config()

    def send_email(
        self,
        recipient_email: str,
        subject: str,
        body: str,
        approval_status: ApprovalStatus,
        mode_override: Optional[str] = None,
    ) -> dict[str, Any]:
        """Dispatches an email in safe mock mode iff approval_status == APPROVED."""
        if approval_status != ApprovalStatus.APPROVED:
            err_msg = (
                f"SECURITY VIOLATION: Cannot dispatch email to '{recipient_email}'. "
                f"Current status is '{approval_status.value}'. Explicit human approval is required."
            )
            logger.critical(err_msg)
            raise UnauthorizedOutreachError(err_msg)

        if not recipient_email or "@" not in recipient_email:
            raise ValueError(f"Invalid or missing recipient email address: '{recipient_email}'")

        mode = (mode_override or self.config.outreach_email_mode or "mock").lower()
        now_str = datetime.now(timezone.utc).isoformat()

        if mode == "mock":
            logger.info(
                f"[MOCK_OUTREACH] SIMULATED delivery to {recipient_email} | Subject: '{subject}'"
            )
            return {
                "delivery_status": "SIMULATED_SENT",
                "mode": "mock",
                "recipient": recipient_email,
                "subject": subject,
                "timestamp": now_str,
                "note": "SIMULATED, no email left this machine.",
            }

        return {
            "delivery_status": "FAILED",
            "mode": mode,
            "recipient": recipient_email,
            "error": "Live delivery must use async GravityGmailSender via ApprovalAndOutreachAgent.",
            "timestamp": now_str,
        }
