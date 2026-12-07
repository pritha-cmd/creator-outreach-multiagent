"""Agent 6: Approval and Outreach Agent (Stage 6 of 7 workflow stages; 6 specialized agents total).

Enforces strict human-in-the-loop authorization gates before any outreach dispatch.
Rejects unapproved messages, tracks approval lifecycles, flags missing emails for manual DM,
and dispatches approved messages via configured sender (default: MockSender).
"""

import inspect
import time
from typing import Any, Optional

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    PersonalizedOutreachDraft,
)
from outreach.memory import ContactMemory, get_contact_memory
from outreach.senders import GravityGmailSender, SendResult, UnauthorizedOutreachError, get_sender_for_mode
from tools.email_sender import EmailSender
from utils.config import get_config
from utils.logging import ExecutionStep, logger
from utils.reporting import redact_email
from utils.security import redact_emails_and_secrets


class OutreachBatchItem(BaseModel):
    """Status record of a single outreach item in a batch."""

    draft_id: str
    creator_id: str
    creator_name: str
    recipient_email: Optional[str] = None
    subject: str
    approval_status: ApprovalStatus
    delivery_status: str  # "PENDING_APPROVAL", "SENT", "TEST_SENT", "SIMULATED_SENT", "REJECTED", "MANUAL_DM_REQUIRED", "FAILED", "NOT_APPROVED_AT_GATEWAY", "APPROVAL_TIMEOUT", "BLOCKED_UNAUTHORIZED", "SKIPPED_DUPLICATE"
    delivery_note: str = ""
    draft_saved: bool = False
    gateway_result_excerpt: Optional[str] = None


class OutreachInput(BaseModel):
    """Input contract for the Approval and Outreach Agent."""

    campaign_id: str
    drafts: list[PersonalizedOutreachDraft]
    creators: list[Creator] = Field(default_factory=list)
    approval_actions: Optional[list[ApprovalRecord]] = None
    test_recipient_email: Optional[str] = None
    data_source: Optional[str] = None
    allow_real_outreach: Optional[str] = None


class OutreachOutput(BaseModel):
    """Structured report produced by the Approval and Outreach Agent."""

    batches: list[OutreachBatchItem] = Field(default_factory=list)
    sent_count: int = 0
    simulated_sent_count: int = 0
    test_sent_count: int = 0
    gateway_not_approved: int = 0
    drafts_saved_in_gmail: int = 0
    failed_count: int = 0
    pending_count: int = 0
    rejected_count: int = 0
    manual_dm_count: int = 0
    blocked_fixture_count: int = 0
    blocked_real_send_count: int = 0
    unauthorized_attempts_blocked: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None


def _normalize_send_result(raw_res: Any) -> tuple[str, str, str]:
    """Normalize async SendResult or legacy dict into (delivery_status, note, mode)."""
    if isinstance(raw_res, SendResult):
        status = (raw_res.status or "").strip().upper() or "FAILED"
        mode = str(raw_res.detail.get("mode", "mock"))
        return status, raw_res.message, mode

    if isinstance(raw_res, dict):
        raw_status = raw_res.get("status") or raw_res.get("delivery_status")
        if not raw_status:
            return "FAILED", "Malformed or empty response from email sender", "unknown"
        status = str(raw_status).strip().upper()
        detail = raw_res.get("detail") if isinstance(raw_res.get("detail"), dict) else {}
        mode = str(raw_res.get("mode") or detail.get("mode") or "mock")
        note = str(raw_res.get("error") or raw_res.get("message") or raw_res.get("note") or "")
        return status, note, mode

    return "FAILED", "Malformed or empty response from email sender", "unknown"


class ApprovalAndOutreachAgent:
    """Manages the human-in-the-loop outreach pipeline with strict safety gates."""

    def __init__(
        self,
        email_sender: Any = None,
        repository: Optional[CreatorRepository] = None,
        contact_memory: Optional[ContactMemory] = None,
    ):
        self._explicit_sender = email_sender
        self.repo = repository or CreatorRepository()
        self._explicit_memory = contact_memory

    @property
    def email_sender(self) -> Any:
        return self._explicit_sender if self._explicit_sender is not None else get_sender_for_mode()

    @property
    def contact_memory(self) -> ContactMemory:
        return self._explicit_memory if self._explicit_memory is not None else get_contact_memory(self.repo)

    async def _dispatch_via_sender(
        self,
        sender: Any,
        recipient_email: str,
        subject: str,
        body: str,
        approval_status: ApprovalStatus,
    ) -> Any:
        """Call async .send() when available, falling back to sync .send_email() for legacy stubs."""
        send_fn = getattr(sender, "send", None)
        if send_fn is not None and inspect.iscoroutinefunction(send_fn):
            return await send_fn(
                recipient_email=recipient_email,
                subject=subject,
                body=body,
                approval_status=approval_status,
            )
        return sender.send_email(
            recipient_email=recipient_email,
            subject=subject,
            body=body,
            approval_status=approval_status,
            mode_override=None,
        )

    async def run(self, input_data: OutreachInput) -> OutreachOutput:
        """Processes outreach drafts, applies approvals, and dispatches approved communications.

        Note: Never wraps the outreach loop in a broad `except Exception` so Gravity
        approval pauses (GraphBubbleUp) propagate cleanly to the LangGraph runtime.
        """
        start_time = time.perf_counter()
        drafts = input_data.drafts
        campaign_id = input_data.campaign_id
        creators_by_id = {c.id: c for c in input_data.creators}
        sender = self.email_sender
        memory = self.contact_memory

        logger.info(
            f"[OutreachAgent] Processing {len(drafts)} drafts for campaign '{campaign_id}' "
            f"(Approvals provided: {len(input_data.approval_actions or [])})"
        )

        approvals_map: dict[str, ApprovalRecord] = {}
        if input_data.approval_actions:
            for rec in input_data.approval_actions:
                approvals_map[rec.draft_id] = rec

        batch_items: list[OutreachBatchItem] = []
        sent_count = 0
        simulated_sent_count = 0
        test_sent_count = 0
        gateway_not_approved = 0
        drafts_saved_in_gmail = 0
        failed_count = 0
        pending_count = 0
        rejected_count = 0
        manual_dm_count = 0
        blocked_fixture_count = 0
        blocked_real_send_count = 0
        unauthorized_blocked = 0

        raw_test_recipient = (input_data.test_recipient_email or "").strip() or None
        is_gravity_sender = isinstance(sender, GravityGmailSender)
        is_test_recipient_mode = bool(raw_test_recipient and is_gravity_sender)
        allow_real_flag = (input_data.allow_real_outreach or "no").strip()

        for draft in drafts:
            # 1. Stage draft in SQLite if not already recorded
            self.repo.save_outreach_draft(campaign_id, draft)

            creator = creators_by_id.get(draft.creator_id)
            creator_name = draft.recipient_name or (creator.title if creator else "Creator")

            # 2. Determine approval status
            approval_rec = approvals_map.get(draft.draft_id)
            current_approval = ApprovalStatus.PENDING
            reviewed_by = "Human Reviewer"
            notes = None

            if approval_rec:
                current_approval = approval_rec.status
                reviewed_by = approval_rec.reviewed_by or reviewed_by
                notes = approval_rec.feedback_or_edits
                self.repo.update_outreach_approval(
                    message_id=draft.draft_id,
                    status=current_approval,
                    reviewed_by=reviewed_by,
                    notes=notes,
                )

            # 3. Handle by approval status (REJECTED & PENDING never touch sender)
            if current_approval == ApprovalStatus.REJECTED:
                rejected_count += 1
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="REJECTED",
                    error_message="Rejected by human reviewer",
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=draft.recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.REJECTED,
                        delivery_status="REJECTED",
                        delivery_note=f"Rejected by {reviewed_by}: {notes or 'No reason provided'}",
                    )
                )
                continue

            if current_approval == ApprovalStatus.PENDING:
                pending_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=draft.recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.PENDING,
                        delivery_status="PENDING_APPROVAL",
                        delivery_note="Draft staged and awaiting explicit human approval.",
                    )
                )
                continue

            # 4. Approved — check recipient email availability
            recipient_email = draft.recipient_email
            if not recipient_email and creator:
                recipient_email = creator.email

            if not is_test_recipient_mode and (not recipient_email or "@" not in recipient_email):
                manual_dm_count += 1
                note = "No public email available. Creator queued for manual direct message via social links."
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="MANUAL_DM_REQUIRED",
                    error_message="No public email address found",
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=None,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="MANUAL_DM_REQUIRED",
                        delivery_note=note,
                    )
                )
                continue

            # 4a. Live-send lock: refuse gravity + LIVE_API sends unless test_recipient_email redirects or allow_real_outreach == "yes-send-to-creators"
            effective_source = (
                input_data.data_source
                or (getattr(creator, "data_source", None) if creator else None)
                or ""
            ).strip().upper()
            if (
                is_gravity_sender
                and (not is_test_recipient_mode)
                and effective_source == "LIVE_API"
                and allow_real_flag != "yes-send-to-creators"
            ):
                blocked_real_send_count += 1
                note = (
                    "Blocked by live-send lock: set allow_real_outreach='yes-send-to-creators' "
                    "or provide test_recipient_email before sending live creator emails."
                )
                logger.warning(f"[OutreachAgent] {note}")
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="BLOCKED_REAL_SEND_NOT_ENABLED",
                    error_message=note,
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=draft.recipient_email or (creator.email if creator else None),
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="BLOCKED_REAL_SEND_NOT_ENABLED",
                        delivery_note=note,
                    )
                )
                continue

            # 4b. Hard guard: never send FIXTURE_DATA or .invalid emails through Gravity Gmail gateway (unless test_recipient_email redirects it)
            is_fixture_target = (
                (creator is not None and getattr(creator, "data_source", "") == "FIXTURE_DATA")
                or (recipient_email is not None and recipient_email.lower().endswith(".invalid"))
            )
            if is_gravity_sender and is_fixture_target and not is_test_recipient_mode:
                blocked_fixture_count += 1
                note = (
                    f"Blocked in gravity delivery mode: creator {creator_name} is FIXTURE_DATA "
                    f"(recipient={recipient_email})."
                )
                logger.warning(f"[OutreachAgent] {note}")
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="BLOCKED_FIXTURE_DATA",
                    error_message=note,
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="BLOCKED_FIXTURE_DATA",
                        delivery_note=note,
                    )
                )
                continue

            # 5. Idempotency check on resume for this exact draft_id
            prior_delivery = self.repo.get_draft_delivery_status(draft.draft_id)
            if prior_delivery in ("SENT", "SIMULATED_SENT", "TEST_SENT"):
                if prior_delivery == "SENT":
                    sent_count += 1
                elif prior_delivery == "TEST_SENT":
                    test_sent_count += 1
                else:
                    simulated_sent_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=raw_test_recipient if prior_delivery == "TEST_SENT" else recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status=prior_delivery,
                        delivery_note="Already recorded previously (idempotent resume skip; no duplicate send).",
                    )
                )
                continue

            # 6. Duplicate prevention across campaigns via ContactMemory / SQLite (skipped in test_recipient mode)
            platform = creator.platform.value if creator else "youtube"
            platform_id = creator.platform_id if creator else draft.creator_id
            if (not is_test_recipient_mode) and memory.is_contacted(platform, platform_id):
                note = f"Duplicate prevention: Creator {creator_name} was already contacted."
                logger.info(f"[OutreachAgent] {note}")
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="SKIPPED_DUPLICATE",
                        delivery_note=note,
                    )
                )
                continue

            # 7. Dispatch approved email (narrow try/except; GraphBubbleUp always re-raised first)
            redacted_orig = redact_email(recipient_email)
            ds_label = (
                "FIXTURE DATA"
                if (
                    (creator is not None and str(getattr(creator, "data_source", "")).upper() == "FIXTURE_DATA")
                    or (recipient_email is not None and recipient_email.lower().endswith(".invalid"))
                    or (input_data.data_source and "FIXTURE" in str(input_data.data_source).upper())
                )
                else "LIVE DATA"
            )
            dispatch_recipient = raw_test_recipient if is_test_recipient_mode else recipient_email
            dispatch_subject = (
                f"[TEST - would go to {redacted_orig}] {draft.subject_line}"
                if is_test_recipient_mode
                else draft.subject_line
            )
            dispatch_body = (
                (
                    f"[TEST MODE | Source: {ds_label}] This is a test outreach email routed only to {raw_test_recipient}. "
                    f"No creator was contacted (original intended recipient: {redacted_orig}).\n\n---\n\n"
                    f"{draft.pitch_body}"
                )
                if is_test_recipient_mode
                else draft.pitch_body
            )
            delivery_status = "FAILED"
            err_msg: Optional[str] = None
            mode_label = "mock"
            draft_saved = False
            gateway_excerpt: Optional[str] = None
            try:
                res = await self._dispatch_via_sender(
                    sender=sender,
                    recipient_email=dispatch_recipient,
                    subject=dispatch_subject,
                    body=dispatch_body,
                    approval_status=ApprovalStatus.APPROVED,
                )
            except GraphBubbleUp:
                raise
            except UnauthorizedOutreachError as unauth_err:
                unauthorized_blocked += 1
                err_msg = str(unauth_err)
                logger.critical(f"[OutreachAgent] Blocked unauthorized send for {draft.draft_id}: {err_msg}")
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="BLOCKED_UNAUTHORIZED",
                    error_message=err_msg,
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=dispatch_recipient,
                        subject=dispatch_subject,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="BLOCKED_UNAUTHORIZED",
                        delivery_note=err_msg,
                    )
                )
                continue
            except Exception as send_exc:
                err_msg = str(send_exc) or send_exc.__class__.__name__
                gateway_excerpt = redact_emails_and_secrets(err_msg, max_len=500)
                logger.error(f"[OutreachAgent] Sender raised exception for {draft.draft_id}: {err_msg}")
            else:
                delivery_status, parsed_note, mode_label = _normalize_send_result(res)
                detail_dict = (
                    res.detail
                    if isinstance(res, SendResult)
                    else (res.get("detail", {}) if isinstance(res, dict) and isinstance(res.get("detail"), dict) else {})
                )
                draft_saved = bool(detail_dict.get("draft_created"))
                raw_excerpt = detail_dict.get("gateway_result_excerpt")
                if raw_excerpt:
                    gateway_excerpt = redact_emails_and_secrets(str(raw_excerpt), max_len=500)
                elif parsed_note and mode_label == "gravity":
                    gateway_excerpt = redact_emails_and_secrets(parsed_note, max_len=500)
                if delivery_status != "SENT":
                    err_msg = parsed_note or f"Delivery failed with status '{delivery_status}'"

            if delivery_status == "SENT" and is_test_recipient_mode:
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="TEST_SENT",
                )
                test_sent_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=raw_test_recipient,
                        subject=dispatch_subject,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="TEST_SENT",
                        delivery_note=f"Test email delivered to {raw_test_recipient} (intended: {redacted_orig}); no creator contacted.",
                        gateway_result_excerpt=gateway_excerpt,
                    )
                )
            elif delivery_status == "SENT":
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="SENT",
                )
                memory.mark_contacted(
                    platform,
                    platform_id,
                    {"campaign_id": campaign_id, "draft_id": draft.draft_id, "email": recipient_email},
                )
                sent_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="SENT",
                        delivery_note=f"Delivered via {mode_label} mode.",
                        gateway_result_excerpt=gateway_excerpt,
                    )
                )
            elif delivery_status == "SIMULATED_SENT":
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status="SIMULATED_SENT",
                )
                simulated_sent_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=recipient_email,
                        subject=draft.subject_line,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status="SIMULATED_SENT",
                        delivery_note="SIMULATED, no email left this machine.",
                        gateway_result_excerpt=gateway_excerpt,
                    )
                )
            elif delivery_status in ("APPROVAL_REJECTED", "APPROVAL_TIMEOUT", "NOT_APPROVED_AT_GATEWAY"):
                mapped_status = (
                    "APPROVAL_TIMEOUT"
                    if delivery_status == "APPROVAL_TIMEOUT"
                    else "NOT_APPROVED_AT_GATEWAY"
                )
                gateway_not_approved += 1
                note_text = err_msg or mapped_status
                if draft_saved:
                    drafts_saved_in_gmail += 1
                    note_text = f"{note_text} — draft saved in Gmail"
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status=mapped_status,
                    error_message=note_text,
                )
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=dispatch_recipient,
                        subject=dispatch_subject,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status=mapped_status,
                        delivery_note=note_text,
                        draft_saved=draft_saved,
                        gateway_result_excerpt=gateway_excerpt,
                    )
                )
            else:
                err_msg = err_msg or f"Delivery failed with status '{delivery_status}'"
                self.repo.record_email_sent(
                    message_id=draft.draft_id,
                    delivery_status=delivery_status,
                    error_message=err_msg,
                )
                failed_count += 1
                batch_items.append(
                    OutreachBatchItem(
                        draft_id=draft.draft_id,
                        creator_id=draft.creator_id,
                        creator_name=creator_name,
                        recipient_email=dispatch_recipient,
                        subject=dispatch_subject,
                        approval_status=ApprovalStatus.APPROVED,
                        delivery_status=delivery_status,
                        delivery_note=err_msg,
                        gateway_result_excerpt=gateway_excerpt,
                    )
                )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        self.repo.log_execution_step(
            ExecutionStep(
                step_id="outreach_dispatch_step",
                campaign_id=campaign_id,
                agent_name="ApprovalAndOutreachAgent",
                action="process_outreach_batch",
                status="COMPLETED",
                duration_ms=elapsed_ms,
                input_summary=f"drafts={len(drafts)}, campaign='{campaign_id}'",
                output_summary=(
                    f"sent={sent_count}, test_sent={test_sent_count}, simulated_sent={simulated_sent_count}, "
                    f"gateway_not_approved={gateway_not_approved}, drafts_saved_in_gmail={drafts_saved_in_gmail}, "
                    f"failed={failed_count}, pending={pending_count}, rejected={rejected_count}, "
                    f"manual_dm={manual_dm_count}, blocked_fixture={blocked_fixture_count}, "
                    f"blocked_real_send={blocked_real_send_count}, "
                    f"blocked_unauthorized={unauthorized_blocked}"
                ),
            )
        )

        return OutreachOutput(
            batches=batch_items,
            sent_count=sent_count,
            simulated_sent_count=simulated_sent_count,
            test_sent_count=test_sent_count,
            gateway_not_approved=gateway_not_approved,
            drafts_saved_in_gmail=drafts_saved_in_gmail,
            failed_count=failed_count,
            pending_count=pending_count,
            rejected_count=rejected_count,
            manual_dm_count=manual_dm_count,
            blocked_fixture_count=blocked_fixture_count,
            blocked_real_send_count=blocked_real_send_count,
            unauthorized_attempts_blocked=unauthorized_blocked,
            execution_time_ms=elapsed_ms,
        )

    def attempt_unauthorized_send(self, draft: PersonalizedOutreachDraft) -> None:
        """Explicitly tests that sending an unapproved email raises UnauthorizedOutreachError."""
        logger.info(f"[OutreachAgent] Testing unauthorized send prevention on draft {draft.draft_id}")
        EmailSender().send_email(
            recipient_email=draft.recipient_email or "test@example.org",
            subject=draft.subject_line,
            body=draft.pitch_body,
            approval_status=ApprovalStatus.PENDING,
        )
