"""Email outreach sender abstractions (MockSender and GravityGmailSender)."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional, Protocol

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, Field

from models.schemas import ApprovalStatus
from utils.config import get_config
from utils.logging import logger
from utils.security import redact_emails_and_secrets

try:
    import gravity  # preinstalled on hosted Gravity platform; not on PyPI
except ImportError:
    gravity = None


class UnauthorizedOutreachError(Exception):
    """Raised when an outreach message is dispatched without explicit human approval."""


class SendResult(BaseModel):
    """Typed delivery outcome returned by all email senders."""

    status: str  # "SENT", "FAILED", "APPROVAL_REJECTED", "APPROVAL_TIMEOUT"
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class BaseEmailSender(Protocol):
    """Common async sender interface."""

    async def send(
        self,
        recipient_email: str,
        subject: str,
        body: str,
        approval_status: ApprovalStatus,
    ) -> SendResult:
        ...


async def load_tools() -> dict[str, Any]:
    """Load Gravity tools via gravity.tools() when hosted, or MCP client locally."""
    if gravity is not None:
        return {t.name: t for t in await gravity.tools()}

    from langchain_mcp_adapters.client import MultiServerMCPClient

    token = os.environ["GRAVITY_RUN_TOKEN"]
    client = MultiServerMCPClient(
        {
            "gravity": {
                "transport": "streamable_http",
                "url": os.environ["GRAVITY_GATEWAY_URL"],
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    )
    return {t.name: t for t in await client.get_tools()}


def payload(raw: Any) -> Any:
    """Parse a Gravity tool result as data; raise RuntimeError on plain-text or explicit error."""
    if isinstance(raw, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise RuntimeError("Empty tool response")
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError:
            raise RuntimeError(stripped[:300]) from None
    if isinstance(raw, dict) and raw.get("successful") is False:
        raise RuntimeError(str(raw.get("error") or "Tool call reported failure")[:300])
    return raw.get("data", raw) if isinstance(raw, dict) else raw


def _flatten_tool_text(raw: Any) -> str:
    """Convert raw gateway tool output to searchable text without throwing."""
    if raw is None:
        return ""
    if isinstance(raw, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    if isinstance(raw, str):
        return raw
    return json.dumps(raw, default=str)


_MESSAGE_ID_KEYS = ("id", "message_id", "messageId", "threadId", "thread_id")


def _is_clear_send_success(raw_parsed: Any, data: Any) -> bool:
    """Conservative success predicate: SENT only when output confirms delivery WITH a Gmail message ID."""
    if isinstance(raw_parsed, dict):
        if raw_parsed.get("successful") is False or raw_parsed.get("ok") is False:
            return False
        if raw_parsed.get("error"):
            return False

    if isinstance(data, dict):
        if data.get("error"):
            return False
        if any(bool(data.get(k)) for k in _MESSAGE_ID_KEYS):
            return True

    if isinstance(raw_parsed, dict) and any(bool(raw_parsed.get(k)) for k in _MESSAGE_ID_KEYS):
        return True

    return False


def parse_gmail_send_result(raw: Any) -> tuple[str, str, dict[str, Any]]:
    """Parse raw `gmail_send` MCP/gateway response text or JSON into `(status, message, detail)`.

    Recognizes and maps gateway outputs as follows (matches `tests/fixtures/gmail_send_results.json`):
    - **Approval gate outcomes (`APPROVAL_REJECTED` / `APPROVAL_TIMEOUT`)**: Plain text or
      MCP content blocks (`[{"type": "text", "text": "..."}]`) containing `APPROVAL_REJECTED`
      or `APPROVAL_TIMEOUT` return that exact status so the caller can fall back to `gmail_draft`.
    - **Empty / null payloads**: `None`, empty/whitespace strings, or empty containers return
      `("FAILED", "Empty response from gmail_send tool.", {})`.
    - **Error / ambiguous payloads**: Plain-text gateway errors (e.g. `NEEDS_RECONNECT`), JSON
      with `successful: false` or `error`, or JSON lacking an explicit delivery signal return
      `("FAILED", ..., {"raw": ...} | {"data": ...})`.
    - **Confirmed delivery (`SENT`)**: Valid JSON (string, dict, or MCP text block JSON) that
      passes `_is_clear_send_success()` (e.g. `successful: true` with non-empty `data`, or
      `data.id`/`threadId`/`messageId`, or explicit `status` in `{"sent", "delivered"}`) returns
      `("SENT", "Email delivered via Gravity Gmail gateway.", {"data": data})`.
    """
    text = _flatten_tool_text(raw)
    if "APPROVAL_REJECTED" in text or "APPROVAL_TIMEOUT" in text:
        refusal_status = "APPROVAL_REJECTED" if "APPROVAL_REJECTED" in text else "APPROVAL_TIMEOUT"
        return refusal_status, f"{refusal_status}: {text[:240]}", {"raw": text[:300]}

    if raw is None or text.strip() == "":
        return "FAILED", "Empty response from gmail_send tool.", {}

    try:
        parsed_raw: Any = raw
        if isinstance(raw, list):
            parsed_raw = text
        if isinstance(parsed_raw, str):
            parsed_raw = json.loads(parsed_raw.strip())
        data = payload(raw)
    except Exception as parse_exc:
        return (
            "FAILED",
            f"Ambiguous or error response from gmail_send: {parse_exc}",
            {"raw": text[:300]},
        )

    if not _is_clear_send_success(parsed_raw, data):
        return (
            "FAILED",
            "Ambiguous gmail_send response without explicit delivery confirmation.",
            {"data": data},
        )

    return "SENT", "Email delivered via Gravity Gmail gateway.", {"data": data}


def _enforce_send_preconditions(recipient_email: str, approval_status: ApprovalStatus) -> None:
    if approval_status != ApprovalStatus.APPROVED:
        err_msg = (
            f"SECURITY VIOLATION: Cannot dispatch email to '{recipient_email}'. "
            f"Current status is '{approval_status.value}'. Explicit human approval is required."
        )
        logger.critical(err_msg)
        raise UnauthorizedOutreachError(err_msg)

    if not recipient_email or "@" not in recipient_email:
        raise ValueError(f"Invalid or missing recipient email address: '{recipient_email}'")


class MockSender:
    """Default safe sender that simulates delivery locally with no network calls."""

    async def send(
        self,
        recipient_email: str,
        subject: str,
        body: str,
        approval_status: ApprovalStatus,
    ) -> SendResult:
        _enforce_send_preconditions(recipient_email, approval_status)
        now_str = datetime.now(timezone.utc).isoformat()
        logger.info(
            f"[MOCK_OUTREACH] SIMULATED delivery to {recipient_email} | Subject: '{subject}'"
        )
        return SendResult(
            status="SIMULATED_SENT",
            message="SIMULATED, no email left this machine.",
            detail={
                "mode": "mock",
                "recipient": recipient_email,
                "subject": subject,
                "timestamp": now_str,
            },
        )


class GravityGmailSender:
    """Dispatches approved outreach via Gravity's gated Gmail tool with draft fallback."""

    def __init__(self, tools_loader: Optional[Callable[[], Awaitable[dict[str, Any]]]] = None):
        self._tools_loader = tools_loader or load_tools

    async def send(
        self,
        recipient_email: str,
        subject: str,
        body: str,
        approval_status: ApprovalStatus,
    ) -> SendResult:
        _enforce_send_preconditions(recipient_email, approval_status)
        now_str = datetime.now(timezone.utc).isoformat()
        message = {
            "recipient_email": recipient_email,
            "subject": subject,
            "body": body,
        }

        try:
            tools = await self._tools_loader()
            send_tool = tools.get("gmail_send")
            if send_tool is None:
                return SendResult(
                    status="FAILED",
                    message="Declared tool 'gmail_send' not available from tool loader.",
                    detail={"mode": "gravity", "recipient": recipient_email, "timestamp": now_str},
                )

            raw = await send_tool.ainvoke(message)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.error(f"[GRAVITY_OUTREACH_FAILED] Tool invocation error for {recipient_email}: {exc}")
            excerpt = redact_emails_and_secrets(str(exc) or exc.__class__.__name__, max_len=500)
            return SendResult(
                status="FAILED",
                message=str(exc) or exc.__class__.__name__,
                detail={
                    "mode": "gravity",
                    "recipient": recipient_email,
                    "gateway_result_excerpt": excerpt,
                    "timestamp": now_str,
                },
            )

        raw_send_text = _flatten_tool_text(raw)
        status, msg, parsed_detail = parse_gmail_send_result(raw)
        if status in ("APPROVAL_REJECTED", "APPROVAL_TIMEOUT"):
            draft_created = False
            draft_detail: Any = None
            raw_draft_text = ""
            draft_tool = tools.get("gmail_draft")
            if draft_tool is not None:
                try:
                    draft_raw = await draft_tool.ainvoke(message)
                    raw_draft_text = _flatten_tool_text(draft_raw)
                    draft_detail = payload(draft_raw)
                    draft_created = True
                except GraphBubbleUp:
                    raise
                except Exception as draft_exc:
                    raw_draft_text = str(draft_exc) or draft_exc.__class__.__name__
                    draft_detail = f"Draft fallback failed: {draft_exc}"
                    logger.warning(f"[GRAVITY_OUTREACH] {draft_detail}")

            combined_raw = (
                f"gmail.send: {raw_send_text} | gmail.draft: {raw_draft_text}"
                if raw_draft_text
                else f"gmail.send: {raw_send_text}"
            )
            excerpt = redact_emails_and_secrets(combined_raw, max_len=500)
            return SendResult(
                status=status,
                message=msg,
                detail={
                    "mode": "gravity",
                    "recipient": recipient_email,
                    "draft_created": draft_created,
                    "draft_detail": draft_detail,
                    "gateway_result_excerpt": excerpt,
                    "timestamp": now_str,
                },
            )

        excerpt = redact_emails_and_secrets(raw_send_text or msg, max_len=500)
        if status != "SENT":
            detail_out: dict[str, Any] = {
                "mode": "gravity",
                "recipient": recipient_email,
                "gateway_result_excerpt": excerpt,
                "timestamp": now_str,
            }
            detail_out.update(parsed_detail)
            return SendResult(status="FAILED", message=msg, detail=detail_out)

        logger.info(f"[GRAVITY_OUTREACH] Confirmed Gmail delivery to {recipient_email}")
        return SendResult(
            status="SENT",
            message=msg,
            detail={
                "mode": "gravity",
                "recipient": recipient_email,
                "data": parsed_detail.get("data"),
                "gateway_result_excerpt": excerpt,
                "timestamp": now_str,
            },
        )


def get_sender_for_mode(mode: Optional[str] = None) -> BaseEmailSender:
    """Return the configured sender; defaults to MockSender unless 'gravity' is explicitly configured."""
    resolved = (mode or get_config().outreach_email_mode or "mock").lower()
    if resolved == "gravity":
        return GravityGmailSender()
    return MockSender()
