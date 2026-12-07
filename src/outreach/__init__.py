"""Outreach transport senders and persistent memory abstractions."""

from outreach.memory import (
    ContactMemory,
    GravityContactMemory,
    SqliteContactMemory,
    get_contact_memory,
)
from outreach.senders import (
    BaseEmailSender,
    GravityGmailSender,
    MockSender,
    SendResult,
    UnauthorizedOutreachError,
    get_sender_for_mode,
    load_tools,
    payload,
)

__all__ = [
    "BaseEmailSender",
    "ContactMemory",
    "GravityContactMemory",
    "GravityGmailSender",
    "MockSender",
    "SendResult",
    "SqliteContactMemory",
    "UnauthorizedOutreachError",
    "get_contact_memory",
    "get_sender_for_mode",
    "load_tools",
    "payload",
]
