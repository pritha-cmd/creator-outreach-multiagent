"""Secret and URL redaction helpers to prevent credential leakage in logs, DB, and reports."""

import os
import re
from typing import Iterable

_QUERY_KEY_RE = re.compile(r"([?&]key=)[^&\s'\"<>]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.IGNORECASE)
_PREFIX_KEY_RE = re.compile(r"\b(?:sk-|AIza|grv_|ya29\.|xox[baprs]-|FAKE-KEY-|tok_)[A-Za-z0-9._\-]+")
_KV_TOKEN_RE = re.compile(r"((?:access_token|refresh_token|token|secret)\s*[:=]\s*['\"]?)([A-Za-z0-9._\-]{8,})", re.IGNORECASE)
_EMAIL_IN_TEXT_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+\.[A-Za-z]{2,10})\b")
_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)

_ENV_SECRET_NAMES = (
    "YOUTUBE_API_KEY",
    "GRAVITY_RUN_TOKEN",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "INSTAGRAM_SESSION_ID",
)


def mask_secrets(
    text: str,
    extra_secrets: Iterable[str] = (),
    mask_urls: bool = False,
) -> str:
    """Redact API keys, query ?key= parameters, Bearer tokens, and optional URLs."""
    if not text:
        return ""
    masked = _QUERY_KEY_RE.sub(r"\1[REDACTED_KEY]", str(text))
    masked = _BEARER_RE.sub("Bearer [MASKED]", masked)
    masked = _PREFIX_KEY_RE.sub("[MASKED]", masked)
    masked = _KV_TOKEN_RE.sub(r"\1[MASKED]", masked)

    for env_name in _ENV_SECRET_NAMES:
        val = os.getenv(env_name)
        if val and len(val) >= 6 and val in masked:
            masked = masked.replace(val, "[MASKED]")

    for secret in extra_secrets:
        if secret and len(secret) >= 4 and secret in masked:
            masked = masked.replace(secret, "[MASKED]")

    if mask_urls:
        masked = _URL_RE.sub("[MASKED_URL]", masked)

    return masked.strip()


def redact_emails_and_secrets(text: str, max_len: int | None = None) -> str:
    """Mask API/OAuth tokens and redact email addresses as `j***@domain`, optionally truncating."""
    if not text:
        return ""
    masked = mask_secrets(str(text))
    masked = _EMAIL_IN_TEXT_RE.sub(lambda m: f"{m.group(1)[0]}***@{m.group(2)}", masked)
    masked = re.sub(r"\s+", " ", masked).strip()
    if max_len is not None and len(masked) > max_len:
        return masked[:max_len]
    return masked
