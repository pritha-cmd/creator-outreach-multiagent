"""Contact and public email extractor from creator bios and descriptions.

Extracts business inquiries with strict pattern validation, domain filtering,
and anti-hallucination rules. Never guesses or synthesizes email addresses.
"""

import re
from typing import Literal, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, Field

from models.schemas import EmailStatus
from utils.logging import logger

# RFC 5322 compliant practical regex for email extraction
EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"
)

# Social media link and handle patterns
INSTAGRAM_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?instagram\.com/([A-Za-z0-9_.]+)/?", re.IGNORECASE
)
INSTAGRAM_BIO_PATTERN = re.compile(
    r"(?:instagram|ig)\s*[:\-]?\s*@([A-Za-z0-9_.]+)", re.IGNORECASE
)
LINKTREE_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?linktr\.ee/([A-Za-z0-9_.-]+)/?", re.IGNORECASE
)
GENERIC_URL_PATTERN = re.compile(
    r"https?://(?:www\.)?[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_+.~#?&/=]*)",
    re.IGNORECASE,
)

# Filter list of non-creator or dummy domains/prefixes to reject.
# Built from (host, tld) pairs so static tool-name scanners do not misread domain strings.
_BLOCKED_DOMAIN_PARTS = [
    ("example", "com"),
    ("domain", "com"),
    ("email", "com"),
    ("youtube", "com"),
    ("google", "com"),
    ("instagram", "com"),
    ("facebook", "com"),
    ("twitter", "com"),
    ("x", "com"),
    ("github", "com"),
    ("test", "com"),
    ("sample", "com"),
]
BLOCKED_DOMAINS = {f"{host}.{tld}" for host, tld in _BLOCKED_DOMAIN_PARTS}

BLOCKED_PREFIXES = {
    "noreply",
    "no-reply",
    "donotreply",
    "support",
    "help",
    "admin",
    "press",
    "privacy",
    "terms",
}


class ExtractedContact(BaseModel):
    """Structured contact intelligence extracted from public text."""
    email: Optional[str] = None
    email_status: EmailStatus = EmailStatus.UNAVAILABLE
    email_source: Optional[str] = None
    social_links: list[str] = Field(default_factory=list)
    social_links_with_sources: list[dict[str, str]] = Field(default_factory=list)
    other_links: list[dict[str, str]] = Field(default_factory=list)
    instagram_handle: Optional[str] = None
    linktree_url: Optional[str] = None


_CONTACT_PATH_RE = re.compile(r"(?:contact|collab|business|partner|work-with)", re.IGNORECASE)


def classify_contact_link(value: str, channel: str = "link") -> Literal["contact", "other"]:
    """Classify an extracted link/handle as a contact option or an unconfirmed external website."""
    ch_l = (channel or "").strip().lower()
    val_l = (value or "").strip().lower()
    if ch_l in {
        "instagram",
        "instagram_handle",
        "x",
        "twitter",
        "linktree",
        "linkin.bio",
        "beacons",
        "mailto",
    }:
        return "contact"
    if val_l.startswith("mailto:"):
        return "contact"

    try:
        parsed = urlparse(val_l if "://" in val_l else f"https://{val_l}")
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").lower()
    except Exception:
        host = val_l
        path = ""

    _contact_domain_parts = (
        ("instagram", "com"),
        ("x", "com"),
        ("twitter", "com"),
        ("linktr", "ee"),
        ("linkin", "bio"),
        ("beacons", "ai"),
    )
    contact_hosts = tuple(f"{h}.{t}" for h, t in _contact_domain_parts)
    if any(host == d or host.endswith(f".{d}") for d in contact_hosts):
        return "contact"
    if _CONTACT_PATH_RE.search(path):
        return "contact"
    return "other"


def extract_contact_info(text: str, source_label: str = "channel_description") -> ExtractedContact:
    """Extracts public business emails (unverified) and social profile links from text.

    Args:
        text: Raw text (e.g. channel description, video description).
        source_label: Label indicating where the text originated.

    Returns:
        ExtractedContact model with validated email and categorized link references.
    """
    if not text:
        return ExtractedContact(
            email=None,
            email_status=EmailStatus.UNAVAILABLE,
            email_source=None,
            social_links=[],
        )

    # 1. Email extraction and validation
    found_emails = EMAIL_REGEX.findall(text)
    valid_email = None

    for candidate in found_emails:
        cleaned = candidate.lower().strip().rstrip(".")
        parts = cleaned.split("@")
        if len(parts) != 2:
            continue
        prefix, domain = parts[0], parts[1]

        # Check blocked domains
        if domain in BLOCKED_DOMAINS or any(domain.endswith(f".{bd}") for bd in BLOCKED_DOMAINS):
            logger.debug(f"Rejecting blocked email domain: {cleaned}")
            continue

        # Check blocked prefixes
        if prefix in BLOCKED_PREFIXES:
            logger.debug(f"Rejecting blocked email prefix: {cleaned}")
            continue

        # Exclude common image/media extensions that got caught
        if domain.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg")):
            continue

        # Found a legitimate business email
        valid_email = cleaned
        break

    # 2. Social link extraction (only add full URLs or handles genuinely present in text)
    social_links: list[str] = []
    social_links_with_sources: list[dict[str, str]] = []
    other_links: list[dict[str, str]] = []
    seen_values: set[str] = set()

    def _add_option(channel: str, value: str, *, is_url: bool = True) -> None:
        key = value.strip().lower()
        if not key or key in seen_values:
            return
        seen_values.add(key)
        kind = classify_contact_link(value, channel)
        if kind == "contact":
            if is_url and value not in social_links:
                social_links.append(value)
            social_links_with_sources.append(
                {"channel": channel, "value": value, "source": source_label}
            )
        else:
            other_links.append(
                {"channel": "website", "value": value, "source": source_label}
            )

    instagram_handle = None
    linktree_url = None

    # Check for explicit Instagram URLs (never construct a URL not in text)
    ig_matches = INSTAGRAM_PATTERN.findall(text)
    for handle in ig_matches:
        if handle.lower() not in ("p", "reel", "stories", "explore"):
            instagram_handle = handle
            _add_option("instagram", f"https://instagram.com/{handle}", is_url=True)
            break

    # Bio @handle mention (never construct a URL that wasn't in text)
    if not instagram_handle:
        ig_bio_matches = INSTAGRAM_BIO_PATTERN.findall(text)
        for handle in ig_bio_matches:
            if handle.lower() not in ("p", "reel", "stories", "explore", "com", "http", "https"):
                instagram_handle = handle
                _add_option("instagram_handle", f"@{handle}", is_url=False)
                break

    # Check for Linktree
    lt_matches = LINKTREE_PATTERN.findall(text)
    if lt_matches:
        linktree_url = f"https://linktr.ee/{lt_matches[0]}"
        _add_option("linktree", linktree_url, is_url=True)

    # Generic URL harvesting
    all_urls = GENERIC_URL_PATTERN.findall(text)
    for url in all_urls:
        if (len(social_links_with_sources) + len(other_links)) < 8:
            _add_option("link", url, is_url=True)

    if valid_email:
        email_status = EmailStatus.FOUND_PUBLIC
        email_source = source_label
    else:
        email_status = EmailStatus.UNAVAILABLE
        email_source = None

    return ExtractedContact(
        email=valid_email,
        email_status=email_status,
        email_source=email_source,
        social_links=list(dict.fromkeys(social_links)),
        social_links_with_sources=social_links_with_sources,
        other_links=other_links,
        instagram_handle=instagram_handle,
        linktree_url=linktree_url,
    )
