"""Agent 3: Creator Enrichment Agent (6 specialized agents across 7 workflow stages).

Enriches qualified creator profiles by extracting publicly available business emails
and linked social media handles from channel and video descriptions.
Strictly adheres to anti-hallucination principles: never invents or guesses emails.
"""

import time
from typing import Any, Optional
from pydantic import BaseModel, Field

from database.repository import CreatorRepository
from models.creator import Creator
from models.schemas import EmailStatus, Platform
from tools.contact_extractor import extract_contact_info
from utils.logging import ExecutionStep, logger


class EnrichmentInput(BaseModel):
    """Input payload for creator enrichment."""
    creators: list[Creator]
    include_review: bool = False
    campaign_id: Optional[str] = None


class EnrichmentOutput(BaseModel):
    """Structured report produced by the Creator Enrichment Agent."""
    enriched_creators: list[Creator]
    with_email_count: int = 0
    missing_email_count: int = 0
    social_links_count: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None


class CreatorEnrichmentAgent:
    """Extracts public contact details (unverified) and social links for evaluated creators."""

    def __init__(self, repository: Optional[CreatorRepository] = None):
        self.repo = repository or CreatorRepository()

    async def run(self, input_data: EnrichmentInput) -> EnrichmentOutput:
        """Enriches the provided creators with contact intelligence.

        Args:
            input_data: Validated EnrichmentInput.

        Returns:
            EnrichmentOutput containing enriched creators and statistics.
        """
        start_time = time.perf_counter()
        creators = input_data.creators
        logger.info(f"[EnrichmentAgent] Commencing enrichment for {len(creators)} creators")

        enriched_list: list[Creator] = []
        with_email = 0
        missing_email = 0
        total_socials = 0

        try:
            for creator in creators:
                enriched = await self._enrich_single_creator(creator)
                # Persist updated contact info to SQLite
                self.repo.upsert_creator(enriched)

                if enriched.email and enriched.email_status == EmailStatus.FOUND_PUBLIC:
                    with_email += 1
                else:
                    missing_email += 1

                total_socials += len(enriched.social_links)
                enriched_list.append(enriched)

            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="enrichment_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="CreatorEnrichmentAgent",
                    action="enrich_creators",
                    status="COMPLETED",
                    duration_ms=elapsed_ms,
                    input_summary=f"input_count={len(creators)}",
                    output_summary=f"with_email={with_email}, missing_email={missing_email}, socials={total_socials}",
                )
            )

            return EnrichmentOutput(
                enriched_creators=enriched_list,
                with_email_count=with_email,
                missing_email_count=missing_email,
                social_links_count=total_socials,
                execution_time_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            err_msg = f"Creator enrichment failed: {e}"
            logger.error(f"[EnrichmentAgent] {err_msg}")

            self.repo.log_execution_step(
                ExecutionStep(
                    step_id="enrichment_step",
                    campaign_id=input_data.campaign_id,
                    agent_name="CreatorEnrichmentAgent",
                    action="enrich_creators",
                    status="FAILED",
                    duration_ms=elapsed_ms,
                    error_message=str(e),
                )
            )

            return EnrichmentOutput(
                enriched_creators=enriched_list,
                with_email_count=with_email,
                missing_email_count=missing_email,
                social_links_count=total_socials,
                execution_time_ms=elapsed_ms,
                error=err_msg,
            )

    async def _enrich_single_creator(self, creator: Creator) -> Creator:
        """Extracts email (channel first, then video descriptions) and social handles."""
        channel_contact = extract_contact_info(
            creator.description or "", source_label="channel_description"
        )
        discovered_email = channel_contact.email
        discovered_source = channel_contact.email_source

        merged_links = set(creator.social_links)
        manual_options: list[dict[str, str]] = []
        other_links: list[dict[str, str]] = []
        seen_opt_keys: set[str] = set()
        seen_other_keys: set[str] = set()

        def _merge_contact(contact_obj: Any) -> None:
            merged_links.update(contact_obj.social_links)
            for opt in getattr(contact_obj, "social_links_with_sources", []):
                val_key = str(opt.get("value", "")).strip().lower()
                if val_key and val_key not in seen_opt_keys:
                    seen_opt_keys.add(val_key)
                    manual_options.append(opt)
            for oth in getattr(contact_obj, "other_links", []):
                val_key = str(oth.get("value", "")).strip().lower()
                if val_key and val_key not in seen_other_keys:
                    seen_other_keys.add(val_key)
                    other_links.append(oth)

        _merge_contact(channel_contact)

        for idx, sample in enumerate(getattr(creator, "recent_content_samples", [])):
            desc = sample.get("description", "")
            if not desc:
                continue
            vid = sample.get("id") or ""
            if not vid and sample.get("url") and "v=" in str(sample.get("url")):
                vid = str(sample.get("url")).split("v=", 1)[-1].split("&", 1)[0]
            label = f"video_description:{vid or idx}"
            vid_contact = extract_contact_info(desc, source_label=label)
            if not discovered_email and vid_contact.email:
                discovered_email = vid_contact.email
                discovered_source = vid_contact.email_source
            _merge_contact(vid_contact)

        creator.manual_contact_options = manual_options
        creator.other_links = other_links

        # Update email if discovered, else explicitly mark UNAVAILABLE
        if discovered_email:
            creator.email = discovered_email
            creator.email_status = EmailStatus.FOUND_PUBLIC
            creator.email_source = discovered_source
            logger.debug(
                f"[EnrichmentAgent] Found public email for @{creator.handle} ({discovered_source}): {creator.email}"
            )
        else:
            creator.email = None
            creator.email_status = EmailStatus.UNAVAILABLE
            creator.email_source = None
            logger.debug(f"[EnrichmentAgent] No public email found for @{creator.handle}. Marked UNAVAILABLE.")

        creator.social_links = sorted(list(merged_links))
        return creator
