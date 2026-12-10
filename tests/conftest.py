"""Pytest configuration ensuring src/ is resolvable, external sockets are blocked, and default LLM is mocked."""

import re
import socket
import sys
from pathlib import Path
from unittest.mock import create_autospec

import pytest

# Add src/ to sys.path so absolute imports from src work seamlessly
project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from agents.content_agent import ContentSemanticAnalysis  # noqa: E402
from agents.evaluation_agent import NicheRelevanceAssessment  # noqa: E402
from agents.personalization_agent import LLMPitchDraft  # noqa: E402
from agents.research_agent import ExpandedQueryItem, ExpandedSearchQueries  # noqa: E402
from services.llm_service import LLMService  # noqa: E402

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}


def fake_secret(prefix: str, body: str) -> str:
    """Assemble a key-shaped fake secret at runtime so static secret scanners do not trigger."""
    return prefix + body


def _is_loopback_address(address) -> bool:
    if not isinstance(address, tuple) or not address:
        return True  # AF_UNIX or internal socketpair
    host = str(address[0]).lower()
    return host in _LOOPBACK_HOSTS


@pytest.fixture(autouse=True)
def _block_network_and_default_llm(monkeypatch):
    """Block all non-loopback sockets and replace default LLMService with an autospec fake."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def guarded_connect(self, address):
        if not _is_loopback_address(address):
            raise RuntimeError(f"Network calls are disabled in pytest (blocked connect to {address})")
        return orig_connect(self, address)

    def guarded_connect_ex(self, address):
        if not _is_loopback_address(address):
            raise RuntimeError(f"Network calls are disabled in pytest (blocked connect_ex to {address})")
        return orig_connect_ex(self, address)

    def guarded_create_connection(address, *args, **kwargs):
        if not _is_loopback_address(address):
            raise RuntimeError(f"Network calls are disabled in pytest (blocked create_connection to {address})")
        raise RuntimeError(f"Network calls are disabled in pytest (blocked create_connection to {address})")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)

    # Replace default LLMService singleton/factory with an autospec fake enforcing exact signature
    fake_llm = create_autospec(LLMService, instance=True)

    async def fake_generate_structured(prompt: str, schema, system_prompt: str | None = None):
        if schema is NicheRelevanceAssessment:
            lower = prompt.lower()
            niche_m = re.search(r"target niche:\s*(.+)", lower)
            cat_m = re.search(r"product category:\s*(.+)", lower)
            niche_words = {
                w
                for w in re.findall(r"[a-z]{4,}", f"{niche_m.group(1) if niche_m else ''} {cat_m.group(1) if cat_m else ''}")
                if w not in ("with", "and", "for", "zero")
            }
            creator_part = lower.split("creator details:", 1)[-1]
            is_vlogs_only = "family vlogs" in creator_part
            overlap = sum(1 for w in niche_words if w in creator_part)
            score = 3.5 if (is_vlogs_only or overlap == 0) else 8.4
            return NicheRelevanceAssessment(
                relevance_score=score,
                reasoning="Autospec fake evaluation grounded in creator profile keywords.",
                is_safe_for_brand=True,
            )

        if schema is ContentSemanticAnalysis:
            title_m = re.search(r"Creator Title:\s*([^\n]+)", prompt)
            title_txt = title_m.group(1) if title_m else ""
            first_word = re.split(r"[\s|]+", title_txt.strip())[0] if title_txt else ""
            detected_name = first_word if first_word in ("Priya", "Ananya", "Rohit", "Meera", "Himi", "Avery") else None
            return ContentSemanticAnalysis(
                display_name=detected_name,
                own_brand_signal="none",
                dominant_themes=["Skincare Routines & Ingredients", "Product Testing"],
                recurring_subjects=["Sunscreen", "Barrier Repair", "Actives"],
                communication_style="Educational and transparent product breakdowns",
                brand_alignment_score=8.5,
                brand_safety_flag=False,
                anchor_reasoning="Selected video aligns directly with brand skincare focus.",
            )

        if schema is LLMPitchDraft:
            brand_m = re.search(r"Brand Name:\s*(.+)", prompt)
            name_m = re.search(r"Name \(model-inferred\):\s*([^\n]+)", prompt)
            subj_m = re.search(r'1\.\s*Subject line:\s*"([^"]+)"', prompt)
            anchor_m = re.search(r'Anchor Title:\s*"([^"]+)"', prompt)
            brand = brand_m.group(1).strip() if brand_m else "Brand"
            raw_fn = name_m.group(1).strip() if name_m else ""
            greeting = f"Hi {raw_fn}," if raw_fn and not raw_fn.startswith("NONE") else "Hi there,"
            anchor = anchor_m.group(1).strip() if anchor_m else "your recent video"
            subj = subj_m.group(1).strip() if subj_m else f"Collaboration idea: {brand} x your skincare content"
            return LLMPitchDraft(
                subject_line=subj,
                personalized_hook=f'Your video "{anchor}" aligns closely with our clean skincare philosophy.',
                pitch_body=(
                    f"{greeting}\n\n"
                    f"We are reaching out from {brand}, crafting clean dermatologically tested formulations.\n\n"
                    f'Your feature "{anchor}" stood out for its clear, practical breakdown.\n\n'
                    f"Would you be open to a quick reply or a short intro call?\n\n"
                    f"Best regards,\n"
                    f"Partnerships Team at {brand}"
                ),
                call_to_action="Would you be open to a quick reply or a short intro call?",
            )

        if schema is ExpandedSearchQueries:
            niche_m = re.search(r"Target Niche:\s*(.+)", prompt)
            niche = niche_m.group(1).strip() if niche_m else "skincare"
            return ExpandedSearchQueries(
                queries=[
                    ExpandedQueryItem(query=f"{niche} honest review", angle="audience_intent"),
                    ExpandedQueryItem(query=f"{niche} routine tips", angle="concern_or_use_case"),
                    ExpandedQueryItem(query="ceramide bakuchiol serum review", angle="product_or_attribute"),
                ]
            )

        raise AssertionError(f"Unexpected schema passed to fake_generate_structured: {schema}")

    fake_llm.generate_structured.side_effect = fake_generate_structured

    import agents.content_agent as content_mod
    import agents.evaluation_agent as eval_mod
    import agents.personalization_agent as pers_mod
    import agents.research_agent as res_mod
    import services.llm_service as llm_mod

    monkeypatch.setattr(llm_mod, "get_llm_service", lambda: fake_llm)
    monkeypatch.setattr(res_mod, "get_llm_service", lambda: fake_llm)
    monkeypatch.setattr(pers_mod, "get_llm_service", lambda: fake_llm)
    monkeypatch.setattr(eval_mod, "LLMService", lambda *a, **kw: fake_llm)
    monkeypatch.setattr(content_mod, "LLMService", lambda *a, **kw: fake_llm)
