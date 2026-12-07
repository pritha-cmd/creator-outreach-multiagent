"""Integration tests for the LangGraph orchestration flow and edge cases."""

import os
import tempfile
import pytest

from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.schemas import BrandBrief, QualificationCategory
from orchestrator.graph import create_initial_workflow
from orchestrator.state import CreatorState
from services.llm_service import LLMService


@pytest.fixture
def temp_repo():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    db_conn = DatabaseConnection(db_path=db_path)
    init_database(db_conn)
    repo = CreatorRepository(db_conn=db_conn)
    yield repo
    if os.path.exists(db_path):
        os.remove(db_path)


@pytest.mark.asyncio
async def test_full_orchestration_flow(temp_repo):
    """Verifies end-to-end execution: Brief -> Research -> Evaluation -> Finalize."""
    workflow = create_initial_workflow(repository=temp_repo)

    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "Aura Botanica",
            "brand_description": "Clean ayurvedic skincare and hair care made with active botanicals",
            "product_category": "Skincare",
            "target_niche": "Indian skincare & clean beauty",
            "target_country": "India",
            "min_followers": 10000,
            "max_followers": 100000,
            "min_engagement_rate": 2.0,
            "target_creator_count": 5,
        }
    }

    final_state = await workflow.ainvoke(initial_state)

    # 1. State passing verification
    assert "brand_brief" in final_state
    assert len(final_state.get("discovered_creators", [])) > 0
    assert len(final_state.get("evaluated_creators", [])) > 0
    assert final_state.get("current_step") == "completed"

    # 2. Result structure verification (Gravity GenUI contract)
    result = final_state.get("result", {})
    assert "headline" in result
    assert "summary" in result
    assert "qualified_leads" in result
    assert "rejected_candidates" in result
    assert result["stats"]["discovered"] == 5
    assert result["stats"]["qualified"] > 0

    # 3. Persistence verification in SQLite
    stored_creators = temp_repo.list_creators()
    assert len(stored_creators) == 5

    # 4. Check audit logs were persisted
    logs = temp_repo.get_execution_logs()
    actions = [log["action"] for log in logs]
    assert "search_creators" in actions
    assert "evaluate_candidates" in actions


@pytest.mark.asyncio
async def test_orchestration_missing_api_credentials(temp_repo, monkeypatch):
    """Verifies that missing API credentials trigger labeled fixture fallback safely."""
    monkeypatch.setenv("YOUTUBE_API_KEY", "")
    workflow = create_initial_workflow(repository=temp_repo)

    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "Test Brand",
            "brand_description": "Skincare testing fallback",
            "product_category": "Skincare",
            "target_niche": "Indian skincare",
            "min_followers": 5000,
            "max_followers": 150000,
            "min_engagement_rate": 1.5,
        }
    }

    final_state = await workflow.ainvoke(initial_state)
    assert final_state["current_step"] == "completed"
    assert len(final_state["discovered_creators"]) > 0
    # Check that source is clearly labeled as fixture
    assert "FIXTURE_DATA" in final_state["discovered_creators"][0].source_url


@pytest.mark.asyncio
async def test_orchestration_empty_discovery(temp_repo):
    """Verifies that empty discovery results are handled gracefully without errors."""
    workflow = create_initial_workflow(repository=temp_repo)

    # Manually provide empty discovered_creators list in state
    brief = BrandBrief(
        brand_name="EmptyBrand",
        brand_description="Testing empty discovery handling",
        product_category="None",
        target_niche="Obscure Niche With Zero Influencers",
    )

    initial_state: CreatorState = {
        "brand_brief": brief,
        "discovered_creators": [],
    }

    # Run workflow starting with empty candidates
    final_state = await workflow.ainvoke(initial_state)
    # The workflow should finish cleanly
    assert final_state.get("current_step") == "completed"
    assert final_state["result"]["stats"]["qualified"] == 0


@pytest.mark.asyncio
async def test_orchestration_duplicate_creators(temp_repo):
    """Verifies that executing multiple runs updates records rather than duplicating them."""
    workflow = create_initial_workflow(repository=temp_repo)

    state: CreatorState = {
        "inputs": {
            "brand_name": "DuplicateTest Brand",
            "brand_description": "Testing deduplication across runs",
            "product_category": "Skincare",
            "target_niche": "Indian skincare",
            "min_followers": 10000,
            "max_followers": 100000,
        }
    }

    # Run 1
    await workflow.ainvoke(state)
    count_run1 = len(temp_repo.list_creators())
    assert count_run1 == 5

    # Run 2 with same candidates
    await workflow.ainvoke(state)
    count_run2 = len(temp_repo.list_creators())
    assert count_run2 == 5  # No duplicates created!


@pytest.mark.asyncio
async def test_orchestration_invalid_llm_fallback(temp_repo, monkeypatch):
    """Verifies that LLM failures safely trigger heuristic keyword fallback."""
    # Force LLMService to simulate an unexpected error
    class BrokenLLMService(LLMService):
        async def generate_structured(self, *args, **kwargs):
            raise RuntimeError("Simulated LLM API rate limit or outage")

    from agents.evaluation_agent import EvaluationAgent

    broken_eval_agent = EvaluationAgent(
        llm_service=BrokenLLMService(),
        repository=temp_repo,
    )
    workflow = create_initial_workflow(
        evaluation_agent=broken_eval_agent,
        repository=temp_repo,
    )

    initial_state: CreatorState = {
        "inputs": {
            "brand_name": "ResilienceBrand",
            "brand_description": "Testing LLM outage fallback resilience",
            "product_category": "Skincare",
            "target_niche": "Indian skincare & clean beauty",
            "min_followers": 10000,
            "max_followers": 100000,
            "min_engagement_rate": 2.0,
        }
    }

    # Should execute successfully via heuristic fallback without raising an unhandled exception
    final_state = await workflow.ainvoke(initial_state)
    assert final_state["current_step"] == "completed"
    assert len(final_state["evaluated_creators"]) > 0
    # Confirm evidence mentions keyword alignment fallback
    priya = next(c for c in final_state["evaluated_creators"] if c.handle == "priyaglows")
    assert priya.evaluation is not None
    assert "keyword" in priya.evaluation.evidence_summary.lower()
