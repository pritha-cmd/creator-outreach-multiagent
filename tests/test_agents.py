"""Unit tests for ResearchAgent and EvaluationAgent."""

import os
import tempfile
import pytest

from agents.evaluation_agent import EvaluationAgent, EvaluationInput
from agents.research_agent import ResearchAgent, ResearchInput
from database.connection import DatabaseConnection
from database.migrations import init_database
from database.repository import CreatorRepository
from models.schemas import BrandBrief, Platform, QualificationCategory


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
async def test_research_agent_run(temp_repo):
    agent = ResearchAgent(repository=temp_repo)
    inp = ResearchInput(
        query="Indian skincare",
        target_country="India",
        target_count=3,
        force_fixture=True,
    )
    output = await agent.run(inp)

    assert output.total_found == 3
    assert len(output.creators) == 3
    assert "FIXTURE_DATA" in output.source_attribution
    assert output.search_query == "Indian skincare"
    assert output.execution_time_ms >= 0.0

    # Verify execution was logged in SQLite
    logs = temp_repo.get_execution_logs()
    assert any(log["agent_name"] == "ResearchAgent" for log in logs)


@pytest.mark.asyncio
async def test_evaluation_agent_run(temp_repo):
    brief = BrandBrief(
        brand_name="DermaGlow",
        brand_description="Clean ayurvedic skincare brand formulated with botanical actives",
        product_category="Skincare",
        target_niche="Indian skincare & clean beauty",
        min_followers=10000,
        max_followers=100000,
        min_engagement_rate=2.0,
    )

    # First discover creators
    research_agent = ResearchAgent(repository=temp_repo)
    research_out = await research_agent.run(
        ResearchInput(query="Indian skincare", target_count=5, force_fixture=True)
    )

    # Now evaluate them
    eval_agent = EvaluationAgent(repository=temp_repo)
    eval_out = await eval_agent.run(
        EvaluationInput(brand_brief=brief, candidates=research_out.creators)
    )

    assert eval_out.total_evaluated == 5
    assert len(eval_out.evaluated_creators) == 5

    # Check that classifications occurred
    # In our fixture:
    # 1. priyaglows: 45k subs, high ER, skincare focus -> PASS
    # 2. drdivyaskin: 125k subs (>100k max) -> FAIL (follower count exceeded)
    # 3. simranlifestyle: 55k subs, very low ER (~0.44%) -> FAIL or REVIEW
    classifications = [c.evaluation.classification for c in eval_out.evaluated_creators]
    assert QualificationCategory.PASS in classifications
    assert QualificationCategory.FAIL in classifications

    # Check macro creator failed follower bounds
    macro_creator = next(c for c in eval_out.evaluated_creators if c.follower_count > 100000)
    assert macro_creator.evaluation.follower_count_fit is False
    assert any("exceeds required maximum" in r for r in macro_creator.evaluation.rejection_reasons)

    # Verify creators and evaluations are persisted in SQLite
    stored_creators = temp_repo.list_creators()
    assert len(stored_creators) == 5
