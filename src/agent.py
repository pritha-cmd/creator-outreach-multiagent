"""Entrypoint for the Gravity CLI runtime contract (contract: v1).

Exposes `async def graph()` returning a compiled LangGraph workflow.
"""

import os
from pathlib import Path
from orchestrator.graph import create_multiagent_workflow
from utils.config import reload_config
from utils.logging import logger

ROOT_DIR = Path(__file__).resolve().parent.parent


async def graph():
    """Async factory called fresh on each execution by Gravity runner.
    
    Reads runtime environment variables inside the factory, never at import time.
    """
    token = os.getenv("GRAVITY_RUN_TOKEN")
    llm_url = os.getenv("GRAVITY_LLM_URL")
    gateway_url = os.getenv("GRAVITY_GATEWAY_URL")

    logger.info(
        f"[Gravity Entrypoint] Initializing graph (token={'set' if token else 'unset'}, "
        f"llm_url={llm_url or 'default'}, gateway_url={gateway_url or 'default'})"
    )

    # Reload configuration to capture runtime environment
    reload_config()

    # Compile and return LangGraph workflow (6 specialized agents across 7 workflow stages)
    compiled_graph = create_multiagent_workflow(report_out_dir=ROOT_DIR / "out")
    return compiled_graph
