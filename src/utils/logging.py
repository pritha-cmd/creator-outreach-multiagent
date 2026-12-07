"""Structured logging and execution trace utilities for the ecosystem."""

import logging
import sys
from typing import Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timezone


def setup_logger(name: str = "creator_intelligence", level: str = "INFO") -> logging.Logger:
    """Configures a standardized console and file logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = setup_logger()


class ExecutionStep(BaseModel):
    """Execution step event captured during agent execution."""
    step_id: str
    agent_name: str
    action: str
    campaign_id: Optional[str] = None
    status: str = "COMPLETED"  # "STARTED", "COMPLETED", "FAILED", "SKIPPED"
    duration_ms: Optional[float] = None
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    error_message: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
