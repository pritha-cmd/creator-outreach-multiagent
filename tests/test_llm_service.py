"""Unit tests for multi-provider LLM service."""

import pytest
from pydantic import BaseModel
from services.llm_service import LLMService
from utils.config import SystemConfig


class SampleExtractionSchema(BaseModel):
    theme: str
    relevance_score: float
    is_safe: bool


def test_llm_service_client_initialization_openrouter():
    config = SystemConfig(
        llm_provider="openrouter",
        llm_model="meta-llama/llama-3.3-70b-instruct",
        openrouter_api_key="test-key",
        openai_base_url="https://openrouter.ai/api/v1",
    )
    service = LLMService(config=config)
    client = service.get_client()
    assert client.model_name == "meta-llama/llama-3.3-70b-instruct"
    assert "openrouter.ai" in str(client.openai_api_base)


def test_llm_service_client_initialization_ollama():
    config = SystemConfig(
        llm_provider="ollama",
        llm_model="llama3.2:latest",
        ollama_base_url="http://localhost:11434",
    )
    service = LLMService(config=config)
    client = service.get_client()
    assert client.model_name == "llama3.2:latest"
    assert "localhost:11434" in str(client.openai_api_base)


def test_llm_service_client_initialization_gravity():
    config = SystemConfig(
        llm_provider="gravity",
        llm_model="openai/gpt-6-luna",
        gravity_run_token="test-run-token",
        gravity_llm_url="https://llm.nonprod.gravity.fast/v1",
    )
    service = LLMService(config=config)
    client = service.get_client()
    assert client.model_name == "openai/gpt-6-luna"
    assert "gravity.fast" in str(client.openai_api_base)
