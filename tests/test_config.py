"""Unit tests for configuration management."""

import os
from pathlib import Path
import pytest
from utils.config import SystemConfig, get_config


def test_default_config():
    config = SystemConfig()
    assert config.llm_provider in ("openrouter", "ollama", "openai", "gravity")
    assert config.database_path == "data/creators.db"
    assert config.outreach_email_mode in ("mock", "gravity")
    assert isinstance(config.get_absolute_db_path(), Path)


def test_config_env_override(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "mistral:7b")
    monkeypatch.setenv("DATABASE_PATH", "test_data/test.db")
    monkeypatch.setenv("OUTREACH_EMAIL_MODE", "gravity")

    config = SystemConfig()
    assert config.llm_provider == "ollama"
    assert config.llm_model == "mistral:7b"
    assert config.database_path == "test_data/test.db"
    assert config.outreach_email_mode == "gravity"
