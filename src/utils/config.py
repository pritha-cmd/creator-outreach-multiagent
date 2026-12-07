"""Configuration management for the Creator Intelligence & Outreach ecosystem."""

import os
from pathlib import Path
from typing import Any, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / ".env"
_DOTENV_LOADED = False
LLM_CONCURRENCY = 4


def _ensure_dotenv_loaded(override: bool = False) -> None:
    """Load .env lazily on config access rather than at module import time."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED and not override:
        return
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=override)
    else:
        load_dotenv(override=override)
    _DOTENV_LOADED = True


def _default_llm_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER")
    if explicit and explicit.strip():
        return explicit.strip().lower()
    if os.getenv("GRAVITY_LLM_URL") and os.getenv("GRAVITY_RUN_TOKEN"):
        return "gravity"
    return "openrouter"


def _default_llm_model() -> str:
    explicit = os.getenv("LLM_MODEL")
    if explicit and explicit.strip():
        return explicit.strip()
    if _default_llm_provider() == "gravity":
        return "openai/gpt-6-luna"
    return "meta-llama/llama-3.3-70b-instruct"


class SystemConfig(BaseModel):
    """Central configuration validated via Pydantic."""

    model_config = ConfigDict(validate_default=True)

    # LLM Settings
    llm_provider: Literal["openrouter", "ollama", "openai", "gravity"] = Field(
        default_factory=_default_llm_provider
    )
    llm_model: str = Field(
        default_factory=_default_llm_model
    )
    openrouter_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY")
    )
    openai_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY")
    )
    openai_base_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    )
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )

    # Gravity platform variables
    gravity_run_token: Optional[str] = Field(
        default_factory=lambda: os.getenv("GRAVITY_RUN_TOKEN")
    )
    gravity_llm_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("GRAVITY_LLM_URL")
    )
    gravity_gateway_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("GRAVITY_GATEWAY_URL")
    )

    # Social APIs
    youtube_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("YOUTUBE_API_KEY")
    )
    instagram_session_id: Optional[str] = Field(
        default_factory=lambda: os.getenv("INSTAGRAM_SESSION_ID")
    )

    # Database
    database_path: str = Field(
        default_factory=lambda: os.getenv("DATABASE_PATH", "data/creators.db")
    )

    # Email & Outreach (Gravity Gmail gateway or safe mock; default is always mock)
    outreach_email_mode: Literal["mock", "gravity"] = Field(
        default_factory=lambda: os.getenv("OUTREACH_EMAIL_MODE", "mock").lower()
    )
    outreach_sender_email: str = Field(
        default_factory=lambda: os.getenv("OUTREACH_SENDER_EMAIL", "collabs@brand.com")
    )
    outreach_sender_name: str = Field(
        default_factory=lambda: os.getenv("OUTREACH_SENDER_NAME", "Brand Partnerships Team")
    )

    # Logging
    log_level: str = Field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )
    enable_execution_tracing: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_EXECUTION_TRACING", "true").lower() in ("1", "true", "yes")
    )
    llm_format_example: bool = Field(
        default_factory=lambda: os.getenv("LLM_FORMAT_EXAMPLE", "").strip().lower() in ("1", "true", "yes")
    )

    def get_absolute_db_path(self) -> Path:
        """Resolve database path relative to workspace root."""
        p = Path(self.database_path)
        if not p.is_absolute():
            return ROOT_DIR / p
        return p


# Singleton getter
_config_instance: Optional[SystemConfig] = None


def get_config() -> SystemConfig:
    """Return the global configuration instance."""
    global _config_instance
    if _config_instance is None:
        _ensure_dotenv_loaded(override=False)
        _config_instance = SystemConfig()
    return _config_instance


def reload_config() -> SystemConfig:
    """Reload configuration from environment."""
    global _config_instance
    _ensure_dotenv_loaded(override=False)
    _config_instance = SystemConfig()
    try:
        from services.llm_service import reset_llm_service
        reset_llm_service()
    except Exception:
        pass
    return _config_instance


def describe_llm_configuration(cfg: Optional[SystemConfig] = None) -> dict[str, Any]:
    """Return non-secret LLM configuration status and console/report banner."""
    resolved = cfg or get_config()
    provider = resolved.llm_provider
    model = resolved.llm_model
    if provider == "gravity":
        configured = bool(resolved.gravity_llm_url and resolved.gravity_run_token)
    elif provider == "openrouter":
        configured = bool(resolved.openrouter_api_key)
    elif provider == "openai":
        configured = bool(resolved.openai_api_key)
    elif provider == "ollama":
        configured = True
    else:
        configured = False

    banner = (
        f"LLM configured: provider={provider}, model={model}"
        if configured
        else f"NO LLM CONFIGURED - heuristic only (provider={provider}, model={model})"
    )
    return {
        "configured": configured,
        "provider": provider,
        "model": model,
        "banner": banner,
    }
