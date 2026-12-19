"""Central settings loaded from environment and services/conversation/.env."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Validated configuration for external services and runtime options."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    gemini_timeout_seconds: float = Field(default=20.0, gt=0)
    nlu_provider: Literal["gemini", "openrouter"] = "gemini"
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "openrouter/free"
    openrouter_timeout_seconds: float = Field(default=20.0, gt=0)
    control_api_url: str | None = None
    control_timeout_seconds: float = Field(default=10.0, gt=0)
    escalation_understanding_threshold: int = Field(default=3, ge=1)
    escalation_nlu_failure_threshold: int = Field(default=2, ge=1)
    escalation_kb_failure_threshold: int = Field(default=2, ge=1)
    escalation_backend_failure_threshold: int = Field(default=2, ge=1)
    escalation_frustration_threshold: int = Field(default=2, ge=1)
    escalation_offer_cooldown_turns: int = Field(default=2, ge=0)
    spoken_number_formatting: bool = False
    kb_retrieval_use_original_language: bool = True


settings = Settings()
