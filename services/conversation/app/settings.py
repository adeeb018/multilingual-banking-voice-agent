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


settings = Settings()
