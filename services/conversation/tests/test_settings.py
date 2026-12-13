"""Tests for central environment-backed application settings."""

import asyncio
from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic_settings import SettingsConfigDict

import app.settings as settings_module
from app.nlu.errors import NLUConfigurationError
from app.nlu.gemini_client import GeminiClient
from app.nlu.schemas import NLUInput
from app.settings import ENV_FILE, Settings


def test_default_env_file_is_absolute_and_relative_to_settings_module() -> None:
    settings_file = Path(settings_module.__file__).resolve()

    assert ENV_FILE.is_absolute()
    assert ENV_FILE == settings_file.parent.parent / ".env"
    assert Settings.model_config["env_file"] == ENV_FILE


def test_settings_load_values_from_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-test-key\n"
        "GEMINI_MODEL=dotenv-model\n"
        "GEMINI_TIMEOUT_SECONDS=12.5\n"
        "NLU_PROVIDER=openrouter\n"
        "OPENROUTER_API_KEY=openrouter-test-key\n"
        "OPENROUTER_MODEL=test/free-model\n"
        "OPENROUTER_TIMEOUT_SECONDS=7.5\n",
        encoding="utf-8",
    )

    class TestSettings(Settings):
        model_config = SettingsConfigDict(
            env_file=env_file,
            env_file_encoding="utf-8",
            extra="ignore",
        )

    config = TestSettings(_env_file=env_file)

    assert isinstance(config.gemini_api_key, SecretStr)
    assert config.gemini_api_key.get_secret_value() == "dotenv-test-key"
    assert config.gemini_model == "dotenv-model"
    assert config.gemini_timeout_seconds == 12.5
    assert config.nlu_provider == "openrouter"
    assert config.openrouter_api_key is not None
    assert config.openrouter_api_key.get_secret_value() == "openrouter-test-key"
    assert config.openrouter_model == "test/free-model"
    assert config.openrouter_timeout_seconds == 7.5
    assert "dotenv-test-key" not in repr(config)


def test_environment_overrides_dotenv_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=file-key\nGEMINI_MODEL=file-model\nGEMINI_TIMEOUT_SECONDS=10\n",
        encoding="utf-8",
    )

    class TestSettings(Settings):
        model_config = SettingsConfigDict(
            env_file=env_file,
            env_file_encoding="utf-8",
            extra="ignore",
        )

    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    monkeypatch.setenv("GEMINI_MODEL", "environment-model")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "30")
    config = TestSettings(_env_file=env_file)

    assert config.gemini_api_key is not None
    assert config.gemini_api_key.get_secret_value() == "environment-key"
    assert config.gemini_model == "environment-model"
    assert config.gemini_timeout_seconds == 30


def test_settings_defaults_and_client_configuration_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config = Settings(_env_file=None)
    client = GeminiClient(
        api_key="injected-key",
        model="injected-model",
        timeout_seconds=4.5,
        settings_override=config,
        sdk_client=object(),
    )

    assert config.gemini_api_key is None
    assert config.gemini_model == "gemini-3.8-flash"
    assert config.gemini_timeout_seconds == 20.0
    assert config.nlu_provider == "gemini"
    assert config.openrouter_api_key is None
    assert config.openrouter_model == "openrouter/free"
    assert config.openrouter_timeout_seconds == 20.0
    assert client._api_key == "injected-key"
    assert client.model == "injected-model"
    assert client.timeout_seconds == 4.5
    assert client._sdk_client is not None


def test_settings_values_are_used_by_client() -> None:
    config = Settings(
        _env_file=None,
        gemini_api_key="settings-key",
        gemini_model="settings-model",
        gemini_timeout_seconds=8.0,
    )
    client = GeminiClient(settings_override=config, sdk_client=object())

    assert client._api_key == "settings-key"
    assert client.model == "settings-model"
    assert client.timeout_seconds == 8.0


def test_missing_api_key_raises_without_revealing_a_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config = Settings(_env_file=None)
    client = GeminiClient(settings_override=config, sdk_client=object())
    nlu_input = NLUInput(
        transcript="Hello",
        detected_language="en",
        workflow_context={"current_step": "awaiting_transcript"},
    )

    with pytest.raises(NLUConfigurationError) as error:
        asyncio.run(client.generate_json(nlu_input))

    assert "GEMINI_API_KEY" in str(error.value)
    assert "settings-key" not in str(error.value)


def test_non_positive_timeout_is_rejected() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_timeout_seconds=0)
