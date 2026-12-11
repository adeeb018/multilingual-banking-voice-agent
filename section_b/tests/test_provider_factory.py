"""Tests for provider selection and provider-independent NLU service wiring."""

import pytest

from app.nlu.gemini_client import GeminiClient
from app.nlu.openrouter_client import OpenRouterClient
from app.nlu.provider_factory import create_nlu_provider
from app.nlu.service import NLUService
from app.settings import Settings


def test_factory_selects_gemini_provider() -> None:
    config = Settings(_env_file=None, nlu_provider="gemini", gemini_api_key="fake")

    provider = create_nlu_provider(config)

    assert isinstance(provider, GeminiClient)


def test_factory_selects_openrouter_provider() -> None:
    config = Settings(
        _env_file=None,
        nlu_provider="openrouter",
        openrouter_api_key="fake",
    )

    provider = create_nlu_provider(config)

    assert isinstance(provider, OpenRouterClient)
    assert provider.model == "openrouter/free"


def test_nlu_service_uses_injected_provider() -> None:
    class Provider:
        async def generate_json(self, nlu_input: object) -> str:
            return "{}"

    provider = Provider()
    service = NLUService(provider_client=provider)

    assert service._provider_client is provider


def test_invalid_provider_is_rejected_by_settings() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, nlu_provider="unsupported")
