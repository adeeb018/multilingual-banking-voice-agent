"""Mocked tests for the OpenRouter provider implementation."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from app.nlu.errors import (
    NLUConfigurationError,
    NLUInvalidOutputError,
    NLUNetworkError,
    NLURateLimitError,
    NLUTimeoutError,
)
from app.nlu.openrouter_client import OPENROUTER_BASE_URL, OpenRouterClient
from app.nlu.schemas import NLUInput, NLUResult
from app.settings import Settings


def make_input() -> NLUInput:
    return NLUInput(
        transcript="Hello",
        detected_language="en",
        workflow_context={"current_step": "awaiting_transcript"},
    )


def make_response(content: Any) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class FakeCompletions:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


def make_sdk(completions: FakeCompletions) -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
    )


def test_openrouter_requests_structured_json_and_returns_content() -> None:
    completions = FakeCompletions(make_response('{"intent":"UNKNOWN"}'))
    client = OpenRouterClient(
        api_key=SecretStr("test-secret-key"),
        model="test/openrouter-model",
        timeout_seconds=6.5,
        sdk_client=make_sdk(completions),
    )

    content = asyncio.run(client.generate_json(make_input()))

    assert content == '{"intent":"UNKNOWN"}'
    assert completions.kwargs is not None
    request = completions.kwargs
    assert request["model"] == "test/openrouter-model"
    assert request["timeout"] == 6.5
    assert request["messages"][0]["role"] == "system"
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    schema = response_format["json_schema"]
    assert schema["name"] == "NLUResult"
    assert schema["strict"] is True
    requested_schema = schema["schema"]
    generated_schema = NLUResult.model_json_schema()
    assert requested_schema["properties"] == generated_schema["properties"]
    assert set(requested_schema["required"]) == set(requested_schema["properties"])
    assert requested_schema["additionalProperties"] is False
    entities_schema = requested_schema["$defs"]["NLUEntities"]
    assert set(entities_schema["required"]) == set(entities_schema["properties"])
    assert entities_schema["additionalProperties"] is False
    assert request["extra_body"] == {"provider": {"require_parameters": True}}


def test_missing_openrouter_api_key_raises_configuration_error() -> None:
    client = OpenRouterClient(api_key="", sdk_client=object())

    with pytest.raises(NLUConfigurationError) as error:
        asyncio.run(client.generate_json(make_input()))

    assert "OPENROUTER_API_KEY" in str(error.value)
    assert "test-secret-key" not in str(error.value)


def test_empty_or_incomplete_response_raises_invalid_output() -> None:
    for response in (make_response(None), SimpleNamespace(choices=[])):
        client = OpenRouterClient(api_key="injected", sdk_client=make_sdk(FakeCompletions(response)))
        with pytest.raises(NLUInvalidOutputError):
            asyncio.run(client.generate_json(make_input()))


class APITimeoutError(Exception):
    pass


class RateLimitError(Exception):
    status_code = 429


class APIConnectionError(Exception):
    pass


class AuthenticationError(Exception):
    status_code = 401


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (APITimeoutError("timeout"), NLUTimeoutError),
        (RateLimitError("rate limit"), NLURateLimitError),
        (APIConnectionError("offline"), NLUNetworkError),
        (AuthenticationError("invalid key test-secret-key"), NLUConfigurationError),
    ],
)
def test_openrouter_maps_api_errors_without_leaking_keys(
    error: Exception,
    expected: type[Exception],
) -> None:
    client = OpenRouterClient(
        api_key="test-secret-key",
        sdk_client=make_sdk(FakeCompletions(error=error)),
    )

    with pytest.raises(expected) as caught:
        asyncio.run(client.generate_json(make_input()))

    assert "test-secret-key" not in str(caught.value)


def test_openrouter_settings_and_sdk_client_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Settings(
        _env_file=None,
        openrouter_api_key="settings-secret",
        openrouter_model="settings/model",
        openrouter_timeout_seconds=9,
    )
    created: dict[str, Any] = {}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            created.update(kwargs)

    import openai

    monkeypatch.setattr(openai, "AsyncOpenAI", FakeAsyncOpenAI)
    client = OpenRouterClient(settings_override=config)
    sdk_client = client._get_sdk_client()

    assert isinstance(config.openrouter_api_key, SecretStr)
    assert sdk_client is not None
    assert created == {
        "api_key": "settings-secret",
        "base_url": OPENROUTER_BASE_URL,
        "timeout": 9,
    }
    assert client.model == "settings/model"
    assert client.timeout_seconds == 9
