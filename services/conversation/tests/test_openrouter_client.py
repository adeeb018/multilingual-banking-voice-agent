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
    assert request["max_tokens"] == 1024
    assert request["timeout"] == 6.5
    assert request["messages"][0]["role"] == "system"
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    schema = response_format["json_schema"]
    assert schema["name"] == "NLUResult"
    assert schema["strict"] is True
    requested_schema = schema["schema"]
    generated_schema = NLUResult.model_json_schema()
    expected_props = dict(generated_schema["properties"])
    expected_props["semantic"] = {"$ref": "#/$defs/SemanticContextHints"}
    assert requested_schema["properties"] == expected_props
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


class PaymentRequiredError(Exception):
    status_code = 402


class InFlightBudgetError(Exception):
    status_code = 402

    def __init__(self, message: str, *, body: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.body = body


class APIConnectionError(Exception):
    pass


class AuthenticationError(Exception):
    status_code = 401


@pytest.mark.parametrize(
    ("error", "expected", "expected_status"),
    [
        (APITimeoutError("timeout secret-key"), NLUTimeoutError, None),
        (RateLimitError("rate limit secret-key"), NLURateLimitError, 429),
        (
            InFlightBudgetError(
                "This request would exceed your available credits given your current in-flight requests. Retry after in-flight requests settle, or add credits. test-secret-key",
                body={
                    "error": {
                        "code": 402,
                        "message": "This request would exceed your available credits given your current in-flight requests. Retry after in-flight requests settle, or add credits.",
                        "metadata": {"reason": "in_flight_budget_exhausted"},
                    }
                },
            ),
            NLURateLimitError,
            402,
        ),
        (
            PaymentRequiredError("Insufficient credits. Please add credits. test-secret-key"),
            NLUConfigurationError,
            402,
        ),
        (
            InFlightBudgetError(
                "Quota exceeded for account test-secret-key",
                body={
                    "error": {
                        "code": 402,
                        "message": "Insufficient credits. This account never purchased credits.",
                        "metadata": {"reason": "insufficient_credits"},
                    }
                },
            ),
            NLUConfigurationError,
            402,
        ),
        (APIConnectionError("offline"), NLUNetworkError, None),
        (AuthenticationError("invalid key test-secret-key"), NLUConfigurationError, 401),
    ],
)
def test_openrouter_maps_api_errors_without_leaking_keys(
    error: Exception,
    expected: type[Exception],
    expected_status: int | None,
) -> None:
    client = OpenRouterClient(
        api_key="test-secret-key",
        sdk_client=make_sdk(FakeCompletions(error=error)),
    )

    with pytest.raises(expected) as caught:
        asyncio.run(client.generate_json(make_input()))

    assert "test-secret-key" not in str(caught.value)
    assert getattr(caught.value, "provider", None) == "openrouter"
    assert getattr(caught.value, "http_status", None) == expected_status


def test_openrouter_custom_max_tokens_override() -> None:
    completions = FakeCompletions(make_response('{"intent":"UNKNOWN"}'))
    client = OpenRouterClient(
        api_key="test-key",
        max_tokens=512,
        sdk_client=make_sdk(completions),
    )

    asyncio.run(
        client.generate_structured(
            system_instruction="sys",
            user_content="{}",
            response_model=NLUResult,
            schema_name="NLUResult",
        )
    )
    assert completions.kwargs is not None
    assert completions.kwargs["max_tokens"] == 512

    asyncio.run(
        client.generate_structured(
            system_instruction="sys",
            user_content="{}",
            response_model=NLUResult,
            schema_name="NLUResult",
            max_tokens=768,
        )
    )
    assert completions.kwargs["max_tokens"] == 768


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


def test_openrouter_outer_asyncio_wait_for_timeout_and_cancellation() -> None:
    import asyncio
    import pytest
    from app.nlu.errors import NLUTimeoutError
    from app.nlu.schemas import NLUResult

    class _SlowCompletions:
        async def create(self, **kwargs: Any) -> Any:
            await asyncio.sleep(0.2)
            return None

    class _SlowSDK:
        class chat:
            completions = _SlowCompletions()

    client = OpenRouterClient(
        api_key="sk-test",
        model="test/model",
        timeout_seconds=0.02,
        sdk_client=_SlowSDK(),
    )

    with pytest.raises(NLUTimeoutError) as exc_info:
        asyncio.run(
            client.generate_structured(
                system_instruction="sys",
                user_content="hi",
                response_model=NLUResult,
                schema_name="NLUResult",
            )
        )
    assert getattr(exc_info.value, "provider", None) == "openrouter"

    async def _cancel_during_call() -> None:
        slow_client = OpenRouterClient(
            api_key="sk-test",
            model="test/model",
            timeout_seconds=5.0,
            sdk_client=_SlowSDK(),
        )
        task = asyncio.create_task(
            slow_client.generate_structured(
                system_instruction="sys",
                user_content="hi",
                response_model=NLUResult,
                schema_name="NLUResult",
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_cancel_during_call())
