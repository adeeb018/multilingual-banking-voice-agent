"""Async OpenRouter client using the official OpenAI Python SDK."""

import asyncio
from typing import Any

from pydantic import BaseModel, SecretStr

from app.nlu.errors import (
    NLUConfigurationError,
    NLUInvalidOutputError,
    NLUNetworkError,
    NLURateLimitError,
    NLUServiceError,
    NLUTimeoutError,
)
from app.nlu.prompts import SYSTEM_INSTRUCTIONS
from app.nlu.schemas import NLUInput, NLUResult
from app.settings import Settings, settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TOKENS = 1024


def _attach_error_context(
    error: NLUServiceError,
    *,
    http_status: int | None = None,
) -> NLUServiceError:
    """Attach safe, non-secret provider diagnostics onto an NLUServiceError."""
    setattr(error, "provider", "openrouter")
    setattr(error, "http_status", http_status)
    return error


class OpenRouterClient:
    """Request Pydantic-schema-constrained output from OpenRouter asynchronously."""

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        sdk_client: Any | None = None,
        settings_override: Settings | None = None,
    ) -> None:
        config = settings_override if settings_override is not None else settings
        configured_key = (
            api_key if api_key is not None else config.openrouter_api_key
        )
        self._api_key = (
            configured_key.get_secret_value()
            if isinstance(configured_key, SecretStr)
            else configured_key
        )
        self.model = model if model is not None else config.openrouter_model
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else config.openrouter_timeout_seconds
        )
        self.max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        self._sdk_client = sdk_client

    async def generate_json(self, nlu_input: NLUInput) -> str:
        """Request structured JSON and return the assistant message content."""
        return await self.generate_structured(
            system_instruction=SYSTEM_INSTRUCTIONS,
            user_content=nlu_input.model_dump_json(),
            response_model=NLUResult,
            schema_name="NLUResult",
            required_non_null_fields=("semantic",),
        )

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        user_content: str,
        response_model: type[BaseModel],
        schema_name: str,
        max_tokens: int | None = None,
        required_non_null_fields: tuple[str, ...] = (),
    ) -> str:
        """Request strict schema-constrained JSON using the configured OpenRouter client."""
        if not self._api_key:
            raise _attach_error_context(
                NLUConfigurationError("OPENROUTER_API_KEY is not configured.")
            )

        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if effective_max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")

        try:
            client = self._get_sdk_client()
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=effective_max_tokens,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": True,
                            "schema": _strict_json_schema(
                                response_model,
                                required_non_null_fields=required_non_null_fields,
                            ),
                        },
                    },
                    extra_body={"provider": {"require_parameters": True}},
                    timeout=self.timeout_seconds,
                ),
                timeout=self.timeout_seconds,
            )
        except TimeoutError as exc:
            raise _attach_error_context(
                NLUTimeoutError("OpenRouter request timed out.")
            ) from exc
        except NLUServiceError:
            raise
        except Exception as exc:
            _raise_controlled_api_error(exc)

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise _attach_error_context(
                NLUInvalidOutputError("OpenRouter returned an incomplete response.")
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise _attach_error_context(
                NLUInvalidOutputError("OpenRouter returned empty NLU output.")
            )
        return content

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise _attach_error_context(
                    NLUConfigurationError(
                        "Install the openai package to enable OpenRouter NLU."
                    )
                ) from exc
            self._sdk_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=OPENROUTER_BASE_URL,
                timeout=self.timeout_seconds,
            )
        return self._sdk_client


def _extract_http_status(error: Exception) -> int | None:
    """Return a valid HTTP status code from an OpenAI SDK or test exception."""
    for candidate in (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
        getattr(error, "code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and 100 <= candidate <= 599:
            return candidate

    body = getattr(error, "body", None)
    if isinstance(body, dict):
        nested = body.get("error")
        if isinstance(nested, dict):
            nested_code = nested.get("code")
            if (
                isinstance(nested_code, int)
                and not isinstance(nested_code, bool)
                and 100 <= nested_code <= 599
            ):
                return nested_code
    return None


def _is_temporary_in_flight_budget_402(error: Exception) -> bool:
    """Return True when an OpenRouter 402 indicates temporary in-flight throttling."""
    body = getattr(error, "body", None)
    reason = ""
    body_message = ""
    if isinstance(body, dict):
        nested = body.get("error")
        if isinstance(nested, dict):
            metadata = nested.get("metadata")
            if isinstance(metadata, dict):
                raw_reason = metadata.get("reason")
                if isinstance(raw_reason, str):
                    reason = raw_reason.strip().lower()
            raw_msg = nested.get("message")
            if isinstance(raw_msg, str):
                body_message = raw_msg.strip().lower()

    if reason == "in_flight_budget_exhausted":
        return True

    combined = f"{body_message} {str(error).lower()}"
    if "insufficient credits" in combined or "never purchased credits" in combined:
        return False
    return "in_flight_budget_exhausted" in combined or (
        "in-flight" in combined and "retry after" in combined
    )


def _raise_controlled_api_error(error: Exception) -> None:
    """Map OpenAI SDK errors to safe provider-independent NLU exceptions."""
    error_name = type(error).__name__.lower()
    status_code = _extract_http_status(error)
    message = str(error).lower()

    if "timeout" in error_name or "timed out" in message:
        raise _attach_error_context(
            NLUTimeoutError("OpenRouter request timed out."),
            http_status=status_code,
        ) from error
    if status_code in {401, 403}:
        raise _attach_error_context(
            NLUConfigurationError("OpenRouter rejected the configured API key."),
            http_status=status_code,
        ) from error
    if status_code == 402:
        if _is_temporary_in_flight_budget_402(error):
            raise _attach_error_context(
                NLURateLimitError("OpenRouter in-flight budget limit was reached."),
                http_status=status_code,
            ) from error
        raise _attach_error_context(
            NLUConfigurationError("OpenRouter credits are exhausted or unavailable."),
            http_status=status_code,
        ) from error
    if status_code == 429 or "rate limit" in message or "quota" in message:
        raise _attach_error_context(
            NLURateLimitError("OpenRouter rate limit was reached."),
            http_status=status_code,
        ) from error
    raise _attach_error_context(
        NLUNetworkError("OpenRouter request failed."),
        http_status=status_code,
    ) from error


def _strict_json_schema(
    schema_model: type[BaseModel] = NLUResult,
    *,
    required_non_null_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Make Pydantic's generated schema conform to strict JSON-schema rules.

    Fields listed in ``required_non_null_fields`` have ``{"type": "null"}`` unwrapped
    from their ``anyOf`` union so providers like OpenAI/OpenRouter always emit the
    structured object while keeping Python model defaults backward-compatible.
    """
    schema = schema_model.model_json_schema()

    def require_all_properties(node: dict[str, Any]) -> None:
        # OpenAI/Azure strict JSON schema rejects sibling keywords (e.g. "default") on "$ref" nodes.
        if "$ref" in node and "default" in node:
            node.pop("default", None)
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["required"] = list(properties)
            node["additionalProperties"] = False
            for property_schema in properties.values():
                if isinstance(property_schema, dict):
                    require_all_properties(property_schema)

        for definition in node.get("$defs", {}).values():
            if isinstance(definition, dict):
                require_all_properties(definition)

        for keyword in ("anyOf", "oneOf", "allOf"):
            for branch in node.get(keyword, []):
                if isinstance(branch, dict):
                    require_all_properties(branch)

        items = node.get("items")
        if isinstance(items, dict):
            require_all_properties(items)

    require_all_properties(schema)

    root_props = schema.get("properties")
    if isinstance(root_props, dict):
        for field_name in required_non_null_fields:
            field_schema = root_props.get(field_name)
            if isinstance(field_schema, dict) and isinstance(field_schema.get("anyOf"), list):
                non_null = [
                    branch
                    for branch in field_schema["anyOf"]
                    if not (isinstance(branch, dict) and branch.get("type") == "null")
                ]
                if len(non_null) == 1:
                    unwrapped = dict(non_null[0])
                    unwrapped.pop("default", None)
                    root_props[field_name] = unwrapped

    return schema
