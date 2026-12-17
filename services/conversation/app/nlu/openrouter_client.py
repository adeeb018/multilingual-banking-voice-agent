"""Async OpenRouter client using the official OpenAI Python SDK."""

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


class OpenRouterClient:
    """Request Pydantic-schema-constrained output from OpenRouter asynchronously."""

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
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
        self._sdk_client = sdk_client

    async def generate_json(self, nlu_input: NLUInput) -> str:
        """Request structured JSON and return the assistant message content."""
        return await self.generate_structured(
            system_instruction=SYSTEM_INSTRUCTIONS,
            user_content=nlu_input.model_dump_json(),
            response_model=NLUResult,
            schema_name="NLUResult",
        )

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        user_content: str,
        response_model: type[BaseModel],
        schema_name: str,
    ) -> str:
        """Request strict schema-constrained JSON using the configured OpenRouter client."""
        if not self._api_key:
            raise NLUConfigurationError("OPENROUTER_API_KEY is not configured.")

        try:
            client = self._get_sdk_client()
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": _strict_json_schema(response_model),
                    },
                },
                extra_body={"provider": {"require_parameters": True}},
                timeout=self.timeout_seconds,
            )
        except NLUServiceError:
            raise
        except Exception as exc:
            _raise_controlled_api_error(exc)

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise NLUInvalidOutputError(
                "OpenRouter returned an incomplete response."
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise NLUInvalidOutputError("OpenRouter returned empty NLU output.")
        return content

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise NLUConfigurationError(
                    "Install the openai package to enable OpenRouter NLU."
                ) from exc
            self._sdk_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=OPENROUTER_BASE_URL,
                timeout=self.timeout_seconds,
            )
        return self._sdk_client


def _raise_controlled_api_error(error: Exception) -> None:
    """Map OpenAI SDK errors to safe provider-independent NLU exceptions."""
    error_name = type(error).__name__.lower()
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    message = str(error).lower()

    if "timeout" in error_name or "timed out" in message:
        raise NLUTimeoutError("OpenRouter request timed out.") from error
    if status_code == 429 or code == 429 or "rate limit" in message or "quota" in message:
        raise NLURateLimitError("OpenRouter rate limit was reached.") from error
    if status_code in {401, 403}:
        raise NLUConfigurationError("OpenRouter rejected the configured API key.") from error
    raise NLUNetworkError("OpenRouter request failed.") from error


def _strict_json_schema(schema_model: type[BaseModel] = NLUResult) -> dict[str, Any]:
    """Make Pydantic's generated schema conform to strict JSON-schema rules."""
    schema = schema_model.model_json_schema()

    def require_all_properties(node: dict[str, Any]) -> None:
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
    return schema
