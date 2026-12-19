"""Async Google Gen AI client wrapper with bounded request timeouts."""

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


class GeminiClient:
    """Call Gemini's async structured-output API and return its raw JSON text."""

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
        configured_api_key = api_key if api_key is not None else config.gemini_api_key
        self._api_key = (
            configured_api_key.get_secret_value()
            if isinstance(configured_api_key, SecretStr)
            else configured_api_key
        )
        self.model = model if model is not None else config.gemini_model
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else config.gemini_timeout_seconds
        )
        self._sdk_client = sdk_client

    async def generate_json(self, nlu_input: NLUInput) -> str:
        """Generate schema-constrained JSON asynchronously using Gemini."""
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
        """Generate schema-constrained JSON asynchronously using the configured Gemini client."""
        del schema_name
        if not self._api_key:
            raise NLUConfigurationError("GEMINI_API_KEY is not configured.")

        try:
            sdk_client = self._get_sdk_client()
            from google.genai import types

            response = await asyncio.wait_for(
                sdk_client.aio.models.generate_content(
                    model=self.model,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=response_model,
                        http_options=types.HttpOptions(
                            timeout=int(self.timeout_seconds * 1000)
                        ),
                    ),
                ),
                timeout=self.timeout_seconds,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise NLUTimeoutError("Gemini request timed out.") from exc
        except NLUServiceError:
            raise
        except Exception as exc:
            if _is_timeout(exc):
                raise NLUTimeoutError("Gemini request timed out.") from exc
            if _is_rate_limit(exc):
                raise NLURateLimitError("Gemini rate limit was reached.") from exc
            raise NLUNetworkError("Gemini request failed.") from exc

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise NLUInvalidOutputError("Gemini returned empty NLU output.")
        return text

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise NLUConfigurationError(
                    "Install the google-genai package to enable Gemini NLU."
                ) from exc
            self._sdk_client = genai.Client(api_key=self._api_key)
        return self._sdk_client


def _is_rate_limit(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    message = str(error).lower()
    return (
        status_code == 429
        or code == 429
        or "429" in message
        or "rate limit" in message
        or "quota" in message
    )


def _is_timeout(error: Exception) -> bool:
    error_name = type(error).__name__.lower()
    message = str(error).lower()
    return "timeout" in error_name or "timed out" in message
