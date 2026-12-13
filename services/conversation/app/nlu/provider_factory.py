"""Select the configured NLU provider implementation."""

from app.nlu.errors import NLUConfigurationError
from app.nlu.gemini_client import GeminiClient
from app.nlu.openrouter_client import OpenRouterClient
from app.nlu.provider import NLUProvider
from app.settings import Settings, settings


def create_nlu_provider(config: Settings | None = None) -> NLUProvider:
    """Construct the configured provider without making a network request."""
    selected_settings = config if config is not None else settings
    if selected_settings.nlu_provider == "gemini":
        return GeminiClient(settings_override=selected_settings)
    if selected_settings.nlu_provider == "openrouter":
        return OpenRouterClient(settings_override=selected_settings)
    raise NLUConfigurationError("Configured NLU_PROVIDER is not supported.")
