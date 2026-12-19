"""Load and safely render localized response templates."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from string import Formatter
from typing import NamedTuple

from app.response.template_responses import (
    DEFAULT_ACTION_DESCRIPTIONS,
    DEFAULT_CURRENT_REQUEST_DESCRIPTIONS,
    EMERGENCY_RESPONSE,
    ResponseKey,
    SUPPORTED_LANGUAGES,
)

_TRANSLATIONS_DIR = Path(__file__).resolve().parent / "translations"
_SIMPLE_FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class LocalizedResponse(NamedTuple):
    """Rendered response text and the language used for its template."""

    text: str
    language: str


class ResponseNotFoundError(KeyError):
    """Raised when a response key is absent from English and all translations."""


class ResponseCatalogError(RuntimeError):
    """Raised when a translation file cannot be loaded as a response catalog."""


class ResponseService:
    """Retrieve localized responses with English fallback and safe formatting."""

    def __init__(
        self,
        translations: Mapping[str, Mapping[str, str]] | None = None,
        *,
        translations_dir: Path | None = None,
    ) -> None:
        if translations is not None:
            self._translations = {
                language: dict(catalog) for language, catalog in translations.items()
            }
        else:
            self._translations = self._load_translations(
                translations_dir if translations_dir is not None else _TRANSLATIONS_DIR
            )

    def get_response(
        self,
        key: str | ResponseKey,
        language: str,
        **kwargs: object,
    ) -> LocalizedResponse:
        """Return a localized response and actual language used.

        Unsupported languages, unavailable localized keys, and malformed
        localized templates fall back to English. Missing interpolation values
        use localized generic wording for ``action`` and empty text otherwise.
        A malformed English template uses a fixed safe English emergency reply.
        """
        response_key = key.value if isinstance(key, ResponseKey) else key
        english_catalog = self._translations.get("en", {})
        english_template = english_catalog.get(response_key)
        if english_template is None:
            raise ResponseNotFoundError(response_key)
        if not isinstance(english_template, str):
            english_template = None

        selected_language = language if language in SUPPORTED_LANGUAGES else "en"
        selected_template = self._translations.get(selected_language, {}).get(
            response_key
        )
        if not isinstance(selected_template, str):
            selected_template = None

        if selected_template is not None:
            rendered = self._render(selected_template, selected_language, kwargs)
            if rendered is not None:
                return LocalizedResponse(rendered, selected_language)

        if english_template is not None:
            rendered_english = self._render(english_template, "en", kwargs)
            if rendered_english is not None:
                return LocalizedResponse(rendered_english, "en")

        return LocalizedResponse(EMERGENCY_RESPONSE, "en")

    @staticmethod
    def _render(
        template: str,
        language: str,
        values: Mapping[str, object],
    ) -> str | None:
        formatter = Formatter()
        try:
            parsed_fields = list(formatter.parse(template))
            safe_values: dict[str, object] = {}
            for _, field_name, format_spec, conversion in parsed_fields:
                if field_name is None:
                    continue
                if (
                    not _SIMPLE_FIELD_NAME.fullmatch(field_name)
                    or format_spec
                    or conversion
                ):
                    return None
                if field_name in safe_values:
                    continue
                value = values.get(field_name)
                if value is None:
                    defaults = {
                        "action": DEFAULT_ACTION_DESCRIPTIONS,
                        "current_request": DEFAULT_CURRENT_REQUEST_DESCRIPTIONS,
                        "target_request": {
                            "en": "another request",
                            "ml": "മറ്റൊരു അഭ്യർത്ഥന",
                            "hi": "दूसरा अनुरोध",
                            "hinglish": "another request",
                        },
                    }
                    value = defaults.get(field_name, {}).get(language, "")
                if type(value) not in (str, int, float, bool):
                    value = ""
                safe_values[field_name] = value
            return formatter.vformat(template, (), safe_values)
        except (IndexError, KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _load_translations(
        translations_dir: Path,
    ) -> dict[str, dict[str, str]]:
        translations: dict[str, dict[str, str]] = {}
        for language in SUPPORTED_LANGUAGES:
            file_path = translations_dir / f"{language}.json"
            try:
                with file_path.open(encoding="utf-8") as file:
                    catalog = json.load(file)
            except FileNotFoundError:
                # Missing locale catalog is handled through the English fallback.
                continue
            except (OSError, json.JSONDecodeError) as exc:
                raise ResponseCatalogError(
                    f"Could not load response catalog for language '{language}'."
                ) from exc

            if not isinstance(catalog, dict) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in catalog.items()
            ):
                raise ResponseCatalogError(
                    f"Response catalog for language '{language}' must map strings to strings."
                )
            translations[language] = catalog

        if "en" not in translations:
            raise ResponseCatalogError("The English response catalog is required.")
        return translations


response_service = ResponseService()
