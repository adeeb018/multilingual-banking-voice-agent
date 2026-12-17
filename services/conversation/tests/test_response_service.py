"""Unit tests for localized response lookup and safe template rendering."""

import json
from pathlib import Path

import pytest

from app.response import (
    ResponseNotFoundError,
    ResponseService,
)
from app.response.template_responses import ResponseKey


@pytest.fixture

def response_service() -> ResponseService:
    return ResponseService()


def test_english_response_retrieval(response_service: ResponseService) -> None:
    response = response_service.get_response(ResponseKey.GREETING, "en")

    assert response.language == "en"
    assert response.text == "Hello! Welcome to AU Bank. How can I help you today?"


@pytest.mark.parametrize(
    ("language", "expected_fragment"),
    [
        ("ml", "നമസ്കാരം"),
        ("hi", "नमस्ते"),
        ("hinglish", "Namaste"),
    ],
)
def test_supported_language_response_retrieval(
    response_service: ResponseService,
    language: str,
    expected_fragment: str,
) -> None:
    response = response_service.get_response("greeting", language)

    assert response.language == language
    assert expected_fragment in response.text


def test_all_supported_catalogs_have_the_initial_response_keys() -> None:
    translations_dir = (
        Path(__file__).resolve().parents[1] / "app" / "response" / "translations"
    )
    expected_keys = {
        "greeting",
        "clarification",
        "ask_card_last_four",
        "ask_confirmation",
        "confirmation_clarification",
        "ask_card_type_or_last_four",
        "workflow_switch_confirmation",
        "workflow_switch_clarification",
        "workflow_switch_accepted",
        "workflow_switch_rejected",
        "confirmation_recorded",
        "local_cancellation_notice",
        "action_success",
        "action_failure",
        "kb_unavailable",
        "personal_data_unavailable",
        "workflow_unavailable",
        "human_transfer",
        "unknown_intent",
        "security_warning",
        "ask_mobile_number",
        "invalid_mobile_number",
        "mobile_not_recognized",
        "identification_success",
        "identity_conflict",
        "verification_locked",
        "session_not_found",
        "control_unavailable",
    }

    for language in ("en", "ml", "hi", "hinglish"):
        catalog = json.loads(
            (translations_dir / f"{language}.json").read_text(encoding="utf-8")
        )
        assert set(catalog) == expected_keys


def test_missing_translation_falls_back_to_english() -> None:
    service = ResponseService(
        {
            "en": {"clarification": "Please clarify."},
            "ml": {},
        }
    )

    response = service.get_response("clarification", "ml")

    assert response == ("Please clarify.", "en")


def test_missing_response_key_raises_clear_lookup_error(
    response_service: ResponseService,
) -> None:
    with pytest.raises(ResponseNotFoundError, match="not_a_response"):
        response_service.get_response("not_a_response", "hi")


def test_dynamic_placeholder_substitution(response_service: ResponseService) -> None:
    response = response_service.get_response(
        "ask_confirmation",
        "en",
        action="blocking your debit card",
    )

    assert response.language == "en"
    assert response.text == "Would you like me to continue with blocking your debit card?"


def test_missing_placeholder_uses_safe_localized_default(
    response_service: ResponseService,
) -> None:
    response = response_service.get_response("ask_confirmation", "hi")

    assert response.language == "hi"
    assert "{action}" not in response.text
    assert "इस अनुरोध" in response.text


def test_missing_unknown_placeholder_does_not_leak_placeholder_syntax() -> None:
    service = ResponseService(
        {
            "en": {"clarification": "Please tell me about {topic}."},
        }
    )

    response = service.get_response("clarification", "en")

    assert response.text == "Please tell me about ."
    assert "{topic}" not in response.text


def test_unsupported_language_falls_back_to_english(
    response_service: ResponseService,
) -> None:
    response = response_service.get_response("greeting", "fr")

    assert response.language == "en"
    assert response.text.startswith("Hello!")


def test_malformed_localized_template_falls_back_to_english() -> None:
    service = ResponseService(
        {
            "en": {"clarification": "Please clarify your request."},
            "ml": {"clarification": "ക്ഷമിക്കണം {unclosed"},
        }
    )

    response = service.get_response("clarification", "ml")

    assert response.language == "en"
    assert response.text == "Please clarify your request."


def test_malformed_english_template_uses_safe_emergency_response() -> None:
    service = ResponseService({"en": {"clarification": "Please clarify {"}})

    response = service.get_response("clarification", "en")

    assert response.language == "en"
    assert "{" not in response.text
    assert "format" not in response.text.lower()


def test_unsafe_format_expression_uses_english_fallback() -> None:
    service = ResponseService(
        {
            "en": {"clarification": "Please clarify safely."},
            "hi": {"clarification": "{customer.name}"},
        }
    )

    response = service.get_response("clarification", "hi", customer={"name": "x"})

    assert response.language == "en"
    assert response.text == "Please clarify safely."


def test_missing_locale_catalog_and_key_uses_english_fallback(
    tmp_path: Path,
) -> None:
    (tmp_path / "en.json").write_text(
        '{"greeting": "Hello there."}',
        encoding="utf-8",
    )
    service = ResponseService(translations_dir=tmp_path)

    response = service.get_response("greeting", "ml")

    assert response == ("Hello there.", "en")
