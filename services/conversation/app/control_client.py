"""Asynchronous HTTP client for the Section C Control API."""

import asyncio
import logging
import time
import re
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from contracts import (
    AuditLayer,
    AuditRecord,
    AuthLevel,
    ControlRequest,
    ControlResponse,
)

from app.sanitization import (
    contains_explicit_credential,
    redact_mobile_numbers,
    sanitize_text,
)
from app.settings import Settings, settings
from app.timing import log_stage_timing

logger = logging.getLogger(__name__)

_FORBIDDEN_AUDIT_PARAM_KEYS = frozenset(
    {
        "pin",
        "tpin",
        "mpin",
        "otp",
        "cvv",
        "cvc",
        "password",
        "passcode",
        "secret",
        "token",
        "digits",
        "dtmf",
        "card_number",
        "account_number",
    }
)
_SAFE_ERROR_DETAILS = frozenset(
    {
        "unknown_session",
        "SessionExists",
        "IdentityConflict",
        "control_records_are_written_by_the_control_layer",
        "bank_unavailable",
        "audit_unavailable",
        "invalid_request",
    }
)


class ControlClientError(Exception):
    """Base controlled exception raised by ControlClient."""

    code = "control_error"


class ControlConfigurationError(ControlClientError):
    """Control API URL or client configuration is missing or invalid."""

    code = "configuration_error"


class ControlConnectionError(ControlClientError):
    """Control service could not be reached due to a network/connection failure."""

    code = "connection_error"


class ControlTimeoutError(ControlClientError):
    """Control service request exceeded the configured timeout."""

    code = "timeout"


class ControlInvalidResponseError(ControlClientError):
    """Control service returned non-JSON or schema-invalid response data."""

    code = "invalid_response"


class ControlHTTPError(ControlClientError):
    """Control service returned an HTTP error status."""

    code = "http_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        detail_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail_code = detail_code


class ControlSessionNotFoundError(ControlHTTPError):
    """Control service reported HTTP 404 for the call session."""

    code = "unknown_session"


class ControlIdentityConflictError(ControlHTTPError):
    """Control service reported HTTP 409 IdentityConflict."""

    code = "identity_conflict"


class ControlServiceUnavailableError(ControlHTTPError):
    """Control service reported HTTP 503 (bank or audit unavailable)."""

    code = "service_unavailable"


class SessionStatus(BaseModel):
    """Mirror of Section C's SessionStatus response payload."""

    model_config = ConfigDict(extra="forbid")

    call_session_id: str
    auth_level: AuthLevel
    identified: bool
    masked_mobile: str | None = None
    verification_locked: bool
    attempts_left: int


class _IdentifyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mobile_no: str


class _CancelActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_session_id: str
    turn_id: str | None = None


class AuditWriteResult(BaseModel):
    """Response returned by Control's POST /audit endpoint."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["written"]


_CREDENTIAL_KEYWORD = re.compile(
    r"\b(?:pin|tpin|mpin|otp|cvv|cvc|password|passcode|secret|token|card)\b",
    flags=re.IGNORECASE,
)


def _normalize_mobile_number(mobile_no: str) -> str:
    if not isinstance(mobile_no, str) or not mobile_no.strip():
        raise ValueError("mobile_no must be a non-empty string.")
    if _CREDENTIAL_KEYWORD.search(mobile_no):
        raise ValueError("Credentials cannot be passed to identify_customer.")
    digits = re.sub(r"\D", "", mobile_no)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9][0-9]{9}", digits):
        raise ValueError("mobile_no must be a 10-digit Indian mobile number.")
    return digits


def _sanitize_audit_record(record: AuditRecord) -> AuditRecord:
    validated = AuditRecord.model_validate(record)
    if validated.layer is not AuditLayer.CONVERSATION:
        raise ValueError("Section B may only submit conversation-layer audit records.")

    for key, value in validated.masked_parameters.items():
        if key.strip().lower() in _FORBIDDEN_AUDIT_PARAM_KEYS:
            raise ValueError(f"Sensitive parameter key '{key}' is not permitted in audit records.")
        if contains_explicit_credential(value):
            raise ValueError("Sensitive credential values are not permitted in audit records.")

    safe_transcript = sanitize_text(
        redact_mobile_numbers(validated.masked_transcript),
        preserve_amounts=True,
    )
    return validated.model_copy(update={"masked_transcript": safe_transcript})


def _extract_safe_detail_code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    for field in ("detail", "error_code"):
        val = body.get(field)
        if isinstance(val, str) and val in _SAFE_ERROR_DETAILS:
            return val
    return None


class ControlClient:
    """Reusable async HTTP client for Section C's Control API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        settings_override: Settings | None = None,
    ) -> None:
        config = settings_override if settings_override is not None else settings
        raw_url = base_url if base_url is not None else config.control_api_url
        self.base_url = raw_url.strip().rstrip("/") if isinstance(raw_url, str) and raw_url.strip() else None
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else config.control_timeout_seconds
        )
        if self.timeout_seconds <= 0:
            raise ControlConfigurationError("control_timeout_seconds must be positive.")

        self._http_client = http_client
        self._owns_client = http_client is None
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        """Whether a Control API URL or injected HTTP client is configured."""
        return self._http_client is not None or self.base_url is not None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            if not self.base_url:
                raise ControlConfigurationError("CONTROL_API_URL is not configured.")
            self._http_client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            )
            self._owns_client = True
        return self._http_client

    async def aclose(self) -> None:
        """Close the internally managed AsyncClient if one was created."""
        if self._http_client is not None and self._owns_client:
            await self._http_client.aclose()
            self._http_client = None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        expected_status: int = 200,
        json_body: dict[str, object] | None = None,
    ) -> object:
        client = self._get_client()
        try:
            response = await client.request(method, path, json=json_body)
        except httpx.TimeoutException as exc:
            logger.warning("Control API request timed out: %s %s", method, path)
            raise ControlTimeoutError("Control service request timed out.") from exc
        except httpx.TransportError as exc:
            logger.warning(
                "Control API connection error (%s): %s %s",
                type(exc).__name__,
                method,
                path,
            )
            raise ControlConnectionError("Control service could not be reached.") from exc

        if response.status_code != expected_status:
            detail_code = _extract_safe_detail_code(response)
            logger.warning(
                "Control API HTTP error %s (%s): %s %s",
                response.status_code,
                detail_code or "unclassified",
                method,
                path,
            )
            if response.status_code == 404:
                raise ControlSessionNotFoundError(
                    "Control service returned 404.",
                    status_code=response.status_code,
                    detail_code=detail_code,
                )
            if response.status_code == 409:
                raise ControlIdentityConflictError(
                    "Control service returned 409.",
                    status_code=response.status_code,
                    detail_code=detail_code,
                )
            if response.status_code == 503:
                raise ControlServiceUnavailableError(
                    "Control service returned 503.",
                    status_code=response.status_code,
                    detail_code=detail_code,
                )
            raise ControlHTTPError(
                f"Control service returned HTTP {response.status_code}.",
                status_code=response.status_code,
                detail_code=detail_code,
            )

        try:
            return response.json()
        except ValueError as exc:
            logger.warning("Control API returned invalid JSON: %s %s", method, path)
            raise ControlInvalidResponseError("Control service returned invalid JSON.") from exc

    @staticmethod
    def _validate_non_empty(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        return value

    async def get_session_status(self, call_session_id: str) -> SessionStatus:
        """Fetch authoritative session and authentication status from Section C."""
        session_id = self._validate_non_empty(call_session_id, "call_session_id")
        payload = await self._request("GET", f"/sessions/{quote(session_id, safe='')}")
        try:
            return SessionStatus.model_validate(payload)
        except ValidationError as exc:
            raise ControlInvalidResponseError(
                "Control service returned an invalid SessionStatus payload."
            ) from exc

    async def identify_customer(self, call_session_id: str, mobile_no: str) -> SessionStatus:
        """Submit a caller's 10-digit mobile number to Section C for L1 identification."""
        session_id = self._validate_non_empty(call_session_id, "call_session_id")
        normalized_mobile = _normalize_mobile_number(mobile_no)
        body = _IdentifyPayload(mobile_no=normalized_mobile).model_dump(mode="json")
        payload = await self._request(
            "POST",
            f"/sessions/{quote(session_id, safe='')}/identify",
            json_body=body,
        )
        try:
            return SessionStatus.model_validate(payload)
        except ValidationError as exc:
            raise ControlInvalidResponseError(
                "Control service returned an invalid SessionStatus payload."
            ) from exc

    async def submit_control(self, request: ControlRequest) -> ControlResponse:
        """Submit a ControlRequest to Section C and return the authoritative ControlResponse."""
        validated = ControlRequest.model_validate(request)
        started = time.perf_counter()
        outcome = "error"
        try:
            payload = await self._request(
                "POST",
                "/control",
                json_body=validated.model_dump(mode="json"),
            )
            try:
                resp = ControlResponse.model_validate(payload)
            except ValidationError as exc:
                raise ControlInvalidResponseError(
                    "Control service returned an invalid ControlResponse payload."
                ) from exc
            outcome = "success"
            return resp
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except (ControlTimeoutError, TimeoutError):
            outcome = "timeout"
            raise
        finally:
            log_stage_timing(
                stage="control_request",
                operation=validated.operation.value,
                call_session_id=validated.call_session_id,
                turn_id=validated.turn_id,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                outcome=outcome,
            )

    async def cancel_action(
        self,
        call_session_id: str,
        action_id: str,
        *,
        turn_id: str | None = None,
    ) -> ControlResponse:
        """Cancel a staged Section C action when the caller declines or cancels."""
        session_id = self._validate_non_empty(call_session_id, "call_session_id")
        validated_action_id = self._validate_non_empty(action_id, "action_id")
        if turn_id is not None:
            self._validate_non_empty(turn_id, "turn_id")
        body = _CancelActionPayload(
            call_session_id=session_id,
            turn_id=turn_id,
        ).model_dump(mode="json", exclude_none=True)
        payload = await self._request(
            "POST",
            f"/actions/{quote(validated_action_id, safe='')}/cancel",
            json_body=body,
        )
        try:
            return ControlResponse.model_validate(payload)
        except ValidationError as exc:
            raise ControlInvalidResponseError(
                "Control service returned an invalid ControlResponse payload."
            ) from exc

    async def write_audit(self, record: AuditRecord) -> AuditWriteResult:
        """Submit a sanitized conversation-layer AuditRecord to Section C."""
        safe_record = _sanitize_audit_record(record)
        payload = await self._request(
            "POST",
            "/audit",
            expected_status=201,
            json_body=safe_record.model_dump(mode="json"),
        )
        try:
            return AuditWriteResult.model_validate(payload)
        except ValidationError as exc:
            raise ControlInvalidResponseError(
                "Control service returned an invalid audit write response."
            ) from exc


control_client = ControlClient()
