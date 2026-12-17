"""Mocked HTTP unit tests for Section B's ControlClient."""

import asyncio
import json
import logging
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from contracts import (
    AuditLayer,
    AuditRecord,
    AuthLevel,
    Channel,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    Requirement,
)

from app.control_client import (
    AuditWriteResult,
    ControlClient,
    ControlConfigurationError,
    ControlConnectionError,
    ControlHTTPError,
    ControlIdentityConflictError,
    ControlInvalidResponseError,
    ControlServiceUnavailableError,
    ControlSessionNotFoundError,
    ControlTimeoutError,
    SessionStatus,
)
from app.settings import Settings


def _make_client(
    handler,
    *,
    base_url: str = "http://control.test",
    timeout_seconds: float = 5.0,
) -> tuple[ControlClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def transport_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = ControlClient(
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        transport=httpx.MockTransport(transport_handler),
    )
    return client, requests


def test_settings_load_control_api_url_and_timeout() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.control_api_url is None
    assert defaults.control_timeout_seconds == 10.0

    configured = Settings(
        _env_file=None,
        control_api_url="http://127.0.0.1:8001",
        control_timeout_seconds=12.5,
    )
    assert configured.control_api_url == "http://127.0.0.1:8001"
    assert configured.control_timeout_seconds == 12.5

    with pytest.raises(ValueError):
        Settings(_env_file=None, control_timeout_seconds=0)


def test_missing_control_api_url_raises_configuration_error() -> None:
    client = ControlClient(settings_override=Settings(_env_file=None))

    with pytest.raises(ControlConfigurationError):
        asyncio.run(client.get_session_status("CS-1"))


def test_http_client_is_reused_across_requests_and_closed_cleanly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "call_session_id": "CS-1",
                "auth_level": "L0",
                "identified": False,
                "masked_mobile": None,
                "verification_locked": False,
                "attempts_left": 3,
            },
        )

    client, _ = _make_client(handler)

    async def run() -> None:
        await client.get_session_status("CS-1")
        first_http = client._http_client
        await client.get_session_status("CS-1")
        assert client._http_client is first_http
        await client.aclose()
        assert client._http_client is None

    asyncio.run(run())


def test_get_session_status_success_and_url_encoding() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "call_session_id": "CS/1",
                "auth_level": "L1",
                "identified": True,
                "masked_mobile": "71XXXXXX69",
                "verification_locked": False,
                "attempts_left": 3,
            },
        )

    client, requests = _make_client(handler)
    status = asyncio.run(client.get_session_status("CS/1"))

    assert isinstance(status, SessionStatus)
    assert status.call_session_id == "CS/1"
    assert status.auth_level is AuthLevel.L1_IDENTIFIED
    assert status.identified is True
    assert status.masked_mobile == "71XXXXXX69"
    assert requests[0].method == "GET"
    assert requests[0].url.raw_path == b"/sessions/CS%2F1"


def test_identify_customer_success_and_rejects_credentials() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "call_session_id": "CS-1",
                "auth_level": "L1",
                "identified": True,
                "masked_mobile": "71XXXXXX69",
                "verification_locked": False,
                "attempts_left": 3,
            },
        )

    client, requests = _make_client(handler)
    status = asyncio.run(client.identify_customer("CS-1", "+91 71074 20369"))

    assert status.auth_level is AuthLevel.L1_IDENTIFIED
    assert status.identified is True
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/sessions/CS-1/identify"
    assert json.loads(requests[0].content) == {"mobile_no": "7107420369"}

    for bad_input in ("", "4821", "4111111111111111", "My PIN is 7107420369"):
        with pytest.raises(ValueError):
            asyncio.run(client.identify_customer("CS-1", bad_input))
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("status", "extra"),
    [
        (ControlStatus.SUCCESS, {"data": {"total_balance": "1000"}, "reference_id": "BLK-1"}),
        (
            ControlStatus.REQUIRES,
            {"requires": Requirement.AUTH_LEVEL, "required_auth_level": AuthLevel.L2_VERIFIED},
        ),
        (
            ControlStatus.REQUIRES,
            {
                "requires": Requirement.CONFIRMATION,
                "action_id": "AC-1",
                "confirmation_token": "tok-1",
                "data": {"read_back": {"card_type": "debit", "last4": "3257"}},
            },
        ),
        (
            ControlStatus.REFUSED,
            {"error_code": "verification_locked", "message": "Verification is locked."},
        ),
        (
            ControlStatus.FAILED,
            {"error_code": "bank_unavailable", "message": "I couldn't reach the bank."},
        ),
        (
            ControlStatus.UNKNOWN,
            {"action_id": "AC-1", "error_code": "outcome_unknown", "message": "Outcome unknown."},
        ),
    ],
)
def test_submit_control_preserves_every_control_status(
    status: ControlStatus,
    extra: dict[str, object],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"schema_version": 1, "status": status.value, **extra})

    client, requests = _make_client(handler)
    req = ControlRequest(
        call_session_id="CS-1",
        turn_id="t1",
        operation=Operation.GET_ACCOUNTS_SUMMARY,
        arguments={},
    )
    resp = asyncio.run(client.submit_control(req))

    assert isinstance(resp, ControlResponse)
    assert resp.status is status
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/control"
    sent = json.loads(requests[0].content)
    assert sent == {
        "schema_version": 1,
        "call_session_id": "CS-1",
        "turn_id": "t1",
        "operation": "get_accounts_summary",
        "arguments": {},
        "action_id": None,
        "confirmation_token": None,
    }
    assert "auth_level" not in sent
    assert "confirmed" not in sent


def test_cancel_action_success_and_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "schema_version": 1,
                "status": "success",
                "action_id": "AC-1",
                "data": {"state": "cancelled"},
            },
        )

    client, requests = _make_client(handler)
    resp = asyncio.run(client.cancel_action("CS-1", "AC-1", turn_id="t9"))

    assert resp.status is ControlStatus.SUCCESS
    assert resp.action_id == "AC-1"
    assert resp.data == {"state": "cancelled"}
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/actions/AC-1/cancel"
    assert json.loads(requests[0].content) == {"call_session_id": "CS-1", "turn_id": "t9"}


def test_write_audit_success_and_blocks_sensitive_values() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"status": "written"})

    client, requests = _make_client(handler)
    record = AuditRecord(
        layer=AuditLayer.CONVERSATION,
        call_session_id="CS-1",
        turn_id="t1",
        occurred_at=datetime.now(UTC),
        channel=Channel.PHONE,
        auth_level=AuthLevel.L1_IDENTIFIED,
        masked_transcript="My OTP is 654321 and card ending in 4821",
        language="en",
        masked_parameters={"last4": "4821"},
    )
    res = asyncio.run(client.write_audit(record))

    assert isinstance(res, AuditWriteResult)
    assert res.status == "written"
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/audit"
    sent = json.loads(requests[0].content)
    assert "654321" not in sent["masked_transcript"]
    assert sent["layer"] == "conversation"
    assert sent["masked_parameters"] == {"last4": "4821"}

    # Reject non-conversation audit layers.
    control_record = record.model_copy(update={"layer": AuditLayer.CONTROL})
    with pytest.raises(ValueError):
        asyncio.run(client.write_audit(control_record))

    # Reject sensitive parameter keys or credential values.
    for bad_params in (
        {"tpin": "4821"},
        {"otp": "123456"},
        {"cvv": "999"},
        {"note": "My PIN is 4821"},
        {"mobile": "7107420369"},
    ):
        bad_record = record.model_copy(update={"masked_parameters": bad_params})
        with pytest.raises(ValueError):
            asyncio.run(client.write_audit(bad_record))

    assert len(requests) == 1


def test_connection_failure_and_timeout_raise_explicit_errors_without_retries() -> None:
    calls = 0

    def connect_fail(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection refused", request=request)

    conn_client, _ = _make_client(connect_fail)
    with pytest.raises(ControlConnectionError):
        asyncio.run(
            conn_client.submit_control(
                ControlRequest(call_session_id="CS-1", operation=Operation.GET_CARDS)
            )
        )
    assert calls == 1  # No automatic retry on mutation/control requests.

    calls = 0

    def timeout_fail(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("read timed out", request=request)

    timeout_client, _ = _make_client(timeout_fail)
    with pytest.raises(ControlTimeoutError):
        asyncio.run(timeout_client.get_session_status("CS-1"))
    assert calls == 1


@pytest.mark.parametrize(
    ("status_code", "body", "expected_exc"),
    [
        (404, {"detail": "unknown_session"}, ControlSessionNotFoundError),
        (409, {"detail": "IdentityConflict"}, ControlIdentityConflictError),
        (503, {"detail": "bank_unavailable"}, ControlServiceUnavailableError),
        (500, {"detail": "internal_error"}, ControlHTTPError),
    ],
)
def test_non_success_http_responses_map_to_controlled_errors(
    status_code: int,
    body: dict[str, str],
    expected_exc: type[ControlHTTPError],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=body)

    client, _ = _make_client(handler)
    with pytest.raises(expected_exc) as exc_info:
        asyncio.run(client.identify_customer("CS-1", "7107420369"))

    assert exc_info.value.status_code == status_code


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"unexpected": "shape"}),
    ],
)
def test_malformed_response_raises_invalid_response_error(response: httpx.Response) -> None:
    client, _ = _make_client(lambda _: response)

    with pytest.raises(ControlInvalidResponseError):
        asyncio.run(client.get_session_status("CS-1"))


def test_sensitive_values_are_never_logged_on_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "bank_unavailable", "echo": "7107420369"})

    client, _ = _make_client(handler)
    secret_mobile = "7107420369"
    secret_token = "secret-confirm-token-999"

    with caplog.at_level(logging.WARNING, logger="app.control_client"):
        with pytest.raises(ControlServiceUnavailableError):
            asyncio.run(client.identify_customer("CS-1", secret_mobile))
        with pytest.raises(ControlServiceUnavailableError):
            asyncio.run(
                client.submit_control(
                    ControlRequest(
                        call_session_id="CS-1",
                        operation=Operation.REQUEST_CARD_BLOCK,
                        action_id="AC-1",
                        confirmation_token=secret_token,
                    )
                )
            )

    logged = caplog.text
    assert secret_mobile not in logged
    assert secret_token not in logged


def test_injected_http_client_is_not_closed_by_aclose() -> None:
    injected = httpx.AsyncClient(
        base_url="http://control.test",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "call_session_id": "CS-INJ",
                    "auth_level": "L0",
                    "identified": False,
                    "masked_mobile": None,
                    "verification_locked": False,
                    "attempts_left": 3,
                },
            )
        ),
    )
    client = ControlClient(http_client=injected)

    async def run() -> None:
        await client.get_session_status("CS-INJ")
        await client.aclose()
        assert injected.is_closed is False
        await injected.aclose()

    asyncio.run(run())


def test_audit_sanitization_redacts_spaced_mobile_numbers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"status": "written"})

    client, requests = _make_client(handler)
    record = AuditRecord(
        layer=AuditLayer.CONVERSATION,
        call_session_id="CS-AUDIT",
        turn_id="t1",
        occurred_at=datetime.now(UTC),
        channel=Channel.PHONE,
        auth_level=AuthLevel.L0_ANONYMOUS,
        masked_transcript="Call me at +91 71074  20369",
        language="en",
    )
    asyncio.run(client.write_audit(record))
    sent = json.loads(requests[0].content)
    assert "71074" not in sent["masked_transcript"]
    assert "20369" not in sent["masked_transcript"]
