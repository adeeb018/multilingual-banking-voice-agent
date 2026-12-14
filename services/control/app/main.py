"""HTTP entry point for the Section C control layer.

`/sessions` and `/dtmf` are for Section A, which holds the caller ID and the
keypad digits. `/control` is for Section B. Keypad digits never pass through B.
"""

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from contracts import Channel, ControlRequest, ControlResponse, DtmfEvent

from .bank import BankClient, BankUnavailable
from .demo_bank import demo_bank
from .service import ControlService, IdentityConflict, SessionStatus, TpinResult
from .sessions import SessionExists, UnknownSession


class StartSession(BaseModel):
    call_session_id: str
    channel: Channel
    caller_id: str | None = None


class Identify(BaseModel):
    mobile_no: str


class CancelAction(BaseModel):
    call_session_id: str


def create_app(bank: BankClient | None = None) -> FastAPI:
    if bank is None:
        bank = demo_bank(os.environ.get("BANK_DEMO_TPIN", ""))
    service = ControlService(bank)
    app = FastAPI(title="Control layer (simulated bank)", version="0.1.0")

    # The default 422 body echoes the submitted values, which for /dtmf would
    # be the keypad digits. Report only where the problem is.
    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = sorted({".".join(str(p) for p in error["loc"][1:]) for error in exc.errors()})
        return JSONResponse(status_code=422, content={"error_code": "invalid_request", "fields": fields})

    def guard(call):
        try:
            return call()
        except UnknownSession:
            raise HTTPException(404, "unknown_session") from None
        except (SessionExists, IdentityConflict) as exc:
            raise HTTPException(409, type(exc).__name__) from None
        except BankUnavailable:
            raise HTTPException(503, "bank_unavailable") from None

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/sessions", response_model=SessionStatus)
    def start_session(body: StartSession) -> SessionStatus:
        return guard(lambda: service.start_session(body.call_session_id, body.channel, body.caller_id))

    @app.get("/sessions/{call_session_id}", response_model=SessionStatus)
    def session_status(call_session_id: str) -> SessionStatus:
        return guard(lambda: service.status(call_session_id))

    @app.post("/sessions/{call_session_id}/identify", response_model=SessionStatus)
    def identify(call_session_id: str, body: Identify) -> SessionStatus:
        return guard(lambda: service.identify(call_session_id, body.mobile_no))

    @app.delete("/sessions/{call_session_id}", status_code=204)
    def end_session(call_session_id: str) -> None:
        service.end_session(call_session_id)

    @app.post("/dtmf", response_model=TpinResult)
    def dtmf(event: DtmfEvent) -> TpinResult:
        return guard(lambda: service.submit_dtmf(event))

    @app.post("/control", response_model=ControlResponse)
    def control(request: ControlRequest) -> ControlResponse:
        return service.handle(request)

    @app.post("/actions/{action_id}/cancel", response_model=ControlResponse)
    def cancel_action(action_id: str, body: CancelAction) -> ControlResponse:
        return guard(lambda: service.cancel_action(body.call_session_id, action_id))

    return app
