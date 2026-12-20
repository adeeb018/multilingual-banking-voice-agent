"""HTTP entry point for the Section C control layer.

`/sessions` and `/dtmf` are for Section A, which holds the caller ID and the
keypad digits. `/control` is for Section B. Keypad digits never pass through B.
"""

import os
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from contracts import AuditRecord, Channel, ControlRequest, ControlResponse, DtmfEvent

from .audit import AuditSink, AuditUnavailable, MemoryAuditSink, PostgresAuditSink
from .bank import BankClient, BankUnavailable
from .demo_bank import demo_bank
from .http_bank import HttpBank
from .knowledge import E5QueryEmbedder, KnowledgeBase, PostgresKnowledge
from .service import ControlService, IdentityConflict, OperatorSnapshot, SessionStatus, TpinResult
from .sessions import SessionExists, UnknownSession


class StartSession(BaseModel):
    call_session_id: str
    channel: Channel
    caller_id: str | None = None


class Identify(BaseModel):
    mobile_no: str


class CancelAction(BaseModel):
    call_session_id: str
    turn_id: str | None = None


def audit_from_env() -> AuditSink:
    url = os.environ.get("AUDIT_DATABASE_URL", "")
    if url == "memory":
        return MemoryAuditSink()
    if not url:
        raise RuntimeError("Set AUDIT_DATABASE_URL to the PostgreSQL audit database, or to `memory` for local runs.")
    return PostgresAuditSink(url)


def bank_from_env() -> BankClient:
    url = os.environ.get("BANK_API_URL", "")
    if not url:
        return demo_bank(os.environ.get("BANK_DEMO_TPIN", ""))
    token = os.environ.get("BANK_CONTROL_TOKEN", "")
    if not token:
        raise RuntimeError("Set BANK_CONTROL_TOKEN to the bank service's token when BANK_API_URL is set.")
    return HttpBank(url, token)


def knowledge_from_env() -> KnowledgeBase | None:
    """KB_DATABASE_URL, the Postgres holding Section B's index. Unset: knowledge is not available."""
    url = os.environ.get("KB_DATABASE_URL", "")
    if not url:
        return None
    embedder = E5QueryEmbedder()
    threading.Thread(target=embedder.warm, daemon=True).start()
    return PostgresKnowledge(url, embedder)


def create_app(
    bank: BankClient | None = None,
    audit: AuditSink | None = None,
    knowledge: KnowledgeBase | None = None,
) -> FastAPI:
    service = ControlService(
        bank or bank_from_env(),
        audit or audit_from_env(),
        knowledge=knowledge or knowledge_from_env(),
    )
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
        except PermissionError:
            raise HTTPException(403, "control_records_are_written_by_the_control_layer") from None
        except BankUnavailable:
            raise HTTPException(503, "bank_unavailable") from None
        except AuditUnavailable:
            raise HTTPException(503, "audit_unavailable") from None

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/sessions", response_model=SessionStatus)
    def start_session(body: StartSession) -> SessionStatus:
        return guard(lambda: service.start_session(body.call_session_id, body.channel, body.caller_id))

    @app.get("/sessions/{call_session_id}", response_model=SessionStatus)
    def session_status(call_session_id: str) -> SessionStatus:
        return guard(lambda: service.status(call_session_id))

    @app.get("/sessions/{call_session_id}/snapshot", response_model=OperatorSnapshot)
    def session_snapshot(call_session_id: str) -> OperatorSnapshot:
        return guard(lambda: service.snapshot(call_session_id))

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
        return guard(lambda: service.cancel_action(body.call_session_id, action_id, body.turn_id))

    @app.post("/audit", status_code=201)
    def write_audit(record: AuditRecord) -> dict[str, str]:
        """For the voice and conversation layers' own turn records."""
        guard(lambda: service.write_external(record))
        return {"status": "written"}

    return app
