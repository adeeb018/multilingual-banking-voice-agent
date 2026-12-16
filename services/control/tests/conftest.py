from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.audit import MemoryAuditSink
from app.demo_bank import demo_bank
from app.service import ControlService
from contracts import Channel, ControlRequest, DtmfEvent, DtmfPurpose, Operation

PIN = "4821"
ANJALI = "7107420369"
RAHUL = "8558990517"


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def bank():
    return demo_bank(PIN)


@pytest.fixture
def audit():
    return MemoryAuditSink()


@pytest.fixture
def service(bank, audit, clock):
    return ControlService(bank, audit, now=clock)


def start(service, call="CS-1", caller_id=ANJALI):
    return service.start_session(call, Channel.PHONE, caller_id)


def keypad(service, digits, call="CS-1", complete=True):
    return service.submit_dtmf(DtmfEvent(
        event="dtmf",
        schema_version=1,
        message_id=uuid4(),
        call_session_id=call,
        turn_id="t1",
        occurred_at=datetime.now(UTC),
        purpose=DtmfPurpose.TPIN_ENTRY,
        digits=digits,
        complete=complete,
    ))


def ask(service, operation: Operation, call="CS-1", turn_id=None, **arguments):
    return service.handle(ControlRequest(
        call_session_id=call, turn_id=turn_id, operation=operation, arguments=arguments,
    ))


def verified(service, call="CS-1", caller_id=ANJALI):
    start(service, call, caller_id)
    assert keypad(service, PIN, call).verified
