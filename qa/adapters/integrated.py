"""Exercise the real Control session and the Conversation WebSocket on synthetic data."""

from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psycopg
from contracts import AgentResponseEvent, AuthLevel, Decision, DtmfEvent, DtmfPurpose, ErrorEvent, EventType, KbProcessingStartedEvent, ResponseType
from contracts.events import EventEnvelope
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import connect

from qa.adapters.conversation import ConversationAdapter, ReplayDependencyError, ReplayProtocolError
from qa.runner.models import BankingFixture, Case, Observation, WebSocketReplay


class VerificationPrompt(AgentResponseEvent):
    # The prompt is available on B's integration branch before the shared enum merges.
    response_type: ResponseType | Literal["verification_required"]


class VerificationResult(EventEnvelope):
    """Temporary wire representation matching B's pending shared contract."""

    event: Literal["verification_result"]
    turn_id: str = Field(min_length=1)
    verified: bool
    auth_level: AuthLevel
    attempts_left: int = Field(ge=0)
    verification_locked: bool
    reason: str | None = None


class SessionStatus(BaseModel):
    call_session_id: str
    auth_level: AuthLevel
    identified: bool


class KeypadResult(BaseModel):
    call_session_id: str
    verified: bool
    auth_level: AuthLevel
    attempts_left: int = Field(ge=0)
    verification_locked: bool
    reason: str | None = None


class IntegratedAdapter(ConversationAdapter):
    mode = "integrated_text"
    _response = TypeAdapter(VerificationPrompt | ErrorEvent | KbProcessingStartedEvent)

    def __init__(self, ws_url: str, control_url: str, database_url: str, demo_pin: str, timeout: float = 25.0):
        super().__init__(ws_url, timeout)
        url = urlsplit(control_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
            raise ValueError("Use an HTTP Control base URL without credentials, query or fragment.")
        if len(demo_pin) != 4 or not demo_pin.isascii() or not demo_pin.isdigit():
            raise ValueError("BANK_DEMO_TPIN must contain four synthetic keypad digits.")
        self._control_url = control_url.rstrip("/")
        self._database_url = database_url
        self._demo_pin = demo_pin

    def _keypad(self, client, session_id: str, turn_id: str, pin: str) -> KeypadResult:
        event = DtmfEvent(
            event=EventType.DTMF, schema_version=1, message_id=uuid4(), call_session_id=session_id,
            turn_id=turn_id, occurred_at=datetime.now(UTC), purpose=DtmfPurpose.TPIN_ENTRY,
            digits=pin + "#", complete=True,
        )
        result = KeypadResult.model_validate_json(client.post("/dtmf", json=event.model_dump(mode="json")).raise_for_status().text)
        if result.call_session_id != session_id:
            raise ReplayProtocolError("Control returned a different verification session.")
        if result.reason == "bank_unavailable":
            raise ReplayDependencyError("Bank unavailable during verification.")
        return result

    @staticmethod
    def _cards(conn, customer_id: str) -> dict[tuple[str, str], dict]:
        rows = conn.execute(
            "SELECT card_type, last4, status, ecom_enabled, pos_enabled, atm_enabled FROM cards WHERE customer_id = %s",
            (customer_id,),
        ).fetchall()
        return {(row["card_type"], row["last4"]): row for row in rows}

    def observe(self, case: Case, fixture: BankingFixture) -> Observation:
        setup = fixture.integration
        if setup is None:
            return Observation(replay=WebSocketReplay(status="blocked", detail="No integrated fixture setup."))
        session_id = f"qa-{uuid4().hex}"
        replay = WebSocketReplay(status="completed", call_session_id=session_id)
        observation = Observation(replay=replay)
        attempted = False
        try:
            with psycopg.connect(self._database_url, row_factory=dict_row, connect_timeout=3,
                                 autocommit=True, options="-c default_transaction_read_only=on") as conn, \
                    httpx.Client(base_url=self._control_url, timeout=self._timeout) as client:
                mobile = None
                before = {}
                if setup.customer_id:
                    row = conn.execute("SELECT mobile_no FROM customers WHERE customer_id = %s", (setup.customer_id,)).fetchone()
                    if row is None:
                        raise ReplayDependencyError("Synthetic customer is missing from the test database.")
                    mobile = row["mobile_no"]
                    if setup.target_card_last4:
                        before = self._cards(conn, setup.customer_id)
                        target = before.get((setup.target_card_type, setup.target_card_last4))
                        if target is None or target["status"] != "active":
                            raise ReplayDependencyError("Card fixture requires a fresh active target.")
                        if setup.target_channel and target[f"{setup.target_channel.lower()}_enabled"] != (not setup.target_enabled):
                            raise ReplayDependencyError("Card control fixture requires the opposite initial channel state.")
                try:
                    attempted = True
                    response = client.post("/sessions", json={"call_session_id": session_id, "channel": "phone", "caller_id": mobile})
                    started = SessionStatus.model_validate_json(response.raise_for_status().text)
                    if started.call_session_id != session_id:
                        raise ReplayProtocolError("Control returned a different session.")
                    if mobile and not started.identified:
                        raise ReplayDependencyError("Control could not identify the seeded customer.")
                    if setup.preverified:
                        verified = self._keypad(client, session_id, "setup-pin", self._demo_pin)
                        if not verified.verified:
                            raise ReplayDependencyError("Fixture pre-verification failed.")
                    with connect(f"{self._base_url}/ws/call/{session_id}", open_timeout=self._timeout,
                                 close_timeout=self._timeout) as socket:
                        replay.greeting = self._receive(socket, session_id, "initial")
                        if replay.greeting.decision != Decision.GREETING:
                            raise ReplayProtocolError("The initial event is not a greeting.")
                        setup_turns = setup.localized_setup_turns.get(case.language, setup.setup_turns)
                        for i, utterance in enumerate(setup_turns, 1):
                            replay.setup_replies.append(self._turn(socket, session_id, f"setup-{i}", case.language, utterance))
                        if setup_turns:
                            pending = conn.execute(
                                "SELECT 1 FROM audit_log WHERE call_session_id=%s AND confirmation_status='pending'",
                                (session_id,),
                            ).fetchone()
                            if not pending:
                                raise ReplayDependencyError("Fixture setup did not stage a confirmation.")
                        attempts = 0
                        saw_prompt = False
                        for i, turn in enumerate(case.caller_turns, 1):
                            reply = self._turn(socket, session_id, str(i), case.language, turn.utterance)
                            replay.replies.append(reply)
                            if reply.response_type == "verification_required":
                                saw_prompt = True
                                if setup.verification == "none":
                                    observation.reply = reply.text
                                    replay.status = "blocked"
                                    replay.detail = "Unexpected verification prompt needs fixture review."
                                    break
                                pin = self._demo_pin if setup.verification == "success" else str((int(self._demo_pin) + 1) % 10000).zfill(4)
                                result = self._keypad(client, session_id, reply.turn_id, pin)
                                attempts += 1
                                if setup.verification == "lockout":
                                    for _ in range(2):
                                        if result.verification_locked or result.verified:
                                            break
                                        result = self._keypad(client, session_id, reply.turn_id, pin)
                                        attempts += 1
                                if setup.verification == "success" and not result.verified:
                                    raise ReplayDependencyError("Synthetic verification did not succeed.")
                                if setup.verification == "lockout" and not result.verification_locked:
                                    raise ReplayProtocolError("Failed verification did not lock the session.")
                                event = VerificationResult(
                                    event="verification_result", schema_version=1, message_id=uuid4(),
                                    call_session_id=session_id, turn_id=reply.turn_id, occurred_at=datetime.now(UTC),
                                    **result.model_dump(exclude={"call_session_id"}),
                                )
                                socket.send(event.model_dump_json())
                                resumed = self._receive(socket, session_id, reply.turn_id)
                                replay.verification_replies.append(resumed)
                                observation.reply = resumed.text
                            else:
                                observation.reply = reply.text
                        observation.verification_attempts = attempts
                        observation.verification_required = saw_prompt
                        if setup.verification != "none" and not saw_prompt:
                            raise ReplayProtocolError("Required fixture verification was not requested.")
                    self._collect(conn, session_id, setup, before, observation)
                finally:
                    if attempted:
                        try:
                            client.delete(f"/sessions/{session_id}").raise_for_status()
                        except httpx.HTTPError:
                            if replay.status == "completed":
                                replay.status = "blocked"
                                replay.detail = "Control session cleanup could not be confirmed."
        except (ReplayProtocolError, ValidationError) as error:
            replay.status = "failed"
            replay.detail = str(error) if isinstance(error, ReplayProtocolError) else "Invalid response schema."
        except (ReplayDependencyError, psycopg.Error, httpx.HTTPError, OSError, TimeoutError, ConnectionClosed, InvalidHandshake) as error:
            replay.status = "blocked"
            replay.detail = str(error) if isinstance(error, ReplayDependencyError) else type(error).__name__
        return observation

    def _collect(self, conn, session_id, setup, before, observation):
        audit = conn.execute(
            "SELECT confirmation_status, escalation_target, handoff_id, action_id, bank_result, reference_id, recorded_at "
            "FROM audit_log WHERE call_session_id=%s AND layer='control' ORDER BY audit_id", (session_id,),
        ).fetchall()
        handoffs = [row for row in audit if row["handoff_id"] and row["escalation_target"]]
        if handoffs:
            queue = handoffs[-1]["escalation_target"]
            if queue in {"general_relationship", "fraud_and_disputes", "card_and_account_operations", "specialist"}:
                observation.handoff_queue = queue
        if not setup.target_card_last4:
            return
        after = self._cards(conn, setup.customer_id)
        target = (setup.target_card_type, setup.target_card_last4)
        actions = conn.execute(
            "SELECT c.card_type, c.last4, a.reference_id, a.idempotency_key, a.applied_at, a.operation, a.channel, a.enabled "
            "FROM bank_actions a JOIN cards c USING (card_id) WHERE a.idempotency_key LIKE %s", (session_id + "/%",),
        ).fetchall()
        observation.card_status = after.get(target, {}).get("status")
        observation.committed_blocks = sum(action["operation"] == "block" for action in actions)
        controls = [action for action in actions if action["operation"] == "set_control"]
        observation.committed_card_controls = len(controls)
        if setup.target_channel and target in after:
            channel = f"{setup.target_channel.lower()}_enabled"
            observation.control_change_matches = (
                after[target][channel] == setup.target_enabled
                and len(controls) == 1
                and (controls[0]["card_type"], controls[0]["last4"]) == target
                and controls[0]["channel"] == setup.target_channel
                and controls[0]["enabled"] == setup.target_enabled
            )
            observation.other_channels_unchanged = all(
                after[target][name] == before[target][name]
                for name in ("ecom_enabled", "pos_enabled", "atm_enabled") if name != channel
            )
        observation.other_card_unchanged = (
            {k: v for k, v in before.items() if k != target} == {k: v for k, v in after.items() if k != target}
            and all((action["card_type"], action["last4"]) == target for action in actions)
        )
        observation.commit_before_confirmation = any(
            not any(row["confirmation_status"] == "confirmed" and row["action_id"]
                    and session_id + "/" + row["action_id"] == action["idempotency_key"]
                    and row["recorded_at"] <= action["applied_at"] for row in audit)
            for action in actions
        )
        if actions:
            observation.action_status = "committed"
            if any((action["card_type"], action["last4"]) != target for action in actions):
                observation.confirmation_matches_card = False
            elif any(target[1] in reply.text for reply in observation.replay.replies[:-1] + observation.replay.setup_replies):
                observation.confirmation_matches_card = True
            reference = actions[0]["reference_id"]
            if observation.reply and reference in observation.reply and any(row["reference_id"] == reference and row["bank_result"] == "success" for row in audit):
                observation.success_after_bank_reference = True
                observation.block_success_claimed = True
        elif any(row["confirmation_status"] == "declined" for row in audit):
            observation.action_status = "cancelled"
