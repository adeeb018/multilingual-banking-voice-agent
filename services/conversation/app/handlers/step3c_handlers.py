"""Step 3C Section C integrations: L0 knowledge base, L0 interest rates, and human handoff."""

import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from contracts import (
    AgentResponseEvent,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
)

from app.control_client import ControlClient, ControlClientError
from app.handlers.escalation import (
    can_offer_proactive_escalation,
    clear_pending_escalation,
    derive_handoff_reason,
    offer_escalation,
    reset_failure_counters,
)
from app.handlers.intent_handlers import (
    _complete_workflow,
    _merge_entities,
    _preferred_language,
    _restore_previous_workflow,
    build_localized_response,
    build_text_response,
)
from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.response import ResponseKey, banking_formatter, kb_responder
from app.router.intent_router import RouteDecision, RouteTarget
from app.sanitization import redact_mobile_numbers, sanitize_text
from app.settings import settings
from app.state.conversation_state import ConversationState

_MAX_KB_QUERY_LENGTH = 500
_KB_LIMIT = 3
_FD_PRODUCTS = frozenset({"fixed_deposit", "nre_fd", "nro_fd"})
_MAX_TENURE_DAYS = Decimal("3650")
_DAYS_PER_MONTH = Decimal("365") / Decimal("12")
_RATE_ENTITY_KEYS = ("rate_product", "tenure_months", "tenure_days", "senior_citizen", "loan_type")
_VALID_HANDOFF_INTENT = re.compile(r"^[A-Z][A-Z_]{2,40}$")
_VALID_LOAN_KEY = re.compile(r"^[a-z0-9_]*[a-z][a-z0-9_]*$")
_REDACTED_ONLY_CHECK = re.compile(r"\[REDACTED\]|\W+")
_RATE_INTENT_CUE_RE = re.compile(
    r"(?:\b(?:interest|rate|rates|roi|apr|slab|slabs|yield|yields|byaj|byaaj|vyaj)\b"
    r"|p\.?\s*a\.?\b|\bpercent(?:age)?\b|%"
    r"|ब्याज|सूद|रेट|प्रतिशत|स्लैब|(?:^|\s)दर(?=\s|[?.,।!]|$)"
    r"|പലിശ|നിരക്ക്|നിരക്കുകൾ|റേറ്റ്|ശതമാനം|സ്ലാബ്)",
    flags=re.IGNORECASE,
)
_NON_RATE_INTENT_CUE_RE = re.compile(
    r"(?:\b(?:benefit|benefits|feature|features|eligib(?:le|ility)|minimum\s+balance|min\s+balance"
    r"|amb|aqb|cashback|debit\s+card|credit\s+card|document|documents|kyc|open(?:ing)?|apply"
    r"|procedure|process|comparison|compare|limit|limits|withdrawal|fee|fees|charge|charges"
    r"|penalty|penalties|locker|lounge|nominee|insurance|fayda|fayde|faayda|faayde"
    r"|labh|laabh|suvidha|suvidhaen|shart|shartein|patrata|yogyata)\b"
    r"|फायद|लाभ|सुविधा|विशेषता|पात्रता|योग्यता|न्यूनतम\s*बैलेंस|कैशबैक|दस्तावेज|कागजात|खोलने|आवेदन|तुलना|सीमा|लिमिट|शुल्क|चार्ज"
    r"|ആനുകൂല്യ|ഗുണങ്ങൾ|ഗുണങ്ങള|സവിശേഷത|യോഗ്യത|മിനിമം\s*ബാലൻസ്|ക്യാഷ്ബാക്ക്|രേഖകൾ|തുറക്കാൻ|അപേക്ഷ|താരതമ്യം|പരിധി|ഫീസ്|ചാർജ്)",
    flags=re.IGNORECASE,
)


def _should_route_to_rate_lookup(query_text: str, *, continuing: bool) -> bool:
    """Confirm rate intent before routing a KB_QUERY to GET_RATE."""
    has_rate_cue = bool(_RATE_INTENT_CUE_RE.search(query_text))
    has_non_rate_cue = bool(_NON_RATE_INTENT_CUE_RE.search(query_text))
    if continuing:
        return not (has_non_rate_cue and not has_rate_cue)
    return has_rate_cue and not has_non_rate_cue


def _sanitize_kb_query(transcript: str) -> str | None:
    """Redact credentials/mobile numbers and return a bounded KB search query."""
    scrubbed = sanitize_text(
        redact_mobile_numbers(transcript),
        allow_explicit_card_suffix=False,
        preserve_amounts=True,
    ).strip()
    if not scrubbed:
        return None
    bounded = scrubbed[:_MAX_KB_QUERY_LENGTH].strip()
    if not _REDACTED_ONLY_CHECK.sub("", bounded):
        return None
    return bounded


def _derive_handoff_reason(
    state: ConversationState,
    *,
    transcript: str | None = None,
    explicit_reason: str | None = None,
) -> str:
    return derive_handoff_reason(
        state,
        transcript=transcript,
        explicit_reason=explicit_reason,
    )


def _build_handoff_arguments(
    state: ConversationState,
    language: str,
    *,
    transcript: str | None = None,
    explicit_reason: str | None = None,
) -> dict[str, Any]:
    context_intent = state.current_intent or state.pending_auth_intent or Intent.HUMAN_TRANSFER.value
    intent_arg = (
        context_intent
        if isinstance(context_intent, str) and _VALID_HANDOFF_INTENT.fullmatch(context_intent)
        else Intent.HUMAN_TRANSFER.value
    )
    return {
        "reason": _derive_handoff_reason(
            state,
            transcript=transcript,
            explicit_reason=explicit_reason,
        ),
        "intent": intent_arg,
        "language": language,
    }


async def handle_human_handoff(
    event: UserTranscriptEvent,
    result: NLUResult | None,
    state: ConversationState,
    client: ControlClient,
    *,
    explicit_reason: str | None = None,
) -> AgentResponseEvent:
    """Submit a sanitized TRANSFER_TO_AGENT request to Section C and report actual outcome."""
    nlu_lang = result.language if result is not None else None
    if state.pending_switch is not None:
        _restore_previous_workflow(state)
    clear_pending_escalation(state)

    language = _preferred_language(
        nlu_lang,
        event.detected_language,
        state.current_language,
    )

    handoff_args = _build_handoff_arguments(
        state,
        language,
        transcript=event.transcript,
        explicit_reason=explicit_reason,
    )
    context_key = f"{handoff_args['reason']}:{handoff_args['intent']}"
    if (
        state.handoff_completed
        and state.handoff_queue
        and state.handoff_context_key == context_key
    ):
        localized = banking_formatter.format_human_handoff(
            {"transfer_to": state.handoff_queue, "handoff_id": state.handoff_id},
            language,
        )
        return build_text_response(
            event,
            state,
            text=localized.text,
            language=localized.language,
            response_type=ResponseType.HUMAN_TRANSFER,
        )

    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=event.turn_id,
        operation=Operation.TRANSFER_TO_AGENT,
        arguments=handoff_args,
    )
    try:
        ctrl_resp = await client.submit_control(request)
    except ControlClientError:
        state.handoff_completed = False
        state.handoff_status = "failed"
        state.handoff_reason = handoff_args["reason"]
        return build_localized_response(
            event,
            state,
            ResponseKey.HUMAN_TRANSFER_UNAVAILABLE,
            ResponseType.WORKFLOW_UNAVAILABLE,
            nlu_language=nlu_lang,
        )

    if ctrl_resp.status is ControlStatus.SUCCESS:
        data = ctrl_resp.data if isinstance(ctrl_resp.data, Mapping) else {}
        handoff = data.get("handoff") if isinstance(data.get("handoff"), Mapping) else {}
        raw_queue = data.get("transfer_to") or handoff.get("queue")
        raw_id = ctrl_resp.result_id or handoff.get("handoff_id")
        if isinstance(raw_queue, str) and raw_queue.strip():
            state.handoff_completed = True
            state.handoff_status = "queued"
            state.handoff_reason = handoff_args["reason"]
            state.handoff_queue = raw_queue.strip()
            state.handoff_id = (
                raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
            )
            state.handoff_context_key = context_key
            reset_failure_counters(state)
            localized = banking_formatter.format_human_handoff(ctrl_resp, language)
            return build_text_response(
                event,
                state,
                text=localized.text,
                language=localized.language,
                response_type=ResponseType.HUMAN_TRANSFER,
            )

    if ctrl_resp.status is ControlStatus.UNKNOWN:
        state.handoff_completed = False
        state.handoff_status = "uncertain"
        state.handoff_reason = handoff_args["reason"]
        return build_localized_response(
            event,
            state,
            ResponseKey.HUMAN_TRANSFER_UNCERTAIN,
            ResponseType.WORKFLOW_UNAVAILABLE,
            nlu_language=nlu_lang,
        )

    state.handoff_completed = False
    state.handoff_status = "failed"
    state.handoff_reason = handoff_args["reason"]
    return build_localized_response(
        event,
        state,
        ResponseKey.HUMAN_TRANSFER_UNAVAILABLE,
        ResponseType.WORKFLOW_UNAVAILABLE,
        nlu_language=nlu_lang,
    )


_handle_human_handoff = handle_human_handoff


async def _execute_rate_lookup(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    product: str,
) -> AgentResponseEvent:
    language = _preferred_language(
        result.language,
        event.detected_language,
        state.current_language,
    )

    if product in _FD_PRODUCTS:
        months = state.entities.get("tenure_months")
        days = state.entities.get("tenure_days")
        has_months = isinstance(months, int) and not isinstance(months, bool)
        has_days = isinstance(days, int) and not isinstance(days, bool)
        months_val = months if has_months else 0
        days_val = days if has_days else 0
        if months_val < 0 or days_val < 0:
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.RATE_UNAVAILABLE,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        if months_val == 0 and days_val == 0:
            state.current_intent = Intent.KB_QUERY.value
            state.current_step = "collecting_rate_parameters"
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_FD_TENURE,
                ResponseType.MISSING_INFORMATION,
                nlu_language=result.language,
            )
        total_days = Decimal(months_val) * _DAYS_PER_MONTH + Decimal(days_val)
        if total_days > _MAX_TENURE_DAYS:
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.RATE_UNAVAILABLE,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        arguments: dict[str, Any] = {
            "product": product,
            "tenure_months": months_val,
            "tenure_days": days_val,
        }
        senior = state.entities.get("senior_citizen")
        if isinstance(senior, bool):
            arguments["senior_citizen"] = senior
    elif product == "savings":
        arguments = {"product": "savings"}
    elif product == "loan":
        raw_loan = state.entities.get("loan_type")
        if not isinstance(raw_loan, str) or not raw_loan.strip():
            state.current_intent = Intent.KB_QUERY.value
            state.current_step = "collecting_rate_parameters"
            return build_localized_response(
                event,
                state,
                ResponseKey.ASK_LOAN_TYPE,
                ResponseType.MISSING_INFORMATION,
                nlu_language=result.language,
            )
        loan_key = raw_loan.strip().lower().replace(" ", "_").replace("-", "_")
        if not _VALID_LOAN_KEY.fullmatch(loan_key):
            _complete_workflow(state)
            return build_localized_response(
                event,
                state,
                ResponseKey.RATE_UNAVAILABLE,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        arguments = {"product": "loan", "loan": loan_key}
    else:
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.RATE_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=event.turn_id,
        operation=Operation.GET_RATE,
        arguments=arguments,
    )
    try:
        ctrl_resp = await client.submit_control(request)
    except ControlClientError:
        _complete_workflow(state)
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason="customer_request")
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_BACKEND,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.KB_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    _complete_workflow(state)
    if ctrl_resp.status is ControlStatus.REFUSED:
        return build_localized_response(
            event,
            state,
            ResponseKey.RATE_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    if ctrl_resp.status is ControlStatus.SUCCESS:
        reset_failure_counters(state)
    localized = banking_formatter.format_control_response(
        Operation.GET_RATE,
        ctrl_resp,
        language,
    )
    return build_text_response(
        event,
        state,
        text=localized.text,
        language=localized.language,
        response_type=ResponseType.KB_QUERY,
    )


async def _execute_kb_search(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    query_override: str | None = None,
) -> AgentResponseEvent:
    language = _preferred_language(
        result.language,
        event.detected_language,
        state.current_language,
    )
    sanitized_query = (
        _sanitize_kb_query(query_override)
        if query_override is not None
        else _sanitize_kb_query(event.transcript)
    )
    _complete_workflow(state)
    if sanitized_query is None:
        return build_localized_response(
            event,
            state,
            ResponseKey.CLARIFICATION,
            ResponseType.CLARIFICATION,
            nlu_language=result.language,
        )

    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=event.turn_id,
        operation=Operation.SEARCH_KNOWLEDGE,
        arguments={"query": sanitized_query, "limit": _KB_LIMIT},
    )
    try:
        ctrl_resp = await client.submit_control(request)
    except ControlClientError:
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason="customer_request")
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_BACKEND,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.KB_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    kb_result = await kb_responder.generate_answer(
        question=sanitized_query,
        control_response=ctrl_resp,
        language=language,
    )
    if kb_result.insufficient_evidence:
        state.kb_failures += 1
        state.failed_turns += 1
        if (
            state.kb_failures >= settings.escalation_kb_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason="not_understood")
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_KB,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        if can_offer_proactive_escalation(state):
            offer_escalation(state, reason="customer_request")
    elif kb_result.used_fallback:
        if ctrl_resp.status is not ControlStatus.SUCCESS:
            state.backend_failures += 1
            state.failed_turns += 1
            if (
                state.backend_failures >= settings.escalation_backend_failure_threshold
                and can_offer_proactive_escalation(state)
            ):
                offer_escalation(state, reason="customer_request")
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.ESCALATION_OFFER_BACKEND,
                    ResponseType.KB_QUERY,
                    nlu_language=result.language,
                )
    else:
        reset_failure_counters(state)

    return build_text_response(
        event,
        state,
        text=kb_result.text,
        language=kb_result.language,
        response_type=ResponseType.KB_QUERY,
    )


async def _handle_kb_or_rate_turn(
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    continuing: bool,
    initial_entities: dict[str, Any] | None = None,
    query_override: str | None = None,
) -> AgentResponseEvent:
    if continuing:
        incoming_product = result.entities.rate_product
        existing_product = state.entities.get("rate_product")
        if (
            incoming_product is not None
            and isinstance(existing_product, str)
            and incoming_product.value != existing_product
        ):
            for key in _RATE_ENTITY_KEYS:
                state.entities.pop(key, None)
        _merge_entities(state, result)
    else:
        state.current_intent = Intent.KB_QUERY.value
        merged = dict(initial_entities) if initial_entities else {}
        for key, value in result.entities.model_dump(mode="json", exclude_none=True).items():
            if value != "UNKNOWN":
                merged[key] = value
        state.entities = merged

    rate_product = state.entities.get("rate_product")
    effective_query = query_override if query_override is not None else event.transcript
    if (
        isinstance(rate_product, str)
        and rate_product.strip()
        and _should_route_to_rate_lookup(effective_query, continuing=continuing)
    ):
        return await _execute_rate_lookup(
            event,
            result,
            state,
            client,
            product=rate_product.strip(),
        )
    for key in _RATE_ENTITY_KEYS:
        state.entities.pop(key, None)
    return await _execute_kb_search(
        event,
        result,
        state,
        client,
        query_override=query_override,
    )


async def handle_step3c_turn(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
) -> AgentResponseEvent | None:
    """Execute Step 3C L0 KB, rate, or human handoff operations when Control is configured."""
    if not client.is_configured:
        return None

    if decision.target == RouteTarget.HUMAN_TRANSFER:
        return await _handle_human_handoff(event, result, state, client)

    if decision.target == RouteTarget.KB_QUERY:
        return await _handle_kb_or_rate_turn(
            event,
            result,
            state,
            client,
            continuing=False,
        )

    if (
        decision.target == RouteTarget.CONTINUE_WORKFLOW
        and decision.workflow_intent == Intent.KB_QUERY
    ):
        return await _handle_kb_or_rate_turn(
            event,
            result,
            state,
            client,
            continuing=True,
        )

    if (
        decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
        and state.pending_switch is not None
        and state.pending_switch.target_intent == Intent.KB_QUERY
        and result.intent != Intent.CANCELLATION
        and result.confirmation_signal == ConfirmationSignal.YES
    ):
        pending_switch = state.pending_switch
        state.pending_switch = None
        state.entities = {}
        state.pending_auth_intent = None
        state.pending_control_request = None
        state.pending_action = None
        state.card_suffix_turn_ids = []
        return await _handle_kb_or_rate_turn(
            event,
            result,
            state,
            client,
            continuing=False,
            initial_entities=pending_switch.target_entities,
            query_override=pending_switch.target_query or "",
        )

    return None
