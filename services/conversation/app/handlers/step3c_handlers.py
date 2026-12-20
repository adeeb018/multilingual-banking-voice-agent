"""Step 3C Section C integrations: L0 knowledge base, L0 interest rates, and human handoff."""

import re
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from contracts import (
    AgentResponseEvent,
    ControlRequest,
    ControlResponse,
    ControlStatus,
    Operation,
    ResponseType,
    UserTranscriptEvent,
    WarmTransfer,
)

from app.control_client import ControlClient, ControlClientError
from app.handlers.context_manager import (
    ResolutionStatus,
    apply_contextual_rate_defaults,
    build_resolution_from_semantic,
    record_kb_turn_context,
    record_kb_turn_context_from_metadata,
    resolve_followup_query,
    update_topic_context,
)
from app.handlers.escalation import (
    build_call_summary,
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
    restore_saved_workflow,
)
from app.nlu.schemas import ConfirmationSignal, Intent, NLUResult
from app.response import ResponseKey, banking_formatter, kb_responder
from app.response.rate_responder import rate_responder
from app.response.banking_formatter import RateQueryContext
from app.router.intent_router import RouteDecision, RouteTarget
from app.sanitization import redact_mobile_numbers, sanitize_text
from app.settings import settings
from app.state.conversation_state import ConversationState

_MAX_KB_QUERY_LENGTH = 500
_KB_LIMIT = 3
_FD_PRODUCTS = frozenset({"fixed_deposit", "nre_fd", "nro_fd"})
_MAX_TENURE_DAYS = Decimal("3650")
_DAYS_PER_MONTH = Decimal("365") / Decimal("12")
_RATE_ENTITY_KEYS = (
    "rate_product",
    "tenure_months",
    "tenure_days",
    "senior_citizen",
    "loan_type",
    "_rate_non_callable",
    "_rate_comparison",
    "_rate_all_details",
    "_rate_fees",
    "_rate_amount_inr",
    "_rate_question",
)
_RATE_NON_CALLABLE_RE = re.compile(
    r"(?:non[-\s]?callable|नॉन[-\s]?कॉलेबल|നോൺ[-\s]?കോളബിൾ|\bcallable\b)",
    flags=re.IGNORECASE,
)
_RATE_COMPARISON_RE = re.compile(
    r"(?:\b(?:compare|comparison|versus|vs\.?|difference|both)\b|तुलना|अंतर|दोनों|താരതമ്യം|വ്യത്യാസം|രണ്ടും)",
    flags=re.IGNORECASE,
)
_RATE_ALL_DETAILS_RE = re.compile(
    r"(?:\b(?:all\s+(?:rates?|slabs?|details?|tiers?)|every\s+slab|full\s+breakdown|complete\s+(?:rates?|slabs?))\b"
    r"|सभी\s+(?:दरें|स्लैब|विवरण)|എല്ലാ\s+(?:നിരക്കുകൾ|സ്ലാബുകൾ|വിവരങ്ങളും))",
    flags=re.IGNORECASE,
)
_RATE_FEES_RE = re.compile(
    r"(?:\b(?:processing\s+fee|fees?|charges?)\b|प्रोसेसिंग\s+फीस|शुल्क|ചാർജ്|ഫീസ്)",
    flags=re.IGNORECASE,
)
_RATE_AMOUNT_RE = re.compile(
    r"(?:₹\s*|\brs\.?\s*|\binr\s*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*(lakh|lac|lakhs|crore|crores|cr|k)?\b",
    flags=re.IGNORECASE,
)


def _extract_rate_amount_inr(query: str) -> float | None:
    """Extract an explicit deposit/balance amount in INR for savings slab selection."""
    for match in _RATE_AMOUNT_RE.finditer(query):
        unit = (match.group(2) or "").lower()
        raw = match.group(1).replace(",", "")
        matched_text = match.group(0).lower()
        has_currency = any(tok in matched_text for tok in ("₹", "rs", "inr"))
        if not unit and not has_currency:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if unit in {"lakh", "lac", "lakhs"}:
            val *= 100_000.0
        elif unit in {"crore", "crores", "cr"}:
            val *= 10_000_000.0
        elif unit == "k":
            val *= 1_000.0
        if val >= 0:
            return val
    return None


def _update_rate_query_scope(state: ConversationState, query: str, result: NLUResult) -> None:
    """Persist query-scope hints in state.entities across rate clarification turns."""
    semantic_comp = bool(result.semantic.is_comparison) if result.semantic is not None else False
    if _RATE_NON_CALLABLE_RE.search(query):
        state.entities["_rate_non_callable"] = True
    if semantic_comp or _RATE_COMPARISON_RE.search(query):
        state.entities["_rate_comparison"] = True
    if _RATE_ALL_DETAILS_RE.search(query):
        state.entities["_rate_all_details"] = True
    if _RATE_FEES_RE.search(query):
        state.entities["_rate_fees"] = True
    amount = _extract_rate_amount_inr(query)
    if amount is not None:
        state.entities["_rate_amount_inr"] = amount
    cleaned_q = query.strip()
    if cleaned_q:
        existing_q = state.entities.get("_rate_question")
        if not isinstance(existing_q, str) or not existing_q.strip():
            state.entities["_rate_question"] = cleaned_q[:_MAX_KB_QUERY_LENGTH]
        elif cleaned_q.lower() not in existing_q.lower():
            combined_q = f"{existing_q.strip()} ({cleaned_q})"
            state.entities["_rate_question"] = combined_q[:_MAX_KB_QUERY_LENGTH]
_VALID_HANDOFF_INTENT = re.compile(r"^[A-Z][A-Z_]{2,40}$")
_VALID_LOAN_KEY = re.compile(r"^[a-z0-9_]*[a-z][a-z0-9_]*$")
_FD_FUTURE = re.compile(r"\b(?:next\s+(?:month|week|year)|future\s+rate|ag(?:le|la)\s+mahin[ea])\b|अगले\s+महीने|अगले\s+माह", re.I)
_FD_MATURITY = re.compile(r"\b(?:maturity|mature|compounded|compounding)\b|मैच्योरिटी|परिपक्वता|चक्रवृद्धि", re.I)
_ANNUAL_COMPOUND = re.compile(r"\b(?:annual(?:ly)?\s+compound(?:ed|ing)?|compound(?:ed|ing)?\s+annual(?:ly)?|once\s+a\s+year)\b|साल\s+में\s+एक\s+बार|वार्षिक\s+चक्रवृद्धि", re.I)


def _explicit_fd_amount(text: str, parsed_amount: float | None) -> Decimal | None:
    """Use a public deposit amount only when the caller explicitly states one."""
    normalized = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    lakh = re.search(r"(?<!\w)(one|ek|एक|[0-9]+(?:\.[0-9]+)?)\s*(?:lakh|lac|लाख)(?!\w)", normalized, re.I)
    try:
        if lakh:
            amount = Decimal(1 if lakh[1].lower() in {"one", "ek", "एक"} else lakh[1]) * 100000
        elif parsed_amount is not None and re.search(r"₹|\b(?:rupees?|inr|rs\.?|lakh|lac)\b|रुपये|लाख", normalized, re.I):
            amount = Decimal(str(parsed_amount))
        else:
            return None
        return amount if amount.is_finite() and 0 < amount < 30000000 else None
    except InvalidOperation:
        return None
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


def _should_route_to_rate_lookup(
    query_text: str,
    *,
    continuing: bool,
    semantic_is_rate_query: bool | None = None,
) -> bool:
    """Confirm rate intent using semantic signal with deterministic safety guards."""
    has_rate_cue = bool(_RATE_INTENT_CUE_RE.search(query_text))
    has_non_rate_cue = bool(_NON_RATE_INTENT_CUE_RE.search(query_text))
    if semantic_is_rate_query is True:
        # Trust semantic rate intent for paraphrased/multilingual queries unless
        # clear non-rate cues appear without any rate cue.
        return not (has_non_rate_cue and not has_rate_cue)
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
    reason = _derive_handoff_reason(
        state,
        transcript=transcript,
        explicit_reason=explicit_reason,
    )
    # Build call summary for the human agent
    call_summary = build_call_summary(state, reason=reason, language=language)
    return {
        "reason": reason,
        "intent": intent_arg,
        "language": language,
        "call_summary": call_summary,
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
    same_context = state.handoff_context_key == context_key
    immediate_generic_followup = (
        state.handoff_flow_active
        and handoff_args["reason"] == "customer_request"
        and state.handoff_reason == "not_understood"
    )
    if (
        state.handoff_completed
        and state.handoff_queue
        and (same_context or immediate_generic_followup)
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
        state.handoff_flow_active = False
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
            state.handoff_flow_active = True
            state.frustration_turns = 0
            state.frustration_offer_made = False
            reset_failure_counters(state)
            localized = banking_formatter.format_human_handoff(ctrl_resp, language)
            # Build warm transfer info for the Voice panel
            call_summary = build_call_summary(
                state, reason=handoff_args["reason"], language=language
            )
            warm_transfer = WarmTransfer(
                queue=state.handoff_queue,
                reason=handoff_args["reason"],
                handoff_id=state.handoff_id,
                call_summary=call_summary,
            )
            return build_text_response(
                event,
                state,
                text=localized.text,
                language=localized.language,
                response_type=ResponseType.HUMAN_TRANSFER,
                warm_transfer=warm_transfer,
            )

    if ctrl_resp.status is ControlStatus.UNKNOWN:
        state.handoff_completed = False
        state.handoff_status = "uncertain"
        state.handoff_reason = handoff_args["reason"]
        state.handoff_flow_active = False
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
    state.handoff_flow_active = False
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
            offer_escalation(state, reason="not_understood")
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

    if ctrl_resp.status is ControlStatus.REFUSED:
        if ctrl_resp.error_code == "invalid_arguments":
            if product == "loan":
                state.entities["rate_product"] = "loan"
                state.entities.pop("loan_type", None)
                state.current_intent = Intent.KB_QUERY.value
                state.current_step = "collecting_rate_parameters"
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.ASK_LOAN_TYPE,
                    ResponseType.MISSING_INFORMATION,
                    nlu_language=result.language,
                )
            if product in _FD_PRODUCTS:
                state.entities["rate_product"] = product
                state.entities.pop("tenure_months", None)
                state.entities.pop("tenure_days", None)
                state.current_intent = Intent.KB_QUERY.value
                state.current_step = "collecting_rate_parameters"
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.ASK_FD_TENURE,
                    ResponseType.MISSING_INFORMATION,
                    nlu_language=result.language,
                )
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.RATE_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    if ctrl_resp.status is ControlStatus.REQUIRES:
        _complete_workflow(state)
        return build_localized_response(
            event,
            state,
            ResponseKey.RATE_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    if ctrl_resp.status is ControlStatus.FAILED:
        _complete_workflow(state)
        if ctrl_resp.error_code == "no_rate":
            return build_localized_response(
                event,
                state,
                ResponseKey.RATE_UNAVAILABLE,
                ResponseType.KB_QUERY,
                nlu_language=result.language,
            )
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason="not_understood")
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

    raw_rate_question = state.entities.get("_rate_question")
    rate_question = (
        raw_rate_question.strip()
        if isinstance(raw_rate_question, str) and raw_rate_question.strip()
        else event.transcript
    )
    rate_context = RateQueryContext(
        senior_citizen_requested=bool(state.entities.get("senior_citizen") is True),
        non_callable_requested=bool(state.entities.get("_rate_non_callable")),
        comparison_requested=bool(state.entities.get("_rate_comparison")),
        all_details_requested=bool(state.entities.get("_rate_all_details")),
        fees_requested=bool(state.entities.get("_rate_fees")),
        amount_inr=(
            float(state.entities["_rate_amount_inr"])
            if isinstance(state.entities.get("_rate_amount_inr"), (int, float))
            and not isinstance(state.entities.get("_rate_amount_inr"), bool)
            else None
        ),
    )
    _complete_workflow(state)
    if ctrl_resp.status is not ControlStatus.SUCCESS:
        return build_localized_response(
            event,
            state,
            ResponseKey.RATE_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=result.language,
        )

    reset_failure_counters(state)
    state.fd_quote = None
    if product == "fixed_deposit" and isinstance(ctrl_resp.data, Mapping):
        principal = _explicit_fd_amount(event.transcript, result.entities.amount)
        try:
            rate = Decimal(str(ctrl_resp.data.get("rate_pct")))
            if rate.is_finite() and 0 < rate <= 100:
                state.fd_quote = {"rate": float(rate), "months": arguments["tenure_months"],
                                  "days": arguments["tenure_days"]}
                if principal is not None:
                    state.fd_quote["principal"] = float(principal)
        except InvalidOperation:
            pass
    rate_product_label = {
        "fixed_deposit": "Fixed Deposit",
        "nre_fd": "NRE Fixed Deposit",
        "nro_fd": "NRO Fixed Deposit",
        "savings": "Savings Account",
        "loan": str(arguments.get("loan") or "Loan").replace("_", " ").title(),
    }.get(product, product)
    rate_topic = (
        "savings"
        if product == "savings"
        else "loan"
        if product == "loan"
        else "fixed_deposit"
    )
    update_topic_context(
        state,
        topic=rate_topic,
        product=rate_product_label,
        entities={"rate_product": product, **arguments},
    )
    try:
        rate_result = await rate_responder.generate_rate_answer(
            question=rate_question,
            control_response=ctrl_resp,
            language=language,
            rate_context=rate_context,
        )
    except Exception as exc:
        logger.warning(
            "Rate response generator failed unexpectedly (%s); using deterministic fallback.",
            type(exc).__name__,
        )
        rate_result = None

    if (
        rate_result is not None
        and rate_result.success
        and not rate_result.use_fallback
        and rate_result.spoken_text
    ):
        return build_text_response(
            event,
            state,
            text=rate_result.spoken_text,
            language=rate_result.language,
            response_type=ResponseType.KB_QUERY,
        )

    localized = banking_formatter.format_control_response(
        Operation.GET_RATE,
        ctrl_resp,
        language,
        rate_context=rate_context,
    )
    from app.response.spoken_numbers import format_spoken_text

    out_text = format_spoken_text(localized.text, localized.language)
    return build_text_response(
        event,
        state,
        text=out_text,
        language=localized.language,
        response_type=ResponseType.KB_QUERY,
    )


async def _execute_kb_search(
    event: UserTranscriptEvent,
    result: NLUResult | None,
    state: ConversationState,
    client: ControlClient,
    *,
    query_override: str | None = None,
    skip_clarification: bool = False,
    on_kb_processing_started: Callable[[str], Awaitable[None]] | None = None,
) -> AgentResponseEvent:
    nlu_lang = result.language if result is not None else None
    language = _preferred_language(
        nlu_lang,
        event.detected_language,
        state.current_language,
    )
    raw_query = query_override if query_override is not None else event.transcript
    sanitized_raw = _sanitize_kb_query(raw_query)
    if state.pending_action is None:
        _complete_workflow(state)
    if sanitized_raw is None:
        return build_localized_response(
            event,
            state,
            ResponseKey.CLARIFICATION,
            ResponseType.CLARIFICATION,
            nlu_language=nlu_lang,
        )

    mutual_fund_risk = bool(re.search(r"\bmutual\s+funds?\b", sanitized_raw, re.I)
                            and re.search(r"\b(?:risk|returns?|guaranteed?)\b", sanitized_raw, re.I))
    if skip_clarification or mutual_fund_risk:
        sanitized_query = sanitized_raw
        active_product_hint = "AU Mutual Funds" if mutual_fund_risk else state.dialogue_context.active_product or state.active_product
        comparison_options: list[str] | None = None
        kb_limit = _KB_LIMIT
        inferred_topic: str | None = state.dialogue_context.topic or state.current_topic
        inferred_product: str | None = active_product_hint
        is_comparison = False
        english_query_hint: str | None = None
    else:
        semantic_hints = result.semantic if result is not None else None
        resolution = build_resolution_from_semantic(sanitized_raw, semantic_hints, state)
        if resolution is None:
            resolution = resolve_followup_query(sanitized_raw, state)
        if resolution.incomplete_fragment:
            state.dialogue_context.ambiguity_reason = "incomplete_fragment"
            state.dialogue_context.context_confidence = resolution.confidence
            return build_localized_response(
                event,
                state,
                ResponseKey.CLARIFICATION_TOPIC_OPTIONS,
                ResponseType.CLARIFICATION,
                nlu_language=nlu_lang,
            )
        if resolution.suggested_product_correction is not None:
            state.pending_clarification_product = resolution.suggested_product_correction
            state.pending_clarification_query = sanitized_raw
            state.dialogue_context.ambiguity_reason = resolution.ambiguity_reason
            state.dialogue_context.context_confidence = resolution.confidence
            return build_localized_response(
                event,
                state,
                ResponseKey.CONFIRM_PRODUCT_CORRECTION,
                ResponseType.MISSING_INFORMATION,
                nlu_language=nlu_lang,
                suggested_product=resolution.suggested_product_correction,
            )
        if resolution.status is ResolutionStatus.AMBIGUOUS or resolution.ambiguous:
            state.dialogue_context.ambiguity_reason = resolution.ambiguity_reason
            state.dialogue_context.context_confidence = resolution.confidence
            if (
                resolution.ambiguity_reason == "descriptor_unverified"
                and resolution.requested_descriptor
                and resolution.available_options
            ):
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.CLARIFICATION_DESCRIPTOR_UNVERIFIED,
                    ResponseType.CLARIFICATION,
                    nlu_language=nlu_lang,
                    descriptor=resolution.requested_descriptor,
                    options=", ".join(resolution.available_options),
                )
            if resolution.available_options:
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.CLARIFICATION_CHOOSE_OPTION,
                    ResponseType.CLARIFICATION,
                    nlu_language=nlu_lang,
                    options=", ".join(resolution.available_options),
                )
            return build_localized_response(
                event,
                state,
                ResponseKey.CLARIFICATION_WHICH_PRODUCT,
                ResponseType.CLARIFICATION,
                nlu_language=nlu_lang,
            )
        sanitized_query = _sanitize_kb_query(resolution.resolved_query) or sanitized_raw
        english_query_hint = resolution.english_retrieval_query
        is_comparison = resolution.is_comparison
        comparison_options = list(resolution.comparison_options) or None
        kb_limit = min(5, max(_KB_LIMIT, len(comparison_options))) if comparison_options else _KB_LIMIT
        inferred_topic = resolution.inferred_topic
        inferred_product = resolution.inferred_product
        active_product_hint = (
            None
            if is_comparison
            else (resolution.inferred_product or state.dialogue_context.active_product or state.active_product)
        )

    retrieval_query = sanitized_query
    if not settings.kb_retrieval_use_original_language and english_query_hint:
        safe_english = _sanitize_kb_query(english_query_hint)
        if safe_english:
            retrieval_query = safe_english

    request = ControlRequest(
        call_session_id=state.call_session_id,
        turn_id=event.turn_id,
        operation=Operation.SEARCH_KNOWLEDGE,
        arguments={"query": retrieval_query, "limit": kb_limit},
    )
    if on_kb_processing_started is not None:
        await on_kb_processing_started(language)
    try:
        ctrl_resp = await client.submit_control(request)
    except ControlClientError:
        state.backend_failures += 1
        state.failed_turns += 1
        if (
            state.backend_failures >= settings.escalation_backend_failure_threshold
            and can_offer_proactive_escalation(state)
        ):
            offer_escalation(state, reason="not_understood")
            return build_localized_response(
                event,
                state,
                ResponseKey.ESCALATION_OFFER_BACKEND,
                ResponseType.KB_QUERY,
                nlu_language=nlu_lang,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.KB_UNAVAILABLE,
            ResponseType.KB_QUERY,
            nlu_language=nlu_lang,
        )

    if (mutual_fund_risk and ctrl_resp.status is ControlStatus.SUCCESS
            and re.search(r"\b(?:risk|guaranteed?)\b", sanitized_raw, re.I)):
        passages = ctrl_resp.data.get("passages", [])
        if isinstance(passages, list) and any(
            isinstance(passage, dict) and "mutual fund investments are subject to market risks" in str(passage.get("text", "")).casefold()
            for passage in passages
        ):
            reset_failure_counters(state)
            update_topic_context(state, topic="mutual_funds", product="AU Mutual Funds")
            return build_localized_response(event, state, ResponseKey.MUTUAL_FUND_RISK, ResponseType.KB_QUERY, nlu_language=nlu_lang)

    try:
        kb_result = await kb_responder.generate_answer(
            question=sanitized_query,
            control_response=ctrl_resp,
            language=language,
            active_product=active_product_hint,
            comparison_options=comparison_options,
        )
    except Exception as exc:
        logger.warning(
            "KB response generator failed unexpectedly (%s); using deterministic fallback. call_session_id=%s turn_id=%s",
            type(exc).__name__,
            state.call_session_id,
            event.turn_id,
        )
        localized = banking_formatter.format_knowledge_search(
            ctrl_resp.data if isinstance(ctrl_resp.data, Mapping) else None,
            language,
        )
        from app.response.spoken_numbers import format_spoken_text

        return build_text_response(
            event,
            state,
            text=format_spoken_text(localized.text, localized.language),
            language=localized.language,
            response_type=ResponseType.KB_QUERY,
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
                nlu_language=nlu_lang,
            )
        if can_offer_proactive_escalation(state):
            offer_escalation(state, reason="not_understood")
            return build_localized_response(
                event,
                state,
                ResponseKey.KB_EMPTY_OFFER,
                ResponseType.KB_QUERY,
                nlu_language=nlu_lang,
            )
        if state.handoff_completed:
            return build_localized_response(
                event,
                state,
                ResponseKey.KB_EMPTY_HANDOFF_RECORDED,
                ResponseType.KB_QUERY,
                nlu_language=nlu_lang,
            )
        return build_localized_response(
            event,
            state,
            ResponseKey.KB_EMPTY,
            ResponseType.KB_QUERY,
            nlu_language=nlu_lang,
        )
    elif kb_result.used_fallback:
        if ctrl_resp.status is not ControlStatus.SUCCESS:
            state.backend_failures += 1
            state.failed_turns += 1
            if (
                state.backend_failures >= settings.escalation_backend_failure_threshold
                and can_offer_proactive_escalation(state)
            ):
                offer_escalation(state, reason="not_understood")
                return build_localized_response(
                    event,
                    state,
                    ResponseKey.ESCALATION_OFFER_BACKEND,
                    ResponseType.KB_QUERY,
                    nlu_language=nlu_lang,
                )
    else:
        reset_failure_counters(state)
        raw_passages = (
            ctrl_resp.data.get("passages")
            if isinstance(ctrl_resp.data, Mapping) and isinstance(ctrl_resp.data.get("passages"), list)
            else None
        )
        applied_metadata = record_kb_turn_context_from_metadata(
            state,
            resolved_query=sanitized_query,
            mentioned_options=kb_result.mentioned_options,
            inferred_topic=inferred_topic,
            inferred_product=inferred_product,
            is_comparison=is_comparison or kb_result.comparison_performed,
        )
        if not applied_metadata:
            record_kb_turn_context(
                state,
                resolved_query=sanitized_query,
                answer_text=kb_result.text,
                passages=raw_passages,
                inferred_topic=inferred_topic,
                inferred_product=inferred_product,
                is_comparison=is_comparison,
            )

    out_text = kb_result.spoken_text or kb_result.text
    return build_text_response(
        event,
        state,
        text=out_text,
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
    skip_clarification: bool = False,
    on_kb_processing_started: Callable[[str], Awaitable[None]] | None = None,
) -> AgentResponseEvent:
    query = query_override if query_override is not None else event.transcript
    fd_context = state.dialogue_context.topic == "fixed_deposit" or result.entities.rate_product is not None or bool(re.search(r"\bfd\b|fixed\s+deposit|एफडी|फिक्स्ड\s+डिपॉजिट", query, re.I))
    if fd_context and _FD_FUTURE.search(query) and _RATE_INTENT_CUE_RE.search(query):
        _complete_workflow(state)
        return build_localized_response(event, state, ResponseKey.FD_FUTURE_RATE_UNAVAILABLE, ResponseType.KB_QUERY, nlu_language=result.language)
    if fd_context and _FD_MATURITY.search(query) and not re.search(r"\bmy\s+(?:existing\s+)?fd\b|मेरी\s+एफडी", query, re.I):
        quote = state.fd_quote if state.dialogue_context.topic == "fixed_deposit" else None
        key = ResponseKey.FD_MATURITY_TERMS_REQUIRED
        values = {}
        principal = _explicit_fd_amount(query, result.entities.amount)
        if principal is None and quote and "principal" in quote:
            principal = Decimal(str(quote["principal"]))
        requested_months = result.entities.tenure_months
        requested_days = result.entities.tenure_days
        if (quote and principal is not None and _ANNUAL_COMPOUND.search(query)
                and quote["days"] == 0 and quote["months"] > 0 and quote["months"] % 12 == 0
                and requested_months in (None, quote["months"]) and requested_days in (None, 0)):
            rate = Decimal(str(quote["rate"]))
            years = int(quote["months"]) // 12
            maturity = (principal * (1 + rate / 100) ** years).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            key = ResponseKey.FD_MATURITY_ESTIMATE
            values = {"principal": f"INR {principal:,.2f}", "rate": str(rate), "years": years, "maturity": f"INR {maturity:,.2f}"}
        _complete_workflow(state)
        return build_localized_response(event, state, key, ResponseType.KB_QUERY, nlu_language=result.language, **values)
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

    effective_query = query_override if query_override is not None else event.transcript
    _update_rate_query_scope(state, effective_query, result)
    inferred_rate_followup = False
    if not continuing:
        had_rate_product = bool(state.entities.get("rate_product"))
        state.entities = apply_contextual_rate_defaults(state, state.entities, effective_query)
        inferred_rate_followup = not had_rate_product and bool(state.entities.get("rate_product"))
    rate_product = state.entities.get("rate_product")
    semantic_is_rate = result.semantic.is_rate_query if result.semantic is not None else None
    if (
        isinstance(rate_product, str)
        and rate_product.strip()
        and _should_route_to_rate_lookup(
            effective_query,
            continuing=continuing or inferred_rate_followup,
            semantic_is_rate_query=semantic_is_rate,
        )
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
        skip_clarification=skip_clarification,
        on_kb_processing_started=on_kb_processing_started,
    )


async def handle_step3c_turn(
    decision: RouteDecision,
    event: UserTranscriptEvent,
    result: NLUResult,
    state: ConversationState,
    client: ControlClient,
    *,
    on_kb_processing_started: Callable[[str], Awaitable[None]] | None = None,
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
            on_kb_processing_started=on_kb_processing_started,
        )

    if (
        decision.target == RouteTarget.CONTINUE_WORKFLOW
        and decision.workflow_intent == Intent.KB_QUERY
    ):
        kb_response = await _handle_kb_or_rate_turn(
            event,
            result,
            state,
            client,
            continuing=True,
            on_kb_processing_started=on_kb_processing_started,
        )
        resumed_note = restore_saved_workflow(state, language=kb_response.response_language)
        if resumed_note:
            return kb_response.model_copy(
                update={"spoken_response": f"{kb_response.spoken_response} {resumed_note}"}
            )
        return kb_response

    if (
        decision.target == RouteTarget.HANDLE_WORKFLOW_SWITCH_CONFIRMATION
        and state.pending_switch is not None
        and state.pending_switch.target_intent == Intent.KB_QUERY
        and result.intent != Intent.CANCELLATION
        and result.confirmation_signal == ConfirmationSignal.YES
    ):
        pending_switch = state.pending_switch
        should_preserve = pending_switch.previous_intent in {
            Intent.BLOCK_CARD,
            Intent.CARD_CONTROL,
            Intent.PERSONAL_BANKING_QUERY,
        } or pending_switch.previous_pending_action is not None or (
            pending_switch.previous_pending_control_request is not None
        )
        saved_auth_intent = (
            pending_switch.previous_pending_auth_intent
            if pending_switch.previous_pending_auth_intent is not None
            else state.pending_auth_intent
        )
        saved_suffix_turns = (
            pending_switch.previous_card_suffix_turn_ids
            if pending_switch.previous_card_suffix_turn_ids
            else tuple(state.card_suffix_turn_ids)
        )
        state.pending_switch = None
        state.current_intent = None
        state.entities = {}
        state.pending_auth_intent = None
        state.pending_control_request = None
        state.pending_action = None
        state.card_suffix_turn_ids = []
        if should_preserve:
            state.saved_workflow = pending_switch.model_copy(
                update={
                    "previous_pending_auth_intent": saved_auth_intent,
                    "previous_card_suffix_turn_ids": saved_suffix_turns,
                },
                deep=True,
            )

        raw_rate_product = pending_switch.target_entities.get("rate_product")
        rate_product = raw_rate_product.strip() if isinstance(raw_rate_product, str) else ""
        if not pending_switch.target_query:
            if rate_product in {"savings", "fixed_deposit", "nre_fd", "nro_fd", "loan"}:
                state.current_intent = Intent.KB_QUERY.value
                merged = dict(pending_switch.target_entities)
                for key, value in result.entities.model_dump(
                    mode="json",
                    exclude_none=True,
                ).items():
                    if value != "UNKNOWN":
                        merged[key] = value
                state.entities = merged
                kb_response = await _execute_rate_lookup(
                    event,
                    result,
                    state,
                    client,
                    product=rate_product,
                )
            else:
                kb_response = build_localized_response(
                    event,
                    state,
                    ResponseKey.CLARIFICATION,
                    ResponseType.CLARIFICATION,
                    nlu_language=result.language,
                )
        else:
            kb_response = await _handle_kb_or_rate_turn(
                event,
                result,
                state,
                client,
                continuing=False,
                initial_entities=pending_switch.target_entities,
                query_override=pending_switch.target_query,
                on_kb_processing_started=on_kb_processing_started,
            )

        resumed_note = restore_saved_workflow(state, language=kb_response.response_language)
        if resumed_note:
            return kb_response.model_copy(
                update={"spoken_response": f"{kb_response.spoken_response} {resumed_note}"}
            )
        return kb_response

    return None
