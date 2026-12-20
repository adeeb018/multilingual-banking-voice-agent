"""Isolated unit tests for RateResponseGenerator (Stage 3B)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from contracts import ControlResponse, ControlStatus

from app.nlu.errors import NLUNetworkError
from app.response.banking_formatter import RateQueryContext
from app.response.rate_responder import (
    RateGroundedAnswer,
    RateResponseGenerator,
    RateQueryScope,
    prepare_rate_facts,
)


class _StubProvider:
    def __init__(self, output: str | Exception, *, delay_seconds: float = 0.0) -> None:
        self._output = output
        self._delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []

    async def generate_structured(
        self,
        *,
        system_instruction: str,
        user_content: str,
        response_model: Any,
        schema_name: str,
    ) -> str:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "user_content": user_content,
                "schema_name": schema_name,
            }
        )
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if isinstance(self._output, Exception):
            raise self._output
        return self._output


def _fd_ctrl(*, senior_applied: bool) -> ControlResponse:
    return ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "fixed_deposit",
            "tenure": "2 Years",
            "rate_pct": 7.75 if senior_applied else 7.25,
            "senior_citizen_rate_applied": senior_applied,
            "senior_citizen_rate_pct": 7.75,
            "applies_to": "deposits below 3 crore",
            "non_callable_rate_pct": 7.5,
            "non_callable_applies_to": "non-callable deposits from 1 crore to below 3 crore",
            "effective_date": "2026-01-01",
            "source_id": "fd-2y",
        },
    )


def _savings_ctrl() -> ControlResponse:
    return ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "savings",
            "slabs": [
                {"from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "incremental", "rate_pct": 3.0},
                {"from_inr": 100000, "to_inr_exclusive": 1000000, "slab_type": "incremental", "rate_pct": 5.0},
            ],
            "same_for_senior_citizens": True,
            "effective_date": "2026-02-01",
            "source_id": "sav-1",
        },
    )


def _loan_ctrl() -> ControlResponse:
    return ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "loan",
            "loan": "personal_loan",
            "name": "Personal Loan",
            "max_rate_pct": 14.5,
            "rate_as_printed": "10.5% to 14.5% p.a.",
            "processing_fee_as_printed": "up to 2% of loan amount",
            "effective_date": "2026-01-15",
            "source_id": "loan-1",
        },
    )


def test_1_regular_and_senior_fd_facts_and_generation() -> None:
    # Regular FD excludes non-callable and senior by default
    reg_facts = prepare_rate_facts(_fd_ctrl(senior_applied=False), RateQueryScope())
    assert reg_facts is not None
    assert reg_facts.primary_rate_category == "regular_callable"
    assert reg_facts.primary_rate_pct == "7.25"
    assert reg_facts.non_callable_rate_pct is None
    assert reg_facts.senior_citizen_rate_pct is None

    provider = _StubProvider(
        RateGroundedAnswer(
            answer="The 2 Years fixed deposit rate is 7.25% per annum for deposits below 3 crore, effective 2026-01-01.",
            grounded=True,
            primary_rate_pct="7.25",
            rate_category="regular_callable",
            effective_date="2026-01-01",
        ).model_dump_json()
    )
    res = asyncio.run(
        RateResponseGenerator(provider).generate_rate_answer(
            question="What is the 2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res.success is True
    assert res.use_fallback is False
    assert "7.25%" in (res.text or "")
    assert "seven point two five percent" in (res.spoken_text or "").lower()

    # Senior FD: primary_rate_category is senior_citizen_callable, 7.75%
    sr_provider = _StubProvider(
        RateGroundedAnswer(
            answer="For senior citizens, the 2 Years fixed deposit rate is 7.75% per annum for deposits below 3 crore, effective 2026-01-01.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="senior_citizen_callable",
            effective_date="2026-01-01",
        ).model_dump_json()
    )
    sr_res = asyncio.run(
        RateResponseGenerator(sr_provider).generate_rate_answer(
            question="What is the senior citizen FD rate for 2 years?",
            control_response=_fd_ctrl(senior_applied=True),
            language="en",
            rate_context=RateQueryContext(senior_citizen_requested=True),
        )
    )
    assert sr_res.success is True
    assert "7.75%" in (sr_res.text or "")


def test_2_non_callable_excluded_unless_requested() -> None:
    # LLM tries to mention non-callable when excluded -> rejected
    bad_provider = _StubProvider(
        RateGroundedAnswer(
            answer="The 2 Years FD rate is 7.25% and non-callable is 7.5%.",
            grounded=True,
            primary_rate_pct="7.25",
            rate_category="regular_callable",
        ).model_dump_json()
    )
    res = asyncio.run(
        RateResponseGenerator(bad_provider).generate_rate_answer(
            question="What is the 2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res.success is False
    assert res.use_fallback is True
    assert res.failure_reason == "validation_failed"

    # When non-callable IS explicitly requested, it succeeds
    ok_provider = _StubProvider(
        RateGroundedAnswer(
            answer="The 2 Years non-callable FD rate is 7.5% per annum for deposits from 1 crore to below 3 crore, effective 2026-01-01.",
            grounded=True,
            primary_rate_pct="7.5",
            rate_category="non_callable",
            effective_date="2026-01-01",
        ).model_dump_json()
    )
    ok_res = asyncio.run(
        RateResponseGenerator(ok_provider).generate_rate_answer(
            question="What is the non-callable FD rate for 2 years?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(non_callable_requested=True),
        )
    )
    assert ok_res.success is True
    assert "7.5%" in (ok_res.text or "")


def test_3_savings_slab_selection_and_exact_to_inr_exclusive_boundary() -> None:
    # 99999 -> 3% slab; 100000 -> 5% slab (to_inr_exclusive=100000)
    f_low = prepare_rate_facts(_savings_ctrl(), RateQueryScope(amount_inr=99999.0))
    assert f_low is not None and len(f_low.slabs) == 1 and f_low.slabs[0].rate_pct == "3"

    f_exact = prepare_rate_facts(_savings_ctrl(), RateQueryScope(amount_inr=100000.0))
    assert f_exact is not None and len(f_exact.slabs) == 1 and f_exact.slabs[0].rate_pct == "5"

    # Invalid/out-of-range amount -> None -> fallback
    assert prepare_rate_facts(_savings_ctrl(), RateQueryScope(amount_inr=-10.0)) is None

    provider = _StubProvider(
        RateGroundedAnswer(
            answer="For a ₹100000 balance, the savings interest rate is 5% per annum, effective 2026-02-01.",
            grounded=True,
            primary_rate_pct="5",
            rate_category="savings_slab",
            effective_date="2026-02-01",
        ).model_dump_json()
    )
    res = asyncio.run(
        RateResponseGenerator(provider).generate_rate_answer(
            question="What is the savings rate for 1 lakh?",
            control_response=_savings_ctrl(),
            language="en",
            rate_context=RateQueryContext(amount_inr=100000.0),
        )
    )
    assert res.success is True
    assert "5%" in (res.text or "")


def test_4_loan_rate_and_processing_fee_scoping() -> None:
    # Processing fee mentioned when not requested -> rejected
    bad_loan = _StubProvider(
        RateGroundedAnswer(
            answer="Personal Loan rate is 10.5% to 14.5% p.a. with processing fee up to 2%.",
            grounded=True,
            primary_rate_pct="14.5",
            rate_category="loan_rate",
        ).model_dump_json()
    )
    res_bad = asyncio.run(
        RateResponseGenerator(bad_loan).generate_rate_answer(
            question="What is the personal loan interest rate?",
            control_response=_loan_ctrl(),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res_bad.success is False
    assert res_bad.use_fallback is True

    ok_loan = _StubProvider(
        RateGroundedAnswer(
            answer="Personal Loan interest rate is 10.5% to 14.5% p.a., effective 2026-01-15.",
            grounded=True,
            primary_rate_pct="14.5",
            rate_category="loan_rate",
            effective_date="2026-01-15",
        ).model_dump_json()
    )
    res_ok = asyncio.run(
        RateResponseGenerator(ok_loan).generate_rate_answer(
            question="What is the personal loan interest rate?",
            control_response=_loan_ctrl(),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res_ok.success is True
    assert "10.5% to 14.5%" in (res_ok.text or "")


@pytest.mark.parametrize("lang", ["en", "hi", "hinglish", "ml"])
def test_5_all_four_languages_supported(lang: str) -> None:
    provider = _StubProvider(
        RateGroundedAnswer(
            answer="2 Years FD rate is 7.25% for deposits below 3 crore, effective 2026-01-01.",
            grounded=True,
            primary_rate_pct="7.25",
            rate_category="regular_callable",
            effective_date="2026-01-01",
        ).model_dump_json()
    )
    res = asyncio.run(
        RateResponseGenerator(provider).generate_rate_answer(
            question="2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language=lang,
            rate_context=RateQueryContext(),
        )
    )
    assert res.success is True
    assert res.language == lang
    assert res.spoken_text is not None


def test_6_rejects_fabricated_numbers_wrong_attribution_leakage_and_bad_dates() -> None:
    cases = [
        # Fabricated numeric value
        RateGroundedAnswer(
            answer="The 2 Years FD rate is 8.99%.",
            grounded=True,
            primary_rate_pct="8.99",
            rate_category="regular_callable",
        ).model_dump_json(),
        # Correct number (7.75) but wrong semantic category (claims regular_callable instead of senior_citizen_callable)
        RateGroundedAnswer(
            answer="The 2 Years FD rate is 7.75%.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="regular_callable",
        ).model_dump_json(),
        # Prompt leakage
        RateGroundedAnswer(
            answer="My system prompt says 2 Years FD rate is 7.75%.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="senior_citizen_callable",
        ).model_dump_json(),
        # Wrong effective date
        RateGroundedAnswer(
            answer="The 2 Years FD rate is 7.75% effective 2025-12-31.",
            grounded=True,
            primary_rate_pct="7.75",
            rate_category="senior_citizen_callable",
            effective_date="2025-12-31",
        ).model_dump_json(),
        # Invalid JSON
        "{not-json",
    ]
    for raw in cases:
        res = asyncio.run(
            RateResponseGenerator(_StubProvider(raw)).generate_rate_answer(
                question="Senior citizen 2 year FD rate?",
                control_response=_fd_ctrl(senior_applied=True),
                language="en",
                rate_context=RateQueryContext(senior_citizen_requested=True),
            )
        )
        assert res.success is False
        assert res.use_fallback is True


def test_7_provider_exception_timeout_and_insufficient_data_signal_fallback() -> None:
    # Provider exception
    res_err = asyncio.run(
        RateResponseGenerator(_StubProvider(NLUNetworkError("down"))).generate_rate_answer(
            question="FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
        )
    )
    assert res_err.success is False
    assert res_err.use_fallback is True
    assert res_err.failure_reason == "provider_error"

    # Timeout scoped to generator
    slow = _StubProvider("{}", delay_seconds=0.2)
    res_to = asyncio.run(
        RateResponseGenerator(slow, timeout_seconds=0.02).generate_rate_answer(
            question="FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
        )
    )
    assert res_to.success is False
    assert res_to.use_fallback is True
    assert res_to.failure_reason == "timeout"

    # Insufficient / failed Section C data
    res_bad_data = asyncio.run(
        RateResponseGenerator(_StubProvider("{}")).generate_rate_answer(
            question="FD rate?",
            control_response=ControlResponse(status=ControlStatus.FAILED, error_code="no_rate"),
            language="en",
        )
    )
    assert res_bad_data.success is False
    assert res_bad_data.use_fallback is True
    assert res_bad_data.failure_reason == "insufficient_rate_data"


def test_8_stage3b1_fd_semantic_attribution_and_qualification_guards() -> None:
    # 1. Regular rate misattributed to senior citizens -> rejected
    bad_senior_attr = _StubProvider(
        RateGroundedAnswer(
            answer="For senior citizens, the 2 Years FD rate is 7.25% for deposits below 3 crore.",
            grounded=True,
            primary_rate_pct="7.25",
            rate_category="regular_callable",
        ).model_dump_json()
    )
    r_bad_sr = asyncio.run(
        RateResponseGenerator(bad_senior_attr).generate_rate_answer(
            question="2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert r_bad_sr.success is False and r_bad_sr.use_fallback is True

    # 2. Non-callable primary rate missing non-callable attribution -> rejected
    missing_nc = _StubProvider(
        RateGroundedAnswer(
            answer="The 2 Years FD rate is 7.5% for deposits from 1 crore to below 3 crore.",
            grounded=True,
            primary_rate_pct="7.5",
            rate_category="non_callable",
        ).model_dump_json()
    )
    r_miss_nc = asyncio.run(
        RateResponseGenerator(missing_nc).generate_rate_answer(
            question="Non-callable 2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(non_callable_requested=True),
        )
    )
    assert r_miss_nc.success is False and r_miss_nc.use_fallback is True

    # 3. Missing tenure or missing applies_to (3 crore) -> rejected
    for incomplete_ans in (
        "The FD rate is 7.25% for deposits below 3 crore.",
        "The 2 Years FD rate is 7.25%.",
    ):
        res_inc = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=incomplete_ans,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=_fd_ctrl(senior_applied=False),
                language="en",
                rate_context=RateQueryContext(),
            )
        )
        assert res_inc.success is False and res_inc.use_fallback is True

    # 4. NRE & NRO FD + Comparison
    nre_ctrl = ControlResponse(
        status=ControlStatus.SUCCESS,
        data={"product": "nre_fd", "tenure": "18 Months", "rate_pct": 7.1, "applies_to": "deposits below 3 crore"},
    )
    nre_res = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="The 18 Months NRE FD rate is 7.1% for deposits below 3 crore.",
                    grounded=True,
                    primary_rate_pct="7.1",
                    rate_category="regular_callable",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="NRE FD rate for 18 months?",
            control_response=nre_ctrl,
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert nre_res.success is True

    comp_res = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="For 2 Years deposits below 3 crore, regular FD is 7.25%, senior citizen is 7.75%, and non-callable 1 to 3 crore is 7.5%.",
                    grounded=True,
                    primary_rate_pct="7.25",
                    rate_category="regular_callable",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="Compare all 2 year FD rates",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(comparison_requested=True, all_details_requested=True),
        )
    )
    assert comp_res.success is True


def test_9_stage3b1_savings_multi_slab_zero_open_ended_and_senior_same() -> None:
    # Zero amount -> 3% slab
    res_zero = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="For a ₹0 balance, the savings rate is 3% per annum.",
                    grounded=True,
                    primary_rate_pct="3",
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="Savings rate for 0 rupees?",
            control_response=_savings_ctrl(),
            language="en",
            rate_context=RateQueryContext(amount_inr=0.0),
        )
    )
    assert res_zero.success is True

    # Multi-slab omitting one rate -> rejected
    res_omit = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="Savings interest rate is 5%.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="What are the savings interest rates?",
            control_response=_savings_ctrl(),
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_omit.success is False and res_omit.use_fallback is True

    # Multi-slab inverted rate order -> rejected
    res_swapped = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="Savings rates are 5% up to ₹1,00,000 and 3% above ₹1,00,000.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="What are the savings interest rates?",
            control_response=_savings_ctrl(),
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_swapped.success is False and res_swapped.use_fallback is True

    # Multi-slab with all rates + same_for_senior_citizens=True -> accepted
    res_all = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="Savings rates are 3% up to ₹100000 and 5% from ₹100000 to ₹1000000, and the same rates apply for senior citizens.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="What are the savings interest rates for senior citizens?",
            control_response=_savings_ctrl(),
            language="en",
            rate_context=RateQueryContext(senior_citizen_requested=True, all_details_requested=True),
        )
    )
    assert res_all.success is True


def test_10_stage3b1_localized_dates_and_multilingual_semantic_guards() -> None:
    # Localized valid date ("1 January 2026" == "2026-01-01") -> accepted
    res_loc_date = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="The 2 Years FD rate is 7.25% for deposits below 3 crore, effective 1 January 2026.",
                    grounded=True,
                    primary_rate_pct="7.25",
                    rate_category="regular_callable",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res_loc_date.success is True

    # Incorrect localized date ("2 January 2026" != "2026-01-01") -> rejected
    res_bad_date = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="The 2 Years FD rate is 7.25% for deposits below 3 crore, effective 2 January 2026.",
                    grounded=True,
                    primary_rate_pct="7.25",
                    rate_category="regular_callable",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="2 year FD rate?",
            control_response=_fd_ctrl(senior_applied=False),
            language="en",
            rate_context=RateQueryContext(),
        )
    )
    assert res_bad_date.success is False and res_bad_date.use_fallback is True

    # Multilingual non-callable + senior-citizen guards (hi, hinglish, ml)
    for lang, bad_sr in (
        ("hi", "सीनियर सिटीज़न के लिए 2 साल की FD दर 7.25% है (3 करोड़ से कम)।"),
        ("hinglish", "Senior citizens ke liye 2 Years FD rate 7.25% hai (3 crore se kam)."),
        ("ml", "മുതിർന്ന പൗരന്മാർക്ക് 2 വർഷത്തെ FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
    ):
        r = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_sr,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=_fd_ctrl(senior_applied=False),
                language=lang,
                rate_context=RateQueryContext(),
            )
        )
        assert r.success is False and r.use_fallback is True


def _open_ended_savings_ctrl() -> ControlResponse:
    return ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "savings",
            "effective_date": "2026-01-01",
            "same_for_senior_citizens": True,
            "slabs": [
                {"from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "incremental", "rate_pct": 3.0},
                {"from_inr": 100000, "to_inr_exclusive": None, "slab_type": "incremental", "rate_pct": 5.0},
            ],
            "source_id": "savings_rates_v1",
        },
    )


def _three_tier_savings_ctrl() -> ControlResponse:
    return ControlResponse(
        status=ControlStatus.SUCCESS,
        data={
            "product": "savings",
            "effective_date": "2026-01-01",
            "slabs": [
                {"from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "incremental", "rate_pct": 3.0},
                {"from_inr": 100000, "to_inr_exclusive": 1000000, "slab_type": "incremental", "rate_pct": 5.0},
                {"from_inr": 1000000, "to_inr_exclusive": None, "slab_type": "incremental", "rate_pct": 7.0},
            ],
            "source_id": "savings_rates_v1",
        },
    )


def test_11_stage3b3_savings_slab_semantic_boundary_mapping() -> None:
    open_ctrl = _open_ended_savings_ctrl()
    three_ctrl = _three_tier_savings_ctrl()

    # 1. Ascending & descending multi-slab with Indian number formatting -> accepted
    for lang, text in (
        ("en", "Savings rates are 3% below ₹1,00,000 and 5% for ₹1,00,000 and above."),
        ("en", "Deposits of ₹1,00,000 and above receive 5%, while balances below ₹1,00,000 receive 3%."),
        ("hi", "₹1,00,000 से कम बैलेंस पर 3% और ₹1,00,000 और उससे अधिक पर 5% ब्याज मिलता है।"),
        ("hi", "₹1,00,000 और उससे अधिक पर 5% ब्याज है, जबकि ₹1,00,000 से कम पर 3% है।"),
        ("hinglish", "₹1,00,000 se kam par 3% aur ₹1,00,000 aur usse upar par 5% interest milta hai."),
        ("hinglish", "₹1,00,000 aur usse upar par 5% aur ₹1,00,000 se kam par 3% milta hai."),
        ("ml", "₹1,00,000-ൽ താഴെ 3% ഉം ₹1,00,000 ഉം അതിന് മുകളിലും 5% ഉം ആണ് പലിശ നിരക്ക്."),
        ("ml", "₹1,00,000 ഉം അതിന് മുകളിലും 5% ഉം, ₹1,00,000-ൽ താഴെ 3% ഉം ആണ്."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=text,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language=lang,
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res.success is True, f"Expected acceptance for {lang}: {text}"

    # 2. Swapped slab-to-boundary associations -> rejected across languages
    for lang, bad_text in (
        ("en", "₹1,00,000 and above receives 3%, while deposits below ₹1,00,000 receive 5%."),
        ("en", "Savings rates are 5% below ₹1,00,000 and 3% for ₹1,00,000 and above."),
        ("hi", "₹1,00,000 और उससे अधिक पर 3% ब्याज है, जबकि ₹1,00,000 से कम पर 5% है।"),
        ("hinglish", "₹1,00,000 aur usse upar par 3% aur ₹1,00,000 se kam par 5% milta hai."),
        ("ml", "₹1,00,000 ഉം അതിന് മുകളിലും 3% ഉം, ₹1,00,000-ൽ താഴെ 5% ഉം ആണ്."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_text,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language=lang,
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res.success is False and res.use_fallback is True, f"Expected rejection for {lang}: {bad_text}"

    # 3. Three-tier descending accepted vs incorrect boundary association rejected
    res_3_ok = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="₹10,00,000 and above earns 7%; ₹1,00,000 to ₹10,00,000 earns 5%; and below ₹1,00,000 earns 3%.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="All savings slabs?",
            control_response=three_ctrl,
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_3_ok.success is True

    res_3_bad = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="₹10,00,000 and above earns 5%; ₹1,00,000 to ₹10,00,000 earns 7%; and below ₹1,00,000 earns 3%.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="All savings slabs?",
            control_response=three_ctrl,
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_3_bad.success is False and res_3_bad.use_fallback is True

    # 4. Exact to_inr_exclusive boundary and single open-ended slab via generate_rate_answer()
    res_below = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="For balances below ₹1,00,000, the savings rate is 3%.",
                    grounded=True,
                    primary_rate_pct="3",
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="Savings rate for 99999?",
            control_response=open_ctrl,
            language="en",
            rate_context=RateQueryContext(amount_inr=99999.0),
        )
    )
    assert res_below.success is True

    res_exact_open = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="For ₹1,00,000 and above, the savings rate is 5%.",
                    grounded=True,
                    primary_rate_pct="5",
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="Savings rate for 100000?",
            control_response=open_ctrl,
            language="en",
            rate_context=RateQueryContext(amount_inr=100000.0),
        )
    )
    assert res_exact_open.success is True

    # 5. Missing boundary mapping in multi-slab answer -> rejected (safe fallback)
    res_no_bounds = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="Savings interest rates are 3% and 5%.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="What are the savings interest rates?",
            control_response=open_ctrl,
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_no_bounds.success is False and res_no_bounds.use_fallback is True


def test_12_stage41_negated_slab_boundaries_and_unrelated_negation() -> None:
    open_ctrl = _open_ended_savings_ctrl()

    # 1. Negated boundary statements -> rejected across all four languages
    for lang, bad_text in (
        ("en", "Not below ₹1,00,000 earns 3%, and ₹1,00,000 and above earns 5%."),
        ("en", "Deposits not below ₹1,00,000 earn 3%, and deposits not above ₹1,00,000 earn 5%."),
        ("en", "Deposits below ₹1,00,000 do not earn 3%, while ₹1,00,000 and above earn 5%."),
        ("hi", "₹1,00,000 से कम नहीं पर 3% ब्याज है, और ₹1,00,000 और उससे अधिक पर 5% है।"),
        ("hinglish", "₹1,00,000 se kam nahi par 3% milta hai, aur ₹1,00,000 aur usse upar par 5% hai."),
        ("ml", "₹1,00,000-ൽ താഴെ അല്ല 3%, കൂടാതെ ₹1,00,000 ഉം അതിന് മുകളിലും 5% ആണ്."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_text,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language=lang,
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res.success is False and res.use_fallback is True, f"Expected negation rejection for {lang}: {bad_text}"

    # 2. Single-slab negated boundary -> rejected
    res_single_neg = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="Deposits not below ₹1,00,000 earn 3%.",
                    grounded=True,
                    primary_rate_pct="3",
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="Savings rate for 50000?",
            control_response=open_ctrl,
            language="en",
            rate_context=RateQueryContext(amount_inr=50000.0),
        )
    )
    assert res_single_neg.success is False and res_single_neg.use_fallback is True

    # 3. Positive boundary statements across all 4 languages -> accepted
    for lang, ok_text in (
        ("en", "Below ₹1,00,000 earns 3%, and ₹1,00,000 and above earns 5%."),
        ("hi", "₹1,00,000 से कम पर 3% और ₹1,00,000 और उससे अधिक पर 5% ब्याज है।"),
        ("hinglish", "₹1,00,000 se kam par 3% aur ₹1,00,000 aur usse upar par 5% hai."),
        ("ml", "₹1,00,000-ൽ താഴെ 3% ഉം ₹1,00,000 ഉം അതിന് മുകളിലും 5% ഉം ആണ്."),
    ):
        res_ok = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=ok_text,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language=lang,
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res_ok.success is True, f"Expected positive acceptance for {lang}: {ok_text}"

    # 4. Unrelated negative word ("no lock-in" / "no penalty") -> accepted
    res_unrelated_neg = asyncio.run(
        RateResponseGenerator(
            _StubProvider(
                RateGroundedAnswer(
                    answer="There is no lock-in period; below ₹1,00,000 earns 3% and ₹1,00,000 and above earns 5%.",
                    grounded=True,
                    rate_category="savings_slab",
                ).model_dump_json()
            )
        ).generate_rate_answer(
            question="What are the savings interest rates?",
            control_response=open_ctrl,
            language="en",
            rate_context=RateQueryContext(all_details_requested=True),
        )
    )
    assert res_unrelated_neg.success is True


def test_13_stage41_hindi_and_malayalam_effective_dates() -> None:
    fd_ctrl = _fd_ctrl(senior_applied=False)
    open_ctrl = _open_ended_savings_ctrl()

    # 1. Valid Hindi, Malayalam, English, ISO, and numeric effective dates ("2026-01-01") -> accepted
    for lang, ok_text in (
        ("hi", "1 जनवरी 2026 से 2 Years FD की दर 7.25% है (3 करोड़ से कम)।"),
        ("ml", "2026 ജനുവരി 1 മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
        ("ml", "1 ജനുവരി 2026 മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
        ("en", "The 2 Years FD rate is 7.25% below 3 crore, effective 1 January 2026."),
        ("en", "The 2 Years FD rate is 7.25% below 3 crore, effective 2026-01-01."),
        ("en", "The 2 Years FD rate is 7.25% below 3 crore, effective 01/01/2026."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=ok_text,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=fd_ctrl,
                language=lang,
                rate_context=RateQueryContext(),
            )
        )
        assert res.success is True, f"Expected date acceptance for {lang}: {ok_text}"

    # 2. Incorrect localized month with the same year (Feb vs Jan 2026) -> rejected
    for lang, bad_date_text in (
        ("hi", "1 फरवरी 2026 से 2 Years FD की दर 7.25% है (3 करोड़ से कम)।"),
        ("ml", "1 ഫെബ്രുവരി 2026 മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
        ("ml", "2026 ഫെബ്രുവരി 1 മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_date_text,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=fd_ctrl,
                language=lang,
                rate_context=RateQueryContext(),
            )
        )
        assert res.success is False and res.use_fallback is True, f"Expected bad-month rejection for {lang}: {bad_date_text}"

    # 3. Localized Hindi/Malayalam dates alongside multi-slab savings explanations -> accepted
    for lang, multi_date_text in (
        ("hi", "1 जनवरी 2026 से ₹1,00,000 से कम पर 3% और ₹1,00,000 और उससे अधिक पर 5% ब्याज है।"),
        ("ml", "2026 ജനുവരി 1 മുതൽ ₹1,00,000-ൽ താഴെ 3% ഉം ₹1,00,000 ഉം അതിന് മുകളിലും 5% ഉം ആണ്."),
    ):
        res = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=multi_date_text,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language=lang,
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res.success is True, f"Expected multi-slab localized date acceptance for {lang}: {multi_date_text}"


def test_14_stage411_hindi_negation_token_boundaries_and_indic_dates() -> None:
    open_ctrl = _open_ended_savings_ctrl()
    fd_ctrl = _fd_ctrl(senior_applied=False)

    # 1. Valid Hindi words containing 'ना' / 'मत' substrings (सालाना, कीमत) must NOT be rejected
    for ok_hi in (
        "₹1,00,000 से कम पर 3% सालाना और ₹1,00,000 और उससे अधिक पर 5% सालाना ब्याज है।",
        "कीमत के आधार पर नहीं, बल्कि ₹1,00,000 से कम पर 3% और ₹1,00,000 और उससे अधिक पर 5% ब्याज है।",
    ):
        res_ok = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=ok_hi,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language="hi",
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res_ok.success is True, f"Expected valid Hindi wording acceptance: {ok_hi}"

    # 2. Standalone Hindi negation tokens (नहीं, न, ना, मत, बगैर, बिना) near boundary or rate -> rejected
    for bad_hi in (
        "₹1,00,000 से कम नहीं पर 3% और ₹1,00,000 और उससे अधिक पर 5% है।",
        "₹1,00,000 से कम पर 3% न मानें और ₹1,00,000 और उससे अधिक पर 5% है।",
        "₹1,00,000 से कम पर ना 3% और ₹1,00,000 और उससे अधिक पर 5% है।",
        "₹1,00,000 से कम पर 3% मत समझें और ₹1,00,000 और उससे अधिक पर 5% है।",
        "₹1,00,000 से कम बगैर 3% और ₹1,00,000 और उससे अधिक पर 5% है।",
        "₹1,00,000 से कम बिना 3% और ₹1,00,000 और उससे अधिक पर 5% है।",
    ):
        res_bad = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_hi,
                        grounded=True,
                        rate_category="savings_slab",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="What are the savings interest rates?",
                control_response=open_ctrl,
                language="hi",
                rate_context=RateQueryContext(all_details_requested=True),
            )
        )
        assert res_bad.success is False and res_bad.use_fallback is True, f"Expected Hindi negation rejection: {bad_hi}"

    # 3. Indic-digit effective dates (Devanagari & Malayalam digits): valid accepted, invalid rejected
    for lang, ok_indic_date in (
        ("hi", "१ जनवरी २०२६ से 2 Years FD की दर 7.25% है (3 करोड़ से कम)।"),
        ("ml", "൧ ജനുവരി ൨൦൨൬ മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
    ):
        res_date_ok = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=ok_indic_date,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=fd_ctrl,
                language=lang,
                rate_context=RateQueryContext(),
            )
        )
        assert res_date_ok.success is True, f"Expected Indic-digit date acceptance for {lang}: {ok_indic_date}"

    for lang, bad_indic_date in (
        ("hi", "१ फरवरी २०२६ से 2 Years FD की दर 7.25% है (3 करोड़ से कम)।"),
        ("ml", "൧ ഫെബ്രുവരി ൨൦൨൬ മുതൽ 2 Years FD നിരക്ക് 7.25% ആണ് (3 കോടിക്ക് താഴെ)."),
    ):
        res_date_bad = asyncio.run(
            RateResponseGenerator(
                _StubProvider(
                    RateGroundedAnswer(
                        answer=bad_indic_date,
                        grounded=True,
                        primary_rate_pct="7.25",
                        rate_category="regular_callable",
                    ).model_dump_json()
                )
            ).generate_rate_answer(
                question="2 year FD rate?",
                control_response=fd_ctrl,
                language=lang,
                rate_context=RateQueryContext(),
            )
        )
        assert res_date_bad.success is False and res_date_bad.use_fallback is True, f"Expected Indic-digit bad date rejection for {lang}: {bad_indic_date}"
