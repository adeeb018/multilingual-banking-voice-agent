"""Rate rows as published in rates-at-a-glance, 23 April 2026, in the shape Section B's index stores them."""

from app.rates import RateRow

DATE = "2026-04-23"
TENURES = [
    "7 Days to 1 Month 15 Days",
    "1 Month 16 Days to 3 Months",
    "3 Months 1 Day to 6 Months",
    "6 Months 1 Day to 12 Months",
    "12 Months 1 Day to 15 Months",
    "15 Months 1 Day to 18 Months",
    "18 Months 1 Day to 24 Months",
    "24 Months 1 Day to 30 Months",
    "30 Months 1 Day to 36 Months",
    "36 Months 1 Day to 45 Months",
    "45 Months 1 Day to less than 60 Months",
    "60 Months to 120 Months",
]
REGULAR = [3.5, 4.75, 5.25, 6.35, 7.1, 7.0, 7.0, 7.1, 7.25, 7.0, 6.75, 6.75]
SENIOR = [4.0, 5.25, 5.75, 6.85, 7.6, 7.5, 7.5, 7.6, 7.75, 7.5, 7.25, 7.25]
NON_CALLABLE = [None, None, None, None, 7.2, 7.1, 7.1, 7.2, 7.35, None, None, None]


def _fd(product, i, tenure, payload):
    return RateRow(f"td_{product}_{i}", product, "term_deposit_rate", "row", {"tenure": tenure, **payload}, DATE)


ROWS = (
    [_fd("domestic_retail_fd", i, t, {"regular_callable_below_3cr": r, "senior_citizen_callable_below_3cr": s,
                                      "regular_non_callable_1cr_to_3cr": n})
     for i, (t, r, s, n) in enumerate(zip(TENURES, REGULAR, SENIOR, NON_CALLABLE))]
    + [_fd("nro_fd", i, t, {"regular_below_3cr": r, "regular_non_callable_1cr_to_3cr": n})
       for i, (t, r, n) in enumerate(zip(TENURES, REGULAR, NON_CALLABLE))]
    + [_fd("nre_fd", i, t, {"regular_below_3cr": r, "regular_non_callable_1cr_to_3cr": n})
       for i, (t, r, n) in enumerate(zip(["12 months"] + TENURES[4:], REGULAR[3:], NON_CALLABLE[3:]))]
    + [
        RateRow("td_domestic_retail_fd_overview", "domestic_retail_fd", "term_deposit_rate", "overview", None, DATE),
        RateRow("loan_2a_personal_loan", "2a_personal_loan", "loan", "product", {
            "id": "2a_personal_loan", "name": "Personal Loan", "rate_max_pct": 30,
            "rate_text_as_printed": "Up to 30% p. a.",
            "processing_fee_text_as_printed": "Up to 4% of loan amount subject to a minimum of Rs 2000/-",
        }, DATE),
        RateRow("loan_8_gold_loan", "8_gold_loan", "loan", "product", {
            "id": "8_gold_loan", "name": "Gold Loan", "rate_max_pct": 24,
            "rate_text_as_printed": "Up to 24%", "processing_fee_text_as_printed": "Up to 1%",
        }, DATE),
        RateRow("savings_slabs_savings_standard_slabs", None, "interest_rate", "schedule", {
            "id": "savings_standard_slabs", "applies_to_customer_types": ["normal", "senior_citizen"],
            "slabs": [
                {"slab": "a", "from_inr": 0, "to_inr_exclusive": 100000, "slab_type": "total_balance", "rate_pct": 2.5},
                {"slab": "b", "from_inr": 100000, "to_inr_exclusive": 300000, "slab_type": "incremental",
                 "rate_pct": 2.5},
            ],
        }, DATE),
    ]
)
