import pytest

from app.rates import FD_PRODUCTS, NoRate, fd_rate, find_fd_row, loan_products, savings_rate, tenure_band, tenure_days

from rate_rows import ROWS, TENURES


def rate(product="fixed_deposit", months=0, days=0, senior=False):
    return fd_rate(ROWS, product, months, days, senior)


def test_every_published_tenure_is_read():
    assert tenure_band("7 Days to 1 Month 15 Days").low == 7
    assert tenure_band("12 months").low == tenure_band("12 months").high == 365
    band = tenure_band("45 Months 1 Day to less than 60 Months")
    assert band.high == 1825 and not band.high_inclusive
    for tenure in TENURES:
        tenure_band(tenure)


@pytest.mark.parametrize("months, days, tenure, regular", [
    (0, 7, "7 Days to 1 Month 15 Days", 3.5),
    (0, 45, "7 Days to 1 Month 15 Days", 3.5),
    (0, 46, "1 Month 16 Days to 3 Months", 4.75),
    (3, 0, "1 Month 16 Days to 3 Months", 4.75),
    (3, 1, "3 Months 1 Day to 6 Months", 5.25),
    (12, 0, "6 Months 1 Day to 12 Months", 6.35),
    (0, 365, "6 Months 1 Day to 12 Months", 6.35),
    (12, 1, "12 Months 1 Day to 15 Months", 7.1),
    (0, 400, "12 Months 1 Day to 15 Months", 7.1),
    (36, 0, "30 Months 1 Day to 36 Months", 7.25),
    (59, 29, "45 Months 1 Day to less than 60 Months", 6.75),
    (60, 0, "60 Months to 120 Months", 6.75),
    (120, 0, "60 Months to 120 Months", 6.75),
])
def test_tenure_falls_in_the_published_band(months, days, tenure, regular):
    answer = rate(months=months, days=days)
    assert (answer["tenure"], answer["rate_pct"]) == (tenure, regular)


@pytest.mark.parametrize("product", sorted(FD_PRODUCTS))
def test_bands_leave_no_gaps(product):
    start = 365 if product == "nre_fd" else 7
    for day in range(start, 3651):
        find_fd_row(ROWS, FD_PRODUCTS[product], day)


@pytest.mark.parametrize("product, months, days", [
    ("fixed_deposit", 0, 6),
    ("fixed_deposit", 120, 1),
    ("nre_fd", 11, 30),
])
def test_outside_the_published_tenures_there_is_no_rate(product, months, days):
    with pytest.raises(NoRate):
        rate(product, months, days)


def test_senior_citizens_get_their_own_rate():
    answer = rate(days=400, senior=True)
    assert (answer["rate_pct"], answer["senior_citizen_rate_applied"]) == (7.6, True)
    assert answer["non_callable_rate_pct"] == 7.2
    assert answer["source_id"] == "td_domestic_retail_fd_4" and answer["effective_date"] == "2026-04-23"


def test_nre_has_no_senior_rate_so_the_regular_one_is_given():
    answer = rate("nre_fd", months=13, senior=True)
    assert (answer["rate_pct"], answer["senior_citizen_rate_applied"], answer["senior_citizen_rate_pct"]) == (
        7.1, False, None)


def test_a_year_is_twelve_months():
    assert tenure_days(12, 0) == 365


def test_loans_are_keyed_without_their_numbering():
    assert sorted(loan_products(ROWS)) == ["gold_loan", "personal_loan"]


def test_savings_slabs():
    answer = savings_rate(ROWS)
    assert [s["rate_pct"] for s in answer["slabs"]] == [2.5, 2.5]
    assert answer["same_for_senior_citizens"] is True
    assert savings_rate(ROWS)["source_id"] == "savings_slabs_savings_standard_slabs"


def test_missing_savings_schedule_is_no_rate():
    with pytest.raises(NoRate):
        savings_rate([r for r in ROWS if r.topic != "interest_rate"])
