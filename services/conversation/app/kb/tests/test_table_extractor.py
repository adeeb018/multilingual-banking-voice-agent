"""Validation tests for extracted table shapes and header quality."""

from app.kb.processing.table_extractor import build_structured_table


def test_table_extractor_preserves_values_and_column_order() -> None:
    table, warnings = build_structured_table(
        [
            ["Customer category", "Tenure", "Interest rate"],
            ["Senior citizen", "1–2 years", "7.50%"],
        ],
        page_number=4,
    )

    assert table.headers == ["Customer category", "Tenure", "Interest rate"]
    assert table.column_order == table.headers
    assert table.rows == [["Senior citizen", "1–2 years", "7.50%"]]
    assert warnings == []


def test_table_extractor_warns_on_suspicious_headers_and_ragged_rows() -> None:
    table, warnings = build_structured_table(
        [["Rate", "Rate"], ["7.25%"]],
        page_number=3,
        sequence_index=8,
    )

    assert table.rows == [["7.25%"]]
    assert {warning.code for warning in warnings} == {
        "duplicate_table_headers",
        "inconsistent_table_row_width",
    }
    assert all(warning.page_number == 3 for warning in warnings)
    assert all(warning.sequence_index == 8 for warning in warnings)


def test_table_extractor_flags_missing_or_unconfirmed_headers() -> None:
    table, warnings = build_structured_table([[None, ""], ["1 year", "7.25%"]])

    assert table.headers == [None, ""]
    assert table.rows == [["1 year", "7.25%"]]
    assert "missing_table_headers" in {warning.code for warning in warnings}


def test_pdf_table_preserves_multirow_header_candidates_and_raw_cells() -> None:
    raw_rows = [
        ["Deposit Accounts", None, None],
        ["Nature", None, "Rate of Interest"],
        [None, "Normal", "Senior Citizen"],
        ["Savings Bank A/c", None, None],
        ["Senior citizen", "1 year", "7.50%"],
    ]

    table, _ = build_structured_table(raw_rows, pdf_validation=True)

    assert table.header_rows == raw_rows[:4]
    assert table.raw_rows == raw_rows
    assert table.rows == raw_rows[1:]


def test_pdf_table_validation_flags_suspicious_percentages_and_empty_cells() -> None:
    _, warnings = build_structured_table(
        [["Product", "Rate"], ["Loan", "125%"]],
        pdf_validation=True,
        physical_empty_cell_count=2,
    )

    warning_codes = {warning.code for warning in warnings}
    assert "suspicious_percentage_value" in warning_codes
    assert "empty_physical_cells" in warning_codes

    _, negative_warnings = build_structured_table(
        [["Product", "Rate"], ["Deposit", "-0.5%"]],
        pdf_validation=True,
    )
    assert "suspicious_percentage_value" in {warning.code for warning in negative_warnings}


def test_pdf_table_preserves_repeated_nro_and_fcnr_header_groups() -> None:
    raw_rows = [
        ["NRE (All Maturities)", "Tenure", "Interest Rates"],
        [None, "Regular", None],
        [None, "12 Months", "6.35%"],
        ["Non-Resident Accounts (Retail Fixed Deposits)", None, None],
        ["NRO (All Maturities)", "Tenure", "Interest Rates"],
        [None, "Regular", None],
        [None, "12 Months", "3.50%"],
        ["FCNR (B)", "Rate of Interest", None],
        [None, "1 year & above but < 2 years", "2 years & above but < 3 years"],
        ["< USD 5,00,000", "5.30%", "4.65%"],
    ]

    table, _ = build_structured_table(raw_rows, pdf_validation=True)

    assert [group.row_start for group in table.header_groups] == [0, 3, 7]
    assert table.header_groups[1].rows[0][0] == "Non-Resident Accounts (Retail Fixed Deposits)"
    assert table.header_groups[2].rows[0][0] == "FCNR (B)"
    assert table.raw_rows == raw_rows