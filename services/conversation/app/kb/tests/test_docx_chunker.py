
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.kb.chunking.docx_chunker import (
    DEFAULT_MAX_TOKENS,
    chunk_docx_records,
    chunk_normalization_result,
    count_e5_tokens,
)
from app.kb.ingestion import KBIngestionPipeline
from app.kb.loaders.pdf_chunk_loader import load_pdf_chunks


def make_record(
    content,
    *,
    record_id="record_1",
    product="Savings",
    section="Accounts",
    subsection=None,
    heading_path=None,
    content_type="paragraph",
    block_index=0,
    table_index=None,
    row_index=None,
    table_headers=None,
    table_values=None,
    metadata=None,
):
    return SimpleNamespace(
        record_id=record_id,
        product=product,
        section=section,
        subsection=subsection,
        heading_path=heading_path if heading_path is not None else ["Accounts"],
        content_type=content_type,
        content=content,
        table_headers=table_headers,
        table_values=table_values,
        source_document="test.docx",
        source_location=SimpleNamespace(
            block_index=block_index,
            table_index=table_index,
            row_index=row_index,
        ),
        metadata={} if metadata is None else metadata,
    )


def test_related_paragraphs_are_grouped():
    records = [
        make_record("First paragraph", record_id="r1", block_index=1),
        make_record("Second paragraph", record_id="r2", block_index=2),
    ]

    chunks = chunk_docx_records(records, max_tokens=420)

    assert len(chunks) == 1
    assert "First paragraph" in chunks[0].text
    assert "Second paragraph" in chunks[0].text
    assert chunks[0].metadata["record_count"] == 2
    assert chunks[0].metadata["token_count"] <= 420


def test_different_products_are_not_grouped():
    records = [
        make_record("Savings details", product="Savings"),
        make_record("Loan details", product="Loans"),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_different_sections_are_not_grouped():
    records = [
        make_record("Account details", section="Accounts"),
        make_record("Card details", section="Cards"),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_token_limit_splits_chunks():
    records = [
        make_record(
            "AU Savings account offers digital banking convenience and instant alerts.",
            record_id="r1",
            block_index=1,
        ),
        make_record(
            "Customers can also earn competitive interest on incremental balances daily.",
            record_id="r2",
            block_index=2,
        ),
    ]

    chunks = chunk_docx_records(records, max_tokens=30)

    assert len(chunks) == 2
    assert all(count_e5_tokens(c.text) <= 30 for c in chunks)


def test_oversized_atomic_record_fails_explicitly():
    content = "Long banking clause " * 250
    records = [
        make_record(
            content,
            product="AU Home Loan",
            section="Terms",
            heading_path=["AU Home Loan", "Terms"],
        ),
    ]

    with pytest.raises(ValueError, match="exceeds max_tokens"):
        chunk_docx_records(records, max_tokens=420)


def test_table_rows_are_preserved():
    records = [
        make_record(
            "Row one",
            record_id="r1",
            content_type="table_row",
            table_index=1,
            row_index=1,
            table_headers=["Feature", "Benefit"],
            table_values=["Processing", "Quick and convenient"],
        ),
        make_record(
            "Row two",
            record_id="r2",
            content_type="table_row",
            table_index=1,
            row_index=2,
            table_headers=["Feature", "Benefit"],
            table_values=["Disbursal", "Fast"],
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 1
    assert "Headers:" not in chunks[0].text
    assert "Values:" not in chunks[0].text
    assert "Feature: Processing | Benefit: Quick and convenient" in chunks[0].text
    assert "Feature: Disbursal | Benefit: Fast" in chunks[0].text
    assert ";" not in chunks[0].text
    assert len(chunks[0].payload["records"]) == 2


def test_different_tables_are_not_grouped():
    records = [
        make_record(
            "First table row",
            content_type="table_row",
            table_index=1,
            row_index=1,
        ),
        make_record(
            "Second table row",
            content_type="table_row",
            table_index=2,
            row_index=1,
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2


def test_normalization_result_wrapper():
    records = [
        make_record("First paragraph"),
        make_record("Second paragraph", record_id="r2"),
    ]

    result = SimpleNamespace(records=records)

    chunks = chunk_normalization_result(result)

    assert len(chunks) == 1


def test_invalid_token_limit():
    with pytest.raises(ValueError):
        chunk_docx_records([], max_tokens=0)


def test_merges_small_sibling_l3_subtrees_under_same_l2():
    records = [
        make_record(
            "AU Home Loan > Key Customer Benefits > Tax Savings: Tax benefits on eligible repayments.",
            product="AU Home Loan",
            section="Key Customer Benefits",
            subsection="Tax Savings",
            heading_path=["AU Home Loan", "Key Customer Benefits", "Tax Savings"],
            content_type="list_item",
            block_index=0,
            metadata={"original_text": "Tax benefits on eligible repayments."},
        ),
        make_record(
            "AU Home Loan > Key Customer Benefits > Flexible Documentation: Minimal income proof.",
            product="AU Home Loan",
            section="Key Customer Benefits",
            subsection="Flexible Documentation",
            heading_path=["AU Home Loan", "Key Customer Benefits", "Flexible Documentation"],
            content_type="list_item",
            block_index=1,
            metadata={"original_text": "Minimal income proof."},
        ),
        make_record(
            "AU Home Loan > Key Customer Benefits > Financial Counselling: Guidance on loan selection.",
            product="AU Home Loan",
            section="Key Customer Benefits",
            subsection="Financial Counselling",
            heading_path=["AU Home Loan", "Key Customer Benefits", "Financial Counselling"],
            content_type="list_item",
            block_index=2,
            metadata={"original_text": "Guidance on loan selection."},
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text.count("AU Home Loan > Key Customer Benefits") == 1
    assert "Tax Savings" in chunk.text
    assert "Flexible Documentation" in chunk.text
    assert "Financial Counselling" in chunk.text
    assert chunk.metadata["subsections"] == [
        "Tax Savings",
        "Flexible Documentation",
        "Financial Counselling",
    ]


def test_attaches_l2_and_l3_intro_paragraphs_without_dangling():
    records = [
        make_record(
            "AU Business Vehicle Loan > Eligible Customer Segments: Vehicle loans are available to:",
            product="AU Business Vehicle Loan",
            section="Eligible Customer Segments",
            subsection=None,
            heading_path=["AU Business Vehicle Loan", "Eligible Customer Segments"],
            content_type="paragraph",
            block_index=0,
            metadata={"original_text": "Vehicle loans are available to:"},
        ),
        make_record(
            "AU Business Vehicle Loan > Eligible Customer Segments > Self-Employed: Business owners",
            product="AU Business Vehicle Loan",
            section="Eligible Customer Segments",
            subsection="Self-Employed",
            heading_path=["AU Business Vehicle Loan", "Eligible Customer Segments", "Self-Employed"],
            content_type="list_item",
            block_index=1,
            metadata={"original_text": "Business owners"},
        ),
        make_record(
            "AU Health Insurance > Health Insurance Categories > 1. Hospitalization Plans: Purpose: Cover medical bills.",
            product="AU Health Insurance",
            section="Health Insurance Categories",
            subsection="1. Hospitalization Plans",
            heading_path=["AU Health Insurance", "Health Insurance Categories", "1. Hospitalization Plans"],
            content_type="paragraph",
            block_index=2,
            metadata={"original_text": "Purpose: Cover medical bills."},
        ),
        make_record(
            "AU Health Insurance > Health Insurance Categories > 1. Hospitalization Plans > Key Benefits: Family protection.",
            product="AU Health Insurance",
            section="Health Insurance Categories",
            subsection="Key Benefits",
            heading_path=[
                "AU Health Insurance",
                "Health Insurance Categories",
                "1. Hospitalization Plans",
                "Key Benefits",
            ],
            content_type="list_item",
            block_index=3,
            metadata={"original_text": "Family protection."},
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 2
    assert not chunks[0].text.rstrip().endswith(":")
    assert "Vehicle loans are available to:" in chunks[0].text
    assert "Business owners" in chunks[0].text

    assert "1. Hospitalization Plans" in chunks[1].text
    assert "Purpose: Cover medical bills." in chunks[1].text
    assert "Key Benefits" in chunks[1].text
    assert "Family protection." in chunks[1].text


def test_preserves_l3_and_l4_hierarchy_across_splits_and_repeats_breadcrumbs():
    # Create an oversized L3 subtree with multiple L4 blocks that exceeds 420 tokens.
    records = [
        make_record(
            "Purpose: Comprehensive coverage for medical expenses.",
            product="AU Health Insurance",
            section="Health Insurance Categories",
            subsection="1. Hospitalization Plans",
            heading_path=[
                "AU Health Insurance",
                "Health Insurance Categories",
                "1. Hospitalization Plans",
            ],
            content_type="paragraph",
            block_index=0,
            metadata={"original_text": "Purpose: Comprehensive coverage for medical expenses."},
        ),
    ]
    for i in range(1, 15):
        l4 = "Key Benefits" if i <= 7 else "Eligibility & Coverage"
        records.append(
            make_record(
                f"Benefit detail {i}: Covers inpatient hospitalization, ICU charges, and pre/post care up to policy limits.",
                record_id=f"r{i}",
                product="AU Health Insurance",
                section="Health Insurance Categories",
                subsection=l4,
                heading_path=[
                    "AU Health Insurance",
                    "Health Insurance Categories",
                    "1. Hospitalization Plans",
                    l4,
                ],
                content_type="list_item",
                block_index=i,
                metadata={
                    "original_text": (
                        f"Benefit detail {i}: Covers inpatient hospitalization, "
                        "ICU charges, and pre/post care up to policy limits."
                    )
                },
            )
        )

    chunks = chunk_docx_records(records, max_tokens=220, soft_target_tokens=160)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.text.startswith(
            "AU Health Insurance > Health Insurance Categories > 1. Hospitalization Plans"
        )
        assert count_e5_tokens(chunk.text) <= 220


def test_qa_lead_in_stays_with_answer_on_split():
    records = [
        make_record(
            "What is BSBDA?",
            product="AU BSBDA",
            section="Important FAQs",
            heading_path=["AU BSBDA", "Important FAQs"],
            content_type="paragraph",
            block_index=0,
            metadata={"original_text": "What is BSBDA?"},
        ),
        make_record(
            "BSBDA stands for Basic Savings Bank Deposit Account introduced by RBI for financial inclusion with zero minimum balance.",
            product="AU BSBDA",
            section="Important FAQs",
            heading_path=["AU BSBDA", "Important FAQs"],
            content_type="paragraph",
            block_index=1,
            metadata={
                "original_text": (
                    "BSBDA stands for Basic Savings Bank Deposit Account introduced by RBI "
                    "for financial inclusion with zero minimum balance."
                )
            },
        ),
        make_record(
            "Is Minimum Balance Required?",
            product="AU BSBDA",
            section="Important FAQs",
            heading_path=["AU BSBDA", "Important FAQs"],
            content_type="paragraph",
            block_index=2,
            metadata={"original_text": "Is Minimum Balance Required?"},
        ),
        make_record(
            "No, there is no minimum balance requirement for holding a Basic Savings Bank Deposit Account at AU Small Finance Bank.",
            product="AU BSBDA",
            section="Important FAQs",
            heading_path=["AU BSBDA", "Important FAQs"],
            content_type="paragraph",
            block_index=3,
            metadata={
                "original_text": (
                    "No, there is no minimum balance requirement for holding a Basic Savings "
                    "Bank Deposit Account at AU Small Finance Bank."
                )
            },
        ),
    ]

    chunks = chunk_docx_records(records, max_tokens=65, soft_target_tokens=55)

    assert len(chunks) == 2
    assert "What is BSBDA?" in chunks[0].text
    assert "Basic Savings Bank Deposit Account" in chunks[0].text
    assert "Is Minimum Balance Required?" in chunks[1].text
    assert "No, there is no minimum balance requirement" in chunks[1].text


def test_deterministic_chunk_ids_reflect_content_and_hierarchy():
    rec_a = make_record(
        "Attractively priced home loans.",
        product="AU Home Loan",
        section="Benefits",
        heading_path=["AU Home Loan", "Benefits"],
        metadata={"original_text": "Attractively priced home loans."},
    )
    rec_b = make_record(
        "Attractively priced personal loans.",
        product="AU Home Loan",
        section="Benefits",
        heading_path=["AU Home Loan", "Benefits"],
        metadata={"original_text": "Attractively priced personal loans."},
    )
    rec_c = make_record(
        "Attractively priced home loans.",
        product="AU Home Loan",
        section="Key Features",
        heading_path=["AU Home Loan", "Key Features"],
        metadata={"original_text": "Attractively priced home loans."},
    )

    id_a1 = chunk_docx_records([rec_a])[0].id
    id_a2 = chunk_docx_records([rec_a])[0].id
    id_b = chunk_docx_records([rec_b])[0].id
    id_c = chunk_docx_records([rec_c])[0].id

    assert id_a1 == id_a2
    assert id_a1 != id_b
    assert id_a1 != id_c


def test_attaches_l2_intro_paragraph_to_following_table():
    records = [
        make_record(
            "AU Swadesh Savings Account > Balance Requirement: The product offers flexibility through:",
            product="AU Swadesh Savings Account",
            section="Balance Requirement",
            heading_path=["AU Swadesh Savings Account", "Balance Requirement"],
            content_type="paragraph",
            block_index=0,
            metadata={"original_text": "The product offers flexibility through:"},
        ),
        make_record(
            "Option: Savings Account Balance; Requirement: AQB of Rs 10,000",
            product="AU Swadesh Savings Account",
            section="Balance Requirement",
            heading_path=["AU Swadesh Savings Account", "Balance Requirement"],
            content_type="table_row",
            block_index=1,
            table_index=0,
            row_index=1,
            table_headers=["Option", "Requirement"],
            table_values=["Savings Account Balance", "AQB of Rs 10,000"],
        ),
    ]

    chunks = chunk_docx_records(records)

    assert len(chunks) == 1
    assert not chunks[0].text.rstrip().endswith(":")
    assert "The product offers flexibility through:" in chunks[0].text
    assert "Option: Savings Account Balance | Requirement: AQB of Rs 10,000" in chunks[0].text
    assert chunks[0].metadata["content_type"] == "table_row"


def test_pdf_ingestion_behavior_unchanged():
    kb_dir = Path(__file__).resolve().parents[3] / "data" / "kb_review_inputs"
    jsonl_path = kb_dir / "chunks.jsonl"
    if not jsonl_path.exists():
        pytest.skip("Reviewed PDF chunks.jsonl not present")

    direct_chunks = load_pdf_chunks(jsonl_path)
    pipeline = KBIngestionPipeline(max_tokens=DEFAULT_MAX_TOKENS)
    result = pipeline.ingest(
        jsonl_path,
        document_type="pdf_chunks",
        pdf_source_dir=kb_dir,
    )

    assert result.successful
    assert result.total_chunks == len(direct_chunks)
    assert [c.model_dump() for c in result.chunks] == [c.model_dump() for c in direct_chunks]
