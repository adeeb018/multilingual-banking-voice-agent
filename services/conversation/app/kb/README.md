# Banking Knowledge Base (KB)

## 1. Overview

The Knowledge Base (KB) module is responsible for extracting, structuring, validating, and preparing banking information from source documents for use by the multilingual banking voice agent.

The source documents contain banking information such as:

- Savings accounts and their features.
- CASA and term deposit products.
- Mutual funds and insurance products.
- Eligibility requirements.
- Interest rates, fees and charges.
- Product comparisons and benefits.

The objective is to transform these documents into structured, traceable knowledge chunks that can be consumed by the RAG (Retrieval-Augmented Generation) system.

The KB pipeline preserves document structure, product hierarchy, banking values, source information and table relationships wherever supported by the extraction process.

---

## 2. Source Documents

The current KB pipeline supports four source inputs.

### 2.1 DOCX Sources

| Document                | Description                                            |
| ----------------------- | ------------------------------------------------------ |
| `Assets_KB.docx`        | Banking asset products and related information         |
| `CASA+TD KB.docx`       | Savings accounts and term deposit information          |
| `MF HI LI 3IN1 KB.docx` | Mutual funds, insurance and 3-in-1 account information |

These documents are stored under:

```text
data/source/
```

### 2.2 PDF Source

The interest-rate document:

```text
rates-at-a-glance_23rdApr'2026 - Copy.pdf
```

This document contains banking information including:

- Savings account interest rates.
- Domestic, NRE and NRO deposit rates.
- FCNR deposit rates.
- Fixed deposit slabs.
- Loan interest rates and fees.

The PDF contains complex tables, including multi-row headers, merged cells and structurally meaningful empty cells.

A custom PDF extraction and review workflow is used to preserve this information before chunks are loaded into the unified pipeline.

The PDF extraction and review workflow remains separate from the DOCX parser.

---

## 3. Architecture

The KB pipeline has two ingestion paths that converge into a common chunk representation.

### 3.1 DOCX Ingestion

```text
             Source DOCX Documents
                      |
                      v
                  DOCX Parser
                      |
                      v
                Extracted JSON
                      |
                      v
                  Normalizer
                      |
                      v
              Knowledge Records
                      |
                      v
              Structure-Aware
                   Chunker
                      |
                      v
                  KB Chunks
```

The DOCX pipeline extracts document hierarchy, paragraphs, list items and tables.

The normalizer converts extracted content into structured `KnowledgeRecord` objects.

The chunker groups related records while preserving product and section context, source locations and table-row integrity.

### 3.2 PDF Ingestion

```text
                Original PDF
                     |
                     v
              Custom PDF Loader
                     |
                     v
              Extracted Tables
                     |
                     v
             Extraction Review
                     |
                     v
            Approved Source JSON
                     |
                     v
             Reviewed chunks.jsonl
                     |
                     v
              PDF Chunk Loader
                     |
                     v
                  KB Chunks
```

The PDF pipeline uses the existing custom extraction and review process.

The unified ingestion pipeline consumes the reviewed `chunks.jsonl` file. It does not bypass the review process or re-extract the original PDF.

### 3.3 Unified Ingestion

Both paths produce the common `KBChunk` representation.

```text
                 DOCX Pipeline
                      |
                      v
                   KBChunk
                      |
                      |
                      +----------+
                                 |
                                 v
                         Unified Ingestion
                                 |
                                 v
                         Common Validation
                                 |
                                 v
                         JSONL Chunk Output
                                 |
                                 v
                    Embeddings (multilingual E5)
                                 |
                                 v
                 PostgreSQL + pgvector (kb_chunks)
                                 |
                                 v
        Retrieval in the control layer (search_knowledge, get_rate)
```

Embedding and indexing are a separate step after ingestion (section 9A).
Retrieval runs in the control layer, which Section B calls for every lookup,
so each answer passes the policy check and is audited with its sources.

---

## 4. Project Structure

Current KB module structure:

```text
app/kb/
│
├── __init__.py
├── config.py
├── schemas.py
│
├── parser/
│   ├── __init__.py
│   └── docx_parser.py
│
├── normalization/
│   ├── __init__.py
│   ├── normalizer.py
│   └── table_normalizer.py
│
├── chunking/
│   ├── __init__.py
│   ├── chunk_schemas.py
│   └── docx_chunker.py
│
├── loaders/
│   ├── __init__.py
│   └── pdf_chunk_loader.py
│
├── ingestion/
│   ├── __init__.py
│   ├── schemas.py
│   └── pipeline.py
│
├── validation/
│   └── pdf_chunk_validator.py
│
└── tests/
    ├── test_docx_parser.py
    ├── test_normalizer.py
    ├── test_table_normalizer.py
    ├── test_pdf_chunk_loader.py
    ├── test_docx_chunker.py
    └── test_ingestion_pipeline.py
```

Additional integration scripts:

```text
scripts/
├── test_docx_chunking_pipeline.py
└── test_unified_ingestion.py
```

Data directories:

```text
data/
│
├── source/
│   ├── Assets_KB.docx
│   ├── CASA+TD KB.docx
│   └── MF HI LI 3IN1 KB.docx
│
├── processed/
│
├── kb_review_inputs/
│   ├── chunks.jsonl
│   ├── charges.json
│   ├── deposit_savings_accounts.json
│   ├── loan_rates.json
│   └── term_deposit_rates.json
│
├── kb_chunking_test/
│
└── kb_unified_ingestion/
    ├── Assets_KB_chunks.jsonl
    ├── CASA+TD KB_chunks.jsonl
    ├── MF HI LI 3IN1 KB_chunks.jsonl
    └── chunks_chunks.jsonl
```

The generated directories contain processing outputs and should not be confused with the original source documents.

---

## 5. DOCX Extraction

**File:** `app/kb/parser/docx_parser.py`

The DOCX parser uses `python-docx` to extract content from Word documents.

It traverses paragraphs and tables in document order and converts them into a structured JSON representation.

### 5.1 Heading Classification

The parser uses document formatting conventions to identify product headings, sections and subsections.

| Heading                | Font Size | Formatting           | Leading Tabs |
| ---------------------- | --------: | -------------------- | -----------: |
| L1 – Product           |     14 pt | Bold and underlined  |            0 |
| L2 – Section           |     13 pt | Bold, not underlined |            0 |
| L3 – Subsection        |     12 pt | Bold, not underlined |            1 |
| L4 – Nested subsection |     12 pt | Bold, not underlined |            2 |

Paragraphs that do not satisfy these rules are treated as content.

Leading tab elements are detected from DOCX XML because paragraph indentation alone does not capture the formatting conventions used in these documents.

### 5.2 Paragraph and List Extraction

The parser distinguishes between:

- Normal paragraphs.
- Numbered or bulleted list items.
- Heading elements.

Text formatting information is also extracted, including effective font size, bold and underline.

### 5.3 Table Extraction

Tables are extracted while preserving their basic structure:

- Rows.
- Cells.
- Cell contents.
- Nested tables.

Each table is represented as a collection of rows containing cells.

The extraction implementation has been validated against the three source documents.

---

## 6. Knowledge Normalization

Normalization converts extracted DOCX JSON into consistent knowledge records.

Files:

```text
app/kb/normalization/
├── normalizer.py
└── table_normalizer.py
```

### 6.1 Normalized Schema

**File:** `app/kb/schemas.py`

The `KnowledgeRecord` Pydantic model defines the common structure for normalized content.

Important fields:

| Field             | Description                             |
| ----------------- | --------------------------------------- |
| `record_id`       | Unique identifier for each record       |
| `product`         | Banking product name                    |
| `section`         | Main section                            |
| `subsection`      | Deepest applicable subsection           |
| `heading_path`    | Complete heading hierarchy              |
| `content_type`    | Paragraph, list item or table row       |
| `content`         | Retrieval-friendly text                 |
| `table_headers`   | Original table column headers           |
| `table_values`    | Original table row values               |
| `source_document` | Original document filename              |
| `source_location` | Location within the extracted structure |
| `metadata`        | Additional information                  |

### 6.2 Paragraph and List Normalization

The normalizer recursively traverses the L1–L4 hierarchy.

It tracks:

- Product.
- Section.
- Subsection.
- Complete heading path.

Paragraphs and list items are converted into individual `KnowledgeRecord` objects.

The hierarchy is included in the normalized content so that records retain useful context when retrieved independently.

### 6.3 Table Normalization

Tables are converted into row-level knowledge records.

The current implementation:

1. Reads the first row as the table header.
2. Extracts subsequent rows.
3. Associates cell values with corresponding headers.
4. Preserves original headers and cell values.
5. Adds product and section context.
6. Records table and row location metadata.

The current table normalizer assumes that the first row contains the column headers. More complex table semantics are still subject to further development.

---

## 7. Structure-Aware Chunking

The chunking module converts normalized DOCX records into retrieval-ready chunks.

Files:

```text
app/kb/chunking/
├── chunk_schemas.py
└── docx_chunker.py
```

### 7.1 Common Chunk Schema

**File:** `chunk_schemas.py`

The `KBChunk` model provides the common chunk representation.

Important fields:

| Field      | Description                                               |
| ---------- | --------------------------------------------------------- |
| `id`       | Unique chunk identifier                                   |
| `text`     | Retrieval-ready chunk text                                |
| `metadata` | Product, section, source and other contextual information |
| `payload`  | Original record information and structured data           |

### 7.2 DOCX Chunking

**File:** `docx_chunker.py`

The DOCX chunker uses structure-aware grouping.

It considers:

- Source document.
- Product.
- Section and subsection.
- Heading hierarchy.
- Content type.
- Token limits.
- Table-row integrity.

Related records are grouped while preserving their context.

The default maximum chunk size is 500 estimated tokens.

The default token estimator is approximate and uses character length rather than a model-specific tokenizer.

Oversized records are preserved intact rather than being split in a way that could damage banking information.

Table rows are kept intact within chunks.

### 7.3 PDF Chunk Loading

**File:** `app/kb/loaders/pdf_chunk_loader.py`

The PDF loader reads the already-reviewed `chunks.jsonl` file.

It validates the JSONL structure, required fields and duplicate chunk IDs while preserving the existing payload.

The loader does not re-extract the PDF or alter its extraction results.

---

## 8. PDF Chunk Validation

**File:** `app/kb/validation/pdf_chunk_validator.py`

The PDF validator performs source-specific structural validation.

It checks:

- Required chunk fields.
- Required banking metadata.
- Duplicate identifiers.
- Chunk and payload identifiers.
- Source object and payload ID relationships.
- Payload types.
- Null payloads.
- Missing metadata.

The validator compares the generated PDF chunks against the original source JSON files.

This validation remains PDF-specific because DOCX chunks follow a different extraction and normalization process.

It should not be applied indiscriminately to DOCX chunks.

---

## 9. Unified Ingestion Pipeline

The unified ingestion pipeline provides one entry point for both DOCX and reviewed PDF chunks.

Files:

```text
app/kb/ingestion/
├── __init__.py
├── schemas.py
└── pipeline.py
```

### 9.1 Main Components

**`pipeline.py`**

Implements `KBIngestionPipeline`.

Responsibilities:

- Identify the document type.
- Execute the appropriate ingestion path.
- Run common chunk validation.
- Optionally run PDF-specific source validation.
- Export chunks into JSONL.
- Return a standardized ingestion result.

**`schemas.py`**

Defines `IngestionResult`, which contains:

| Field             | Description                                  |
| ----------------- | -------------------------------------------- |
| `status`          | Success or failure                           |
| `document_type`   | DOCX or PDF chunks                           |
| `source_path`     | Input path                                   |
| `source_document` | Source document name                         |
| `total_records`   | Normalized DOCX record count, when available |
| `total_chunks`    | Generated or loaded chunk count              |
| `chunks`          | List of `KBChunk` objects                    |
| `output_path`     | Optional JSONL output path                   |
| `errors`          | Ingestion errors                             |
| `warnings`        | Validation warnings                          |

### 9.2 Usage

Import the pipeline:

```python
from app.kb.ingestion import KBIngestionPipeline

pipeline = KBIngestionPipeline(max_tokens=500)
```

DOCX ingestion:

```python
result = pipeline.ingest(
    input_path="data/source/Assets_KB.docx",
    document_type="docx",
    output_path="data/kb_unified_ingestion/Assets_KB_chunks.jsonl",
)
```

PDF chunk ingestion:

```python
result = pipeline.ingest(
    input_path="data/kb_review_inputs/chunks.jsonl",
    document_type="pdf_chunks",
    output_path="data/kb_unified_ingestion/pdf_chunks.jsonl",
    pdf_source_dir="data/kb_review_inputs",
)
```

Check the result:

```python
print(result.status)
print(result.total_records)
print(result.total_chunks)
print(result.output_path)
print(result.errors)
print(result.warnings)
```

The `pdf_source_dir` argument is optional. When supplied, the existing PDF source validator is executed.

The pipeline itself does not generate embeddings or write to a database; the
indexing step in section 9A does.

---

## 9A. Embeddings and Index

**Files:** `app/kb/indexing/embedder.py`, `app/kb/indexing/store.py`, `app/kb/indexing/__main__.py`

The indexing step runs the unified ingestion pipeline on all four inputs,
embeds every chunk, and replaces the index in PostgreSQL:

```bash
cd services/conversation
python -m app.kb.indexing --database-url postgresql://user:pass@host:5432/dbname
```

`KB_DATABASE_URL` can be set instead of `--database-url`. The database needs
the pgvector extension, which RDS PostgreSQL provides.

- **Embeddings.** `intfloat/multilingual-e5-small` (384 dimensions), run
  locally on the CPU through `sentence-transformers`. It is multilingual, so a
  caller's question in Hindi or Kannada matches the English documents. The
  model is downloaded on first use (about 470 MB). E5 needs a `passage: `
  prefix on documents and a `query: ` prefix on questions.
- **Tables.** `kb_chunks` holds one row per chunk: ID, source document,
  product, section, chunk type, topic, text, metadata, payload, embedding, and
  a generated full-text search column. `kb_index` holds the model name,
  dimensions, chunk count and build time. DOCX and PDF chunks name their
  fields differently, and both are mapped onto the same columns.
- **Rebuilds are atomic.** The whole index is replaced in one transaction, so
  the control layer reads either the old index or the new one. An empty
  result, duplicate chunk IDs across sources, or a wrong-sized vector stops the
  build without touching the index.
- **The control layer reads it.** `search_knowledge` and `get_rate` are
  answered from these tables, and the control layer checks that the model in
  `kb_index` matches its own before searching. Changing the model means
  rebuilding the index and updating the control layer together.
- **Source JSON is optional.** If the four reviewed PDF source files sit next
  to `chunks.jsonl`, the PDF chunks are cross-checked against them.

Current build: 626 chunks (475 DOCX, 151 PDF) in about a minute once the model
is downloaded.

---

## 10. Running the Pipeline

All commands below should be executed from:

```bash
cd services/conversation
```

### 10.1 Run Unified Ingestion

Execute:

```bash
python scripts/test_unified_ingestion.py
```

This integration script processes all four source inputs:

- `Assets_KB.docx`
- `CASA+TD KB.docx`
- `MF HI LI 3IN1 KB.docx`
- Reviewed PDF `chunks.jsonl`

Generated outputs are saved under:

```text
data/kb_unified_ingestion/
```

### 10.2 Run Individual DOCX Chunking Integration

```bash
python scripts/test_docx_chunking_pipeline.py
```

This script tests the DOCX parser, normalizer and chunker together.

### 10.3 Run PDF Chunk Validation Separately

```bash
python -m app.kb.validation.pdf_chunk_validator \
    --chunks data/kb_review_inputs/chunks.jsonl \
    --source-dir data/kb_review_inputs
```

This generates a PDF validation report alongside the chunks file.

---

## 11. Testing

The KB module uses pytest for automated testing.

Run all KB tests:

```bash
pytest app/kb/tests/ -v
```

Run ingestion tests independently:

```bash
pytest app/kb/tests/test_ingestion_pipeline.py -v
```

Run chunking tests:

```bash
pytest app/kb/tests/test_docx_chunker.py -v
```

Run PDF loader tests:

```bash
pytest app/kb/tests/test_pdf_chunk_loader.py -v
```

### Tested Functionality

**DOCX parser:**

- L1–L4 heading classification.
- Leading tab detection.
- Font formatting extraction.
- Paragraph extraction.
- Table extraction.
- Hierarchy construction.
- Full DOCX parsing.

**Normalization:**

- Paragraph normalization.
- List item normalization.
- Heading hierarchy preservation.
- Table row normalization.
- Product and section context.
- Source document preservation.
- Empty document handling.
- Table headers and values.

**Chunking:**

- Structure-aware grouping.
- Token estimation.
- Table-row integrity.
- Source metadata preservation.
- Payload preservation.
- Oversized record handling.

**PDF loading:**

- JSONL parsing.
- Required field validation.
- Duplicate ID detection.
- Payload preservation.

**Unified ingestion:**

- DOCX ingestion.
- PDF chunk ingestion.
- Document type validation.
- Common chunk validation.
- Optional PDF source validation.
- JSONL output generation.
- Error handling.

All KB automated tests have passed following the implementation of the unified ingestion pipeline.

---

## 12. Current Integration Results

The unified ingestion pipeline has been executed against all four actual source inputs.

### 12.1 DOCX Results

| Document              | Normalized Records |  Chunks |
| --------------------- | -----------------: | ------: |
| Assets_KB.docx        |                470 |     163 |
| CASA+TD KB.docx       |                883 |     247 |
| MF HI LI 3IN1 KB.docx |                239 |      65 |
| **Total**             |          **1,592** | **475** |

### 12.2 PDF Results

| Input               | Chunks |
| ------------------- | -----: |
| Reviewed PDF chunks |    151 |

### 12.3 Overall Results

| Metric                  |  Result |
| ----------------------- | ------: |
| Source inputs processed |       4 |
| Successful inputs       |       4 |
| Failed inputs           |       0 |
| DOCX normalized records |   1,592 |
| DOCX chunks             |     475 |
| PDF chunks              |     151 |
| **Total chunks**        | **626** |

All four inputs completed successfully and generated JSONL output.

The results confirm that the parser, normalizer, chunker, PDF loader and unified ingestion orchestration work together on the current source documents.

Successful ingestion does not, by itself, establish retrieval quality. A separate chunk-quality review is still required.

---

## 13. Current Limitations and Pending Validation

The following areas require further work or validation.

### 13.1 DOCX Table Semantics

- Semantic reconstruction of multi-row table headers.
- Converting merged-cell relationships into normalized table semantics.
- Handling tables without an explicit header row.
- Further validation of complex table relationships.

### 13.2 Chunk Quality

- Semantic quality of grouped records.
- Preservation of all banking values and conditions.
- Table header/value association.
- Metadata consistency between DOCX and PDF chunks.
- Global chunk ID uniqueness across all sources.
- Review of null and structured payloads.

### 13.3 Retrieval Infrastructure

Embedding, indexing and retrieval are in place (section 9A). Still to do:

- Retrieval evaluation on a larger set of representative questions, including
  all eight languages.
- RAG answer generation in Section B from the returned passages.

---

## 14. Next Development Stages

### Stage 1: Chunk Quality Validation

Inspect generated chunks for:

- Product and section context.
- Table header/value relationships.
- Banking rates and charges.
- Source traceability.
- Metadata consistency.
- Unique identifiers.

### Stage 2: Embeddings and Indexing

Done. See section 9A.

### Stage 3: Retrieval

Done in the control layer, as `search_knowledge` and `get_rate`. See
"Knowledge and rates" in `services/control/README.md`. Retrieval quality still
needs evaluating against a larger set of representative questions.

### Stage 4: RAG Integration

Connect retrieval to the multilingual banking voice agent.

Generated answers should be grounded in retrieved knowledge-base information rather than unsupported assumptions.

The system should preserve source traceability and avoid inventing banking rates, fees or eligibility conditions.

---

## 15. Design Principles

The KB pipeline follows these principles:

1. **Preserve source information:** Original documents and reviewed extraction outputs remain unchanged.
2. **Structure-aware processing:** Product and section hierarchies are preserved.
3. **Traceability:** Records and chunks retain source information and available location details.
4. **Banking accuracy:** Rates, charges, fees and eligibility conditions must be preserved without accidental modification.
5. **Separation of responsibilities:** Parsing, normalization, chunking, validation, embeddings and retrieval remain separate components.
6. **Testability:** Each processing stage has independent automated tests.
7. **Controlled ingestion:** The PDF review workflow remains part of the ingestion process and is not bypassed.

The goal is to build a reliable, maintainable and traceable knowledge pipeline that supports accurate multilingual banking conversations.
