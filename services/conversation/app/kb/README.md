# Banking Knowledge Base (KB)

## 1. Overview

The Knowledge Base (KB) module is responsible for extracting, structuring, and preparing banking information from source documents for use by the multilingual banking voice agent.

The source documents contain banking information such as:

- Savings accounts and their features.
- CASA and term deposit products.
- Mutual funds and insurance products.
- Eligibility requirements.
- Interest rates, fees and charges.
- Product comparisons and benefits.

The objective is to transform these documents into structured, traceable knowledge records that can eventually be used by the RAG (Retrieval-Augmented Generation) system.

The KB pipeline is designed to preserve the original document structure and important banking information instead of treating the entire document as plain text.

---

## 2. Source Documents

The current ingestion pipeline works with three DOCX documents:

| Document                | Description                                            |
| ----------------------- | ------------------------------------------------------ |
| `Assets_KB.docx`        | Banking asset products and related information         |
| `CASA+TD KB.docx`       | Savings accounts and term deposit information          |
| `MF HI LI 3IN1 KB.docx` | Mutual funds, insurance and 3-in-1 account information |

These documents are stored in:

```text
data/source/
```

The original source documents are kept unchanged.

---

## 3. Architecture

The current implementation consists of two major stages:

1. Document extraction
2. Knowledge normalization

```text
                  Source DOCX Documents
                           |
                           v
                    DOCX Parser
                           |
             +-------------+-------------+
             |             |             |
          Headings      Paragraphs     Tables
           L1-L4        and Lists
             |             |             |
             +-------------+-------------+
                           |
                           v
                   Extracted JSON
                           |
                           v
                     Normalizer
                           |
             +-------------+-------------+
             |             |             |
        Paragraphs      List Items    Table Rows
        Normalizer      Normalizer    Normalizer
             |             |             |
             +-------------+-------------+
                           |
                           v
                  Normalized Records
                           |
                           v
                   Normalized JSON
                           |
                           v
                 Future: Chunking
                           |
                           v
              Future: Embeddings / Index
                           |
                           v
                 Future: Retrieval
```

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
└── tests/
    ├── test_docx_parser.py
    ├── test_normalizer.py
    └── test_table_normalizer.py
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
└── processed/
    ├── Assets_KB.json
    ├── CASA+TD KB.json
    ├── MF HI LI 3IN1 KB.json
    │
    └── normalized/
        ├── Assets_KB.json
        ├── CASA+TD KB.json
        └── MF HI LI 3IN1 KB.json
```

---

## 5. Stage 1: Document Extraction

**File:** `app/kb/parser/docx_parser.py`

The DOCX parser uses `python-docx` to extract content from Word documents.

It traverses paragraphs and tables in document order and converts them into a structured JSON representation.

### 5.1 Heading Classification

The banking documents use formatting conventions to distinguish product headings, sections and subsections.

The parser uses the following rules:

| Heading                | Font Size | Formatting           | Leading Tabs |
| ---------------------- | --------: | -------------------- | -----------: |
| L1 – Product           |     14 pt | Bold and underlined  |            0 |
| L2 – Section           |     13 pt | Bold, not underlined |            0 |
| L3 – Subsection        |     12 pt | Bold, not underlined |            1 |
| L4 – Nested subsection |     12 pt | Bold, not underlined |            2 |

Paragraphs that do not satisfy these rules are treated as content.

Leading tab elements are detected directly from the DOCX XML because paragraph indentation alone does not capture the indentation convention used by these documents.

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

The current extraction implementation has been manually validated against the three source documents.

### 5.4 Extracted JSON Structure

Example:

```json
{
  "document": {
    "filename": "CASA+TD KB.docx",
    "format": "docx"
  },
  "content": [],
  "sections": [
    {
      "type": "heading",
      "level": 1,
      "title": "AU Royale Savings Account",
      "content": [],
      "children": [
        {
          "type": "heading",
          "level": 2,
          "title": "Eligibility",
          "content": [
            {
              "type": "paragraph",
              "text": "Applicant must be an Indian citizen."
            },
            {
              "type": "list_item",
              "text": "Maintain the required balance."
            }
          ],
          "children": []
        }
      ]
    }
  ]
}
```

The `children` field represents nested headings, while `content` contains paragraphs, lists and tables belonging to that heading.

---

## 6. Stage 2: Knowledge Normalization

Normalization converts the extracted JSON into consistent knowledge records.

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

| Field             | Description                                         |
| ----------------- | --------------------------------------------------- |
| `record_id`       | Unique identifier generated for each record         |
| `product`         | Banking product name                                |
| `section`         | Main section                                        |
| `subsection`      | Deepest applicable subsection                       |
| `heading_path`    | Complete heading hierarchy                          |
| `content_type`    | Paragraph, list item or table row                   |
| `content`         | Retrieval-friendly text                             |
| `table_headers`   | Original table column headers                       |
| `table_values`    | Original table row values                           |
| `source_document` | Original document filename                          |
| `source_location` | Location information within the extracted structure |
| `metadata`        | Additional information                              |

### 6.2 Paragraph and List Normalization

**File:** `normalizer.py`

The normalizer recursively traverses the L1–L4 hierarchy.

It tracks the current:

- Product.
- Section.
- Subsection.
- Complete heading path.

Paragraphs and list items are converted into individual `KnowledgeRecord` objects.

For example, extracted content:

```text
Product: AU Royale Savings Account
Section: Eligibility

Applicant must be an Indian citizen.
```

Normalized content:

```text
AU Royale Savings Account > Eligibility:
Applicant must be an Indian citizen.
```

Adding the hierarchy to the content ensures that individual records retain useful context when retrieved independently.

### 6.3 Table Normalization

**File:** `table_normalizer.py`

Tables are converted into individual row-level knowledge records.

The current implementation:

1. Reads the first row as the table header.
2. Extracts subsequent rows.
3. Associates each cell value with its corresponding header.
4. Preserves the original header and cell values.
5. Adds product and section context.
6. Records table and row location metadata.

Example source table:

| Parameter             | Details      |
| --------------------- | ------------ |
| Balance Requirement   | AQB Rs 2,000 |
| Annual Debit Card Fee | Rs 349 + GST |

Normalized records:

```text
Parameter: Balance Requirement;
Details: AQB Rs 2,000
```

```text
Parameter: Annual Debit Card Fee;
Details: Rs 349 + GST
```

Each row becomes a separate `TABLE_ROW` record.

This approach preserves the relationship between banking parameters and their values.

---

## 7. Running the Pipeline

All commands below should be executed from:

```bash
cd services/conversation
```

### 7.1 Extract DOCX Documents

Run the parser:

```bash
python app/kb/parser/docx_parser.py \
  "data/source/CASA+TD KB.docx"
```

For the other documents:

```bash
python app/kb/parser/docx_parser.py \
  "data/source/Assets_KB.docx"

python app/kb/parser/docx_parser.py \
  "data/source/MF HI LI 3IN1 KB.docx"
```

The extracted JSON files are saved under:

```text
data/processed/
```

### 7.2 Normalize Extracted JSON

Run the normalizer:

```bash
python -m app.kb.normalization.normalizer \
  "data/processed/CASA+TD KB.json"
```

For the remaining documents:

```bash
python -m app.kb.normalization.normalizer \
  "data/processed/Assets_KB.json"

python -m app.kb.normalization.normalizer \
  "data/processed/MF HI LI 3IN1 KB.json"
```

Normalized JSON files are saved under:

```text
data/processed/normalized/
```

### 7.3 Output Information

The normalizer prints:

- Source document.
- Total normalized records.
- Number of table records.
- Output file location.

---

## 8. Testing

The KB module uses pytest for automated testing.

Current test files:

```text
app/kb/tests/
├── test_docx_parser.py
├── test_normalizer.py
└── test_table_normalizer.py
```

Run the complete test suite:

```bash
pytest app/kb/tests/ -v
```

### Tested Functionality

**Parser tests:**

- L1–L4 heading classification.
- Leading tab detection.
- Font formatting extraction.
- Paragraph extraction.
- Table extraction.
- Hierarchy construction.
- Full DOCX parsing.

**Normalization tests:**

- Paragraph normalization.
- List item normalization.
- Heading hierarchy preservation.
- Table row normalization.
- Product and section context.
- Source document preservation.
- Empty document handling.
- Table headers and values.
- Empty rows and cells.

All current automated tests have passed.

The three source documents have also been manually validated for extraction and normalization.

---

## 9. Current Implementation Status

| Component                                 | Status      |
| ----------------------------------------- | ----------- |
| DOCX parsing                              | Implemented |
| L1–L4 heading detection                   | Implemented |
| Paragraph extraction                      | Implemented |
| List extraction                           | Implemented |
| Basic table extraction                    | Implemented |
| Hierarchical JSON generation              | Implemented |
| Pydantic knowledge schemas                | Implemented |
| Paragraph normalization                   | Implemented |
| List normalization                        | Implemented |
| Table row normalization                   | Implemented |
| Automated tests                           | Passing     |
| Validation against three source documents | Completed   |

### Current Limitations

The following capabilities are not yet implemented or fully validated:

- Semantic reconstruction of multi-row table headers.
- Converting merged-cell relationships into normalized table semantics.
- Handling tables without an explicit header row.
- Global source-document block indexing.
- Chunking and token-aware splitting.
- Embedding generation.
- Vector database indexing.
- Retrieval and answer generation.

The current table normalizer assumes that the first row contains the column headers. Table extraction itself preserves basic row and cell structure, but more complex table semantics require additional processing.

---

## 10. Next Development Stages

The next stages will extend the current pipeline.

### Stage 3: Structure-Aware Chunking

Create a chunking module that groups related normalized records while preserving product and section context.

The chunker should consider:

- Related paragraphs.
- Related list items.
- Section boundaries.
- Token limits.
- Table row integrity.
- Banking values and conditions.

### Stage 4: Embeddings and Indexing

Generate embeddings for the normalized chunks and store them in a vector database.

The index should preserve useful metadata such as product, section, source document and content type.

### Stage 5: Retrieval

Implement retrieval that can identify relevant banking information based on user queries.

### Stage 6: RAG Integration

Connect retrieval to the banking voice agent so that it can answer product-related questions using the knowledge base.

The generated answers should be grounded in retrieved information rather than unsupported assumptions.

---

## 11. Design Principles

The KB pipeline follows these principles:

1. **Preserve source information:** Original documents and extracted JSON remain unchanged.
2. **Structure-aware processing:** Product and section hierarchies are preserved.
3. **Traceability:** Normalized records retain their source document and available location information.
4. **Banking accuracy:** Rates, charges, fees and eligibility values should be preserved without accidental modification.
5. **Separation of responsibilities:** Parsing, normalization, table processing, chunking and retrieval remain separate components.
6. **Testability:** Each processing stage should have independent automated tests.

The goal is to build a reliable and maintainable knowledge pipeline that can support accurate, multilingual banking conversations.
