
from pathlib import Path
import json
import sys

from pathlib import Path

# Add services/conversation to Python's import path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from app.kb.parser.docx_parser import parse_docx
from app.kb.normalization.normalizer import normalize_document
from app.kb.chunking.docx_chunker import chunk_normalization_result


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DOCUMENTS = [
    BASE_DIR / "data" / "source" / "Assets_KB.docx",
    BASE_DIR / "data" / "source" / "CASA+TD KB.docx",
    BASE_DIR / "data" / "source" / "MF HI LI 3IN1 KB.docx",
]

OUTPUT_DIR = BASE_DIR / "data" / "kb_chunking_test"

MAX_TOKENS = 500


# --------------------------------------------------
# Pipeline
# --------------------------------------------------

def process_document(document_path: Path) -> dict:
    print("\n" + "=" * 70)
    print(f"Processing: {document_path.name}")
    print("=" * 70)

    if not document_path.exists():
        raise FileNotFoundError(
            f"Document not found: {document_path}"
        )

    # 1. Parse DOCX
    extracted_data = parse_docx(document_path)

    print("\n[Parser]")
    print("Document parsed successfully")

    # 2. Normalize
    normalized = normalize_document(extracted_data)

    print("\n[Normalizer]")
    print(f"Records generated: {normalized.total_records}")

    # 3. Chunk
    chunks = chunk_normalization_result(
        normalized,
        max_tokens=MAX_TOKENS,
    )

    print("\n[Chunker]")
    print(f"Chunks generated: {len(chunks)}")

    # 4. Calculate statistics
    token_sizes = [
        max(1, (len(chunk.text) + 3) // 4)
        for chunk in chunks
    ]

    oversized_chunks = [
        chunk for chunk in chunks
        if chunk.metadata.get("oversized")
    ]

    table_chunks = [
        chunk for chunk in chunks
        if any(
            record.get("content_type") == "table_row"
            for record in chunk.payload.get("records", [])
        )
    ]

    print("\n[Statistics]")
    print(f"Total records: {normalized.total_records}")
    print(f"Total chunks: {len(chunks)}")

    if token_sizes:
        print(f"Average estimated tokens: {sum(token_sizes) / len(token_sizes):.2f}")
        print(f"Maximum estimated tokens: {max(token_sizes)}")
        print(f"Minimum estimated tokens: {min(token_sizes)}")

    print(f"Oversized chunks: {len(oversized_chunks)}")
    print(f"Chunks containing table rows: {len(table_chunks)}")

    # 5. Save chunks
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{document_path.stem}_chunks.jsonl"

    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(
                    chunk.model_dump(mode="json"),
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"\nSaved chunks to: {output_path}")

    return {
        "document": document_path.name,
        "records": normalized.total_records,
        "chunks": len(chunks),
        "oversized": len(oversized_chunks),
        "table_chunks": len(table_chunks),
        "output": str(output_path),
    }


def main():
    results = []

    for document_path in DOCUMENTS:
        try:
            results.append(process_document(document_path))
        except Exception as exc:
            print(
                f"\nERROR processing {document_path.name}: {exc}",
                file=sys.stderr,
            )
            raise

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for result in results:
        print(
            f"{result['document']}: "
            f"{result['records']} records | "
            f"{result['chunks']} chunks | "
            f"{result['oversized']} oversized"
        )

    print("\nAll documents processed successfully.")


if __name__ == "__main__":
    main()
