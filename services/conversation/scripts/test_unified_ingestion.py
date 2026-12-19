
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from app.kb.ingestion import KBIngestionPipeline


def main():
    pipeline = KBIngestionPipeline(max_tokens=500)

    documents = [
        {
            "name": "Assets_KB.docx",
            "path": BASE_DIR / "data/source/Assets_KB.docx",
            "type": "docx",
        },
        {
            "name": "CASA+TD KB.docx",
            "path": BASE_DIR / "data/source/CASA+TD KB.docx",
            "type": "docx",
        },
        {
            "name": "MF HI LI 3IN1 KB.docx",
            "path": BASE_DIR / "data/source/MF HI LI 3IN1 KB.docx",
            "type": "docx",
        },
        {
            "name": "PDF reviewed chunks",
            "path": BASE_DIR / "data/kb_review_inputs/chunks.jsonl",
            "type": "pdf_chunks",
        },
    ]

    output_dir = BASE_DIR / "data/kb_unified_ingestion"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for document in documents:
        print(f"\n{'=' * 60}")
        print(f"Processing: {document['name']}")
        print("=" * 60)

        if not document["path"].exists():
            print(f"SKIPPED: File not found: {document['path']}")
            continue

        output_path = output_dir / (
            document["path"].stem + "_chunks.jsonl"
        )

        kwargs = {
            "input_path": document["path"],
            "document_type": document["type"],
            "output_path": output_path,
        }

        if document["type"] == "pdf_chunks":
            kwargs["pdf_source_dir"] = (
                BASE_DIR / "data/kb_review_inputs"
            )

        result = pipeline.ingest(**kwargs)
        results.append(result)

        print("Status:", result.status)
        print("Source:", result.source_document)
        print("Records:", result.total_records)
        print("Chunks:", result.total_chunks)
        print("Output:", result.output_path)

        if result.warnings:
            print("Warnings:")
            for warning in result.warnings:
                print(" -", warning)

        if result.errors:
            print("Errors:")
            for error in result.errors:
                print(" -", error)

    print(f"\n{'=' * 60}")
    print("UNIFIED INGESTION SUMMARY")
    print("=" * 60)

    total_chunks = 0

    for result in results:
        total_chunks += result.total_chunks

        print(
            f"{result.source_document}: "
            f"{result.status} | "
            f"{result.total_chunks} chunks"
        )

    print("-" * 60)
    print("Documents processed:", len(results))
    print("Successful:", sum(r.successful for r in results))
    print("Failed:", sum(not r.successful for r in results))
    print("Total chunks:", total_chunks)

    if any(not result.successful for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
