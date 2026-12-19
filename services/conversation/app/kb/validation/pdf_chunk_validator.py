
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EXPECTED_SOURCES = {
    "charges.json",
    "deposit_savings_accounts.json",
    "loan_rates.json",
    "term_deposit_rates.json",
}

REQUIRED_CHUNK_FIELDS = {"id", "text", "metadata"}

REQUIRED_METADATA_FIELDS = {
    "bank",
    "effective_date",
    "source_file",
    "parent_heading",
    "chunk_type",
    "topic",
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_chunks(path: Path):
    chunks = []
    errors = []

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(
                    f"Line {line_no}: invalid JSON: {exc}"
                )

    return chunks, errors


def collect_source_ids(value: Any, result: set[str]) -> None:
    """Collect explicit IDs from nested source JSON objects."""

    if isinstance(value, dict):
        item_id = value.get("id")

        if isinstance(item_id, str):
            result.add(item_id)

        for child in value.values():
            collect_source_ids(child, result)

    elif isinstance(value, list):
        for child in value:
            collect_source_ids(child, result)


def collect_payload_ids(value: Any, result: set[str]) -> None:
    if isinstance(value, dict):
        item_id = value.get("id")

        if isinstance(item_id, str):
            result.add(item_id)

        for child in value.values():
            collect_payload_ids(child, result)

    elif isinstance(value, list):
        for child in value:
            collect_payload_ids(child, result)


def validate_chunks(
    chunks: list[dict],
    source_dir: Path,
) -> dict[str, Any]:

    errors = []
    warnings = []

    ids = []
    source_counts = Counter()
    type_counts = Counter()
    topic_counts = Counter()
    payload_types = Counter()
    null_payload_chunks = []
    missing_metadata = defaultdict(list)

    source_ids_by_file = {}

    # Load source documents and collect IDs.
    for filename in EXPECTED_SOURCES:
        source_path = source_dir / filename

        if not source_path.exists():
            errors.append(f"Missing source file: {source_path}")
            continue

        source = load_json(source_path)
        source_ids = set()
        collect_source_ids(source, source_ids)
        source_ids_by_file[filename] = source_ids

    # Validate individual chunks.
    for index, chunk in enumerate(chunks, 1):
        if not isinstance(chunk, dict):
            errors.append(f"Chunk {index}: expected JSON object")
            continue

        missing_fields = REQUIRED_CHUNK_FIELDS - chunk.keys()

        if missing_fields:
            errors.append(
                f"Chunk {index}: missing fields {sorted(missing_fields)}"
            )
            continue

        chunk_id = chunk["id"]
        text = chunk["text"]
        metadata = chunk["metadata"]
        payload = chunk.get("payload")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            errors.append(f"Chunk {index}: invalid ID")
        else:
            ids.append(chunk_id)

        if not isinstance(text, str) or not text.strip():
            errors.append(f"Chunk {index}: empty or invalid text")

        if not isinstance(metadata, dict):
            errors.append(f"Chunk {index}: metadata must be an object")
            continue

        missing = REQUIRED_METADATA_FIELDS - metadata.keys()

        for field in missing:
            missing_metadata[field].append(chunk_id)

        source_file = metadata.get("source_file")

        if source_file not in EXPECTED_SOURCES:
            errors.append(
                f"{chunk_id}: unexpected source_file {source_file!r}"
            )
        else:
            source_counts[source_file] += 1

        type_counts[metadata.get("chunk_type", "<missing>")] += 1
        topic_counts[metadata.get("topic", "<missing>")] += 1
        payload_types[type(payload).__name__] += 1

        if payload is None:
            null_payload_chunks.append(chunk_id)
        elif not isinstance(payload, (dict, list)):
            errors.append(
                f"{chunk_id}: payload must be object, list or null"
            )

    # Duplicate ID check.
    duplicates = [
        chunk_id
        for chunk_id, count in Counter(ids).items()
        if count > 1
    ]

    if duplicates:
        errors.append(f"Duplicate chunk IDs: {duplicates}")

    # Compare payload IDs against IDs in the corresponding source.
    payload_ids_by_file = defaultdict(set)

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        source_file = metadata.get("source_file")

        if source_file not in EXPECTED_SOURCES:
            continue

        collect_payload_ids(
            chunk.get("payload"),
            payload_ids_by_file[source_file],
        )

    source_id_report = {}

    for filename, source_ids in source_ids_by_file.items():
        payload_ids = payload_ids_by_file[filename]
        unmatched = sorted(payload_ids - source_ids)

        source_id_report[filename] = {
            "source_object_ids": len(source_ids),
            "payload_ids": len(payload_ids),
            "payload_ids_not_found_in_source": unmatched,
        }

        if unmatched:
            warnings.append(
                f"{filename}: payload IDs not found in source: "
                f"{unmatched}"
            )

    # Source-level counts.
    missing_sources = EXPECTED_SOURCES - set(source_counts)

    if missing_sources:
        warnings.append(
            f"No chunks found for sources: {sorted(missing_sources)}"
        )

    return {
        "total_chunks": len(chunks),
        "unique_ids": len(set(ids)),
        "source_counts": dict(source_counts),
        "chunk_type_counts": dict(type_counts),
        "topic_counts": dict(topic_counts),
        "payload_type_counts": dict(payload_types),
        "null_payload_chunks": null_payload_chunks,
        "missing_metadata": dict(missing_metadata),
        "source_id_report": source_id_report,
        "errors": errors,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate PDF-derived RAG chunks."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        required=True,
        help="Path to chunks.jsonl",
    )

    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/kb_review_inputs"),
        help="Directory containing the four original JSON files",
    )

    args = parser.parse_args()

    chunks, parse_errors = load_chunks(args.chunks)

    report = validate_chunks(chunks, args.source_dir)
    report["errors"].extend(parse_errors)

    print("\n========== PDF CHUNK VALIDATION ==========\n")

    print("Total chunks:", report["total_chunks"])
    print("Unique IDs:", report["unique_ids"])

    print("\nChunks by source:")
    for source, count in sorted(report["source_counts"].items()):
        print(f"  {source}: {count}")

    print("\nChunk types:")
    for name, count in sorted(report["chunk_type_counts"].items()):
        print(f"  {name}: {count}")

    print("\nPayload types:")
    for name, count in sorted(report["payload_type_counts"].items()):
        print(f"  {name}: {count}")

    print("\nNull payload chunks:")
    for chunk_id in report["null_payload_chunks"]:
        print(" ", chunk_id)

    print("\nSource ID comparison:")
    for filename, details in report["source_id_report"].items():
        print(f"\n  {filename}")
        print("    Source IDs:", details["source_object_ids"])
        print("    Payload IDs:", details["payload_ids"])
        print(
            "    Unmatched payload IDs:",
            details["payload_ids_not_found_in_source"],
        )

    print("\nWarnings:")
    for warning in report["warnings"]:
        print("  WARNING:", warning)

    print("\nErrors:")
    for error in report["errors"]:
        print("  ERROR:", error)

    report_path = args.chunks.with_name(
        "pdf_chunk_validation_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {report_path}")

    if report["errors"]:
        raise SystemExit(1)

    print("\nStructural validation passed.")


if __name__ == "__main__":
    main()
