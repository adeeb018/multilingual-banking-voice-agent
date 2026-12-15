
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from app.kb.chunking.chunk_schemas import KBChunk


DEFAULT_MAX_TOKENS = 500


def _estimate_tokens(text: str) -> int:
    """
    Approximate token count.

    This is a lightweight fallback. A real tokenizer can be
    supplied through the token_counter argument.
    """
    return max(1, math.ceil(len(text) / 4))



def _serialize(value: Any) -> Any:
    """Convert Pydantic models and nested values into JSON-safe data."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return {
            key: _serialize(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]

    # Support dataclasses, SimpleNamespace and similar objects.
    if hasattr(value, "__dict__"):
        return {
            key: _serialize(item)
            for key, item in vars(value).items()
        }

    return value



def _get(record: Any, field: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(field, default)

    return getattr(record, field, default)


def _location_key(record: Any) -> tuple[Any, ...]:
    location = _serialize(_get(record, "source_location"))

    if isinstance(location, dict):
        return (
            location.get("block_index"),
            location.get("table_index"),
            location.get("row_index"),
        )

    return (None, None, None)


def _record_text(record: Any) -> str:
    content = _get(record, "content", "")
    return str(content).strip()


def _record_metadata(record: Any) -> dict[str, Any]:
    return {
        "product": _get(record, "product"),
        "section": _get(record, "section"),
        "subsection": _get(record, "subsection"),
        "heading_path": _serialize(_get(record, "heading_path")),
        "content_type": str(_get(record, "content_type", "")),
        "source_document": _get(record, "source_document"),
        "source_location": _serialize(_get(record, "source_location")),
    }


def _record_payload(record: Any) -> dict[str, Any]:
    return {
        "record_id": _get(record, "record_id"),
        "content": _record_text(record),
        "content_type": _content_type(record),
        "table_headers": _serialize(_get(record, "table_headers")),
        "table_values": _serialize(_get(record, "table_values")),
        "metadata": _serialize(_get(record, "metadata", {})) or {},
    }


def _content_type(record: Any) -> str:
    value = _get(record, "content_type", "")
    return str(getattr(value, "value", value)).lower()


def _is_table_row(record: Any) -> bool:
    return _content_type(record).endswith("table_row")


def _group_key(record: Any) -> tuple[Any, ...]:
    """
    Records can only be grouped when they belong to the same
    source document and content hierarchy.
    """
    return (
        _get(record, "source_document"),
        _get(record, "product"),
        _get(record, "section"),
        _get(record, "subsection"),
        str(_serialize(_get(record, "heading_path"))),
    )


def _table_key(record: Any) -> tuple[Any, ...]:
    location = _location_key(record)

    return (
        _get(record, "source_document"),
        location[1],
    )


def _chunk_id(records: Sequence[Any]) -> str:
    """
    Generate deterministic IDs without relying on record IDs,
    which may be randomly generated.
    """
    identity = []

    for record in records:
        identity.append({
            "source_document": _get(record, "source_document"),
            "source_location": _serialize(_get(record, "source_location")),
            "heading_path": _serialize(_get(record, "heading_path")),
            "content": _record_text(record),
        })

    raw = repr(identity).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:16]

    return f"docx_{digest}"


def _format_record(record: Any) -> str:
    content = _record_text(record)

    headers = _serialize(_get(record, "table_headers"))
    values = _serialize(_get(record, "table_values"))

    if _is_table_row(record):
        parts = []

        if headers:
            parts.append("Headers: " + str(headers))

        if values:
            parts.append("Values: " + str(values))

        if content:
            parts.append(content)

        return "\n".join(parts)

    return content


def _build_chunk(records: Sequence[Any], oversized: bool = False) -> KBChunk:
    text = "\n\n".join(
        formatted
        for record in records
        if (formatted := _format_record(record))
    )

    first = records[0]
    metadata = _record_metadata(first)

    metadata.update({
        "record_count": len(records),
        "source_locations": [
            _serialize(_get(record, "source_location"))
            for record in records
        ],
        "oversized": oversized,
    })

    payload = {
        "records": [_record_payload(record) for record in records]
    }

    return KBChunk(
        id=_chunk_id(records),
        text=text,
        metadata=metadata,
        payload=payload,
    )


def chunk_docx_records(
    records: Sequence[Any],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> list[KBChunk]:
    """
    Convert normalized DOCX KnowledgeRecords into retrieval chunks.

    Rules:
    - Do not cross product or section boundaries.
    - Do not cross heading hierarchy boundaries.
    - Keep rows from different tables separate.
    - Never split an individual table row.
    - Preserve original record data in the payload.
    - Keep oversized individual records intact.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")

    counter = token_counter or _estimate_tokens

    chunks: list[KBChunk] = []
    current_records: list[Any] = []
    current_key: tuple[Any, ...] | None = None
    current_table_key: tuple[Any, ...] | None = None
    current_is_table = False

    def flush() -> None:
        nonlocal current_records

        if current_records:
            chunks.append(_build_chunk(current_records))
            current_records = []

    for record in records:
        formatted = _format_record(record)

        if not formatted:
            continue

        record_group_key = _group_key(record)
        record_is_table = _is_table_row(record)
        record_table_key = _table_key(record) if record_is_table else None

        if current_records:
            hierarchy_changed = record_group_key != current_key
            table_changed = (
                record_is_table
                and current_is_table
                and record_table_key != current_table_key
            )
            content_type_changed = record_is_table != current_is_table

            if hierarchy_changed or table_changed or content_type_changed:
                flush()

        record_tokens = counter(formatted)

        if record_tokens > max_tokens:
            flush()
            chunks.append(_build_chunk([record], oversized=True))
            current_key = None
            current_table_key = None
            current_is_table = False
            continue

        candidate_records = current_records + [record]
        candidate_text = "\n\n".join(
            _format_record(item) for item in candidate_records
        )

        if current_records and counter(candidate_text) > max_tokens:
            flush()

        if not current_records:
            current_key = record_group_key
            current_table_key = record_table_key
            current_is_table = record_is_table

        current_records.append(record)

    flush()

    return chunks


def chunk_normalization_result(
    result: Any,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> list[KBChunk]:
    """
    Convenience wrapper for the existing NormalizationResult model.
    """
    records = _get(result, "records")

    if records is None:
        raise ValueError(
            "NormalizationResult must contain a 'records' field"
        )

    return chunk_docx_records(
        records=records,
        max_tokens=max_tokens,
        token_counter=token_counter,
    )
