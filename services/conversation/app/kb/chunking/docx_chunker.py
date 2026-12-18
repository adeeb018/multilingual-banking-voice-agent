
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from app.kb.chunking.chunk_schemas import KBChunk


DEFAULT_SOFT_TOKENS = 300
DEFAULT_MAX_TOKENS = 420
E5_TOKENIZER_MODEL = "intfloat/multilingual-e5-small"
E5_PASSAGE_PREFIX = "passage: "


@lru_cache(maxsize=1)
def _load_e5_tokenizer(model_name: str = E5_TOKENIZER_MODEL) -> Any:
    """Load the HuggingFace tokenizer for E5 without silent non-tokenizer fallback."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)


def count_e5_tokens(text: str, model_name: str = E5_TOKENIZER_MODEL) -> int:
    """Count exact E5 WordPiece tokens including the `passage: ` prefix."""
    tokenizer = _load_e5_tokenizer(model_name)
    return len(tokenizer.encode(f"{E5_PASSAGE_PREFIX}{text}", truncation=False))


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


def _raw_record_content(record: Any) -> str:
    content = _get(record, "content", "")
    return str(content).strip()


def _content_type(record: Any) -> str:
    value = _get(record, "content_type", "")
    return str(getattr(value, "value", value)).lower()


def _is_table_row(record: Any) -> bool:
    return _content_type(record).endswith("table_row")


def _heading_path_list(record: Any) -> list[str]:
    raw = _serialize(_get(record, "heading_path")) or []
    return [str(item).strip() for item in raw if str(item).strip()]


def _effective_hierarchy(record: Any) -> tuple[str | None, str | None, tuple[str, ...]]:
    """
    Resolve (L1 product, L2 section, L3+ subpath) using heading_path as authoritative,
    while supporting synthetic test records with partial heading_path metadata.
    """
    hp = _heading_path_list(record)
    raw_product = _get(record, "product")
    raw_section = _get(record, "section")
    raw_subsection = _get(record, "subsection")

    product = str(raw_product).strip() if raw_product is not None and str(raw_product).strip() else None
    section = str(raw_section).strip() if raw_section is not None and str(raw_section).strip() else None
    subsection = (
        str(raw_subsection).strip()
        if raw_subsection is not None and str(raw_subsection).strip()
        else None
    )

    l1 = product if product is not None else (hp[0] if hp else None)
    l2 = section if section is not None else (hp[1] if len(hp) >= 2 else None)

    if l1 is not None and l2 is not None and len(hp) >= 2 and hp[0] == l1 and hp[1] == l2:
        subpath = tuple(hp[2:])
    elif l2 is not None and len(hp) >= 1 and hp[0] == l2:
        subpath = tuple(hp[1:])
    elif l1 is not None and len(hp) >= 1 and hp[0] == l1:
        subpath = tuple(hp[1:])
    else:
        subpath = tuple(hp)

    if not subpath and subsection is not None:
        subpath = (subsection,)

    return l1, l2, subpath


def _strip_heading_prefix(text: str, record: Any) -> str:
    """Remove normalizer's `heading_path: ` prefix when falling back to record.content."""
    hp = _heading_path_list(record)
    if hp:
        prefix = f"{' > '.join(hp)}: "
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def _unprefixed_prose_text(record: Any) -> str:
    record_meta = _serialize(_get(record, "metadata", {})) or {}
    original_text = record_meta.get("original_text")
    if isinstance(original_text, str) and original_text.strip():
        return original_text.strip()
    return _strip_heading_prefix(_raw_record_content(record), record)


def _format_compact_table_row(record: Any) -> str:
    headers = _serialize(_get(record, "table_headers")) or []
    values = _serialize(_get(record, "table_values")) or []

    if values:
        pairs: list[str] = []
        for idx, value in enumerate(values):
            value_str = str(value).strip()
            if not value_str:
                continue
            header = (
                str(headers[idx]).strip()
                if idx < len(headers) and str(headers[idx]).strip()
                else f"Column {idx + 1}"
            )
            pairs.append(f"{header}: {value_str}")
        if pairs:
            return " | ".join(pairs)

    return _unprefixed_prose_text(record)


def _record_body_text(record: Any) -> str:
    if _is_table_row(record):
        return _format_compact_table_row(record)
    return _unprefixed_prose_text(record)


def _record_metadata(record: Any) -> dict[str, Any]:
    l1, l2, subpath = _effective_hierarchy(record)
    return {
        "product": l1,
        "section": l2,
        "subsection": subpath[-1] if subpath else None,
        "heading_path": [part for part in (l1, l2, *subpath) if part],
        "content_type": _content_type(record),
        "source_document": _get(record, "source_document"),
        "source_location": _serialize(_get(record, "source_location")),
    }


def _record_payload(record: Any) -> dict[str, Any]:
    return {
        "record_id": _get(record, "record_id"),
        "content": _raw_record_content(record),
        "content_type": _content_type(record),
        "table_headers": _serialize(_get(record, "table_headers")),
        "table_values": _serialize(_get(record, "table_values")),
        "metadata": _serialize(_get(record, "metadata", {})) or {},
    }


def _l2_bucket_key(record: Any) -> tuple[Any, ...]:
    l1, l2, _ = _effective_hierarchy(record)
    return (
        _get(record, "source_document"),
        l1,
        l2,
    )


def _table_key(record: Any) -> tuple[Any, ...]:
    location = _location_key(record)
    _, _, subpath = _effective_hierarchy(record)
    return (
        _get(record, "source_document"),
        subpath,
        location[1],
    )


def _common_subpath(records: Sequence[Any]) -> tuple[str, ...]:
    subpaths = [_effective_hierarchy(record)[2] for record in records]
    first = subpaths[0]
    if all(subpath == first for subpath in subpaths):
        return first
    # Find longest common prefix across subpaths (e.g. shared L3 across split L4s).
    prefix: list[str] = []
    for parts in zip(*subpaths):
        if len(set(parts)) == 1:
            prefix.append(parts[0])
        else:
            break
    return tuple(prefix)


def _render_chunk_text(records: Sequence[Any]) -> str:
    """
    Render a chunk with a single hierarchy breadcrumb at the top, inline subheadings
    only when transitioning between sibling L3/L4 subtrees, and compact body/table lines.
    """
    l1, l2, _ = _effective_hierarchy(records[0])
    common_sub = _common_subpath(records)
    header_parts = [part for part in (l1, l2, *common_sub) if part]
    lines: list[str] = [" > ".join(header_parts)] if header_parts else []

    rendered_subpath = common_sub
    for record in records:
        body = _record_body_text(record)
        if not body:
            continue

        _, _, subpath = _effective_hierarchy(record)
        if subpath != rendered_subpath:
            if len(subpath) > len(common_sub):
                # Emit only the relative subheading labels below the chunk breadcrumb.
                rel = subpath[len(common_sub):]
                if (
                    len(rendered_subpath) > len(common_sub)
                    and len(rel) >= 2
                    and rendered_subpath[len(common_sub)] == rel[0]
                ):
                    label = " > ".join(rel[1:])
                else:
                    label = " > ".join(rel)
                if label:
                    if lines:
                        lines.append("")
                    lines.append(label)
            rendered_subpath = subpath

        ctype = _content_type(record)
        if _is_table_row(record) or ctype.endswith("list_item"):
            if body.startswith(("- ", "• ")):
                lines.append(body)
            else:
                lines.append(f"- {body}")
        else:
            lines.append(body)

    return "\n".join(lines).strip()


def _chunk_id(records: Sequence[Any]) -> str:
    """
    Generate deterministic IDs from source locations, hierarchies, and rendered body text
    without relying on random record UUIDs.
    """
    identity = []

    for record in records:
        l1, l2, subpath = _effective_hierarchy(record)
        identity.append({
            "source_document": _get(record, "source_document"),
            "source_location": _serialize(_get(record, "source_location")),
            "hierarchy": [l1, l2, *subpath],
            "body": _record_body_text(record),
        })

    raw = repr(identity).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:16]

    return f"docx_{digest}"


def _build_chunk(records: Sequence[Any], token_count: int) -> KBChunk:
    text = _render_chunk_text(records)
    first = records[0]
    l1, l2, _ = _effective_hierarchy(first)
    common_sub = _common_subpath(records)

    unique_subpaths: list[str] = []
    unique_heading_paths: list[list[str]] = []
    content_types: set[str] = set()
    for record in records:
        r_l1, r_l2, r_sub = _effective_hierarchy(record)
        if r_sub:
            sub_str = " > ".join(r_sub)
            if sub_str not in unique_subpaths:
                unique_subpaths.append(sub_str)
        hp = [part for part in (r_l1, r_l2, *r_sub) if part]
        if hp and hp not in unique_heading_paths:
            unique_heading_paths.append(hp)
        content_types.add(_content_type(record))

    if len(content_types) == 1:
        chunk_content_type = next(iter(content_types))
    elif "table_row" in content_types:
        chunk_content_type = "table_row"
    elif content_types <= {"paragraph", "list_item"}:
        chunk_content_type = "mixed"
    else:
        chunk_content_type = _content_type(first)

    metadata = _record_metadata(first)
    metadata.update({
        "product": l1,
        "section": l2,
        "subsection": common_sub[-1] if common_sub else None,
        "subsections": unique_subpaths,
        "heading_path": [part for part in (l1, l2, *common_sub) if part],
        "heading_paths": unique_heading_paths,
        "content_type": chunk_content_type,
        "record_count": len(records),
        "token_count": token_count,
        "source_locations": [
            _serialize(_get(record, "source_location"))
            for record in records
        ],
        "oversized": False,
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


def _validate_atomic_record(
    record: Any,
    max_tokens: int,
    counter: Callable[[str], int],
) -> int:
    rendered = _render_chunk_text([record])
    tokens = counter(rendered)
    if tokens > max_tokens:
        l1, l2, subpath = _effective_hierarchy(record)
        loc = _serialize(_get(record, "source_location"))
        preview = _record_body_text(record)[:120]
        raise ValueError(
            f"Atomic DOCX record exceeds max_tokens ({tokens} > {max_tokens}): "
            f"source_document={_get(record, 'source_document')!r}, "
            f"product={l1!r}, section={l2!r}, subpath={list(subpath)!r}, "
            f"location={loc!r}, preview={preview!r}"
        )
    return tokens


def _is_lead_in_paragraph(record: Any, next_record: Any | None) -> bool:
    """
    Detect Q&A questions, colon lead-ins, or short sub-labels that should stay
    attached to the following answer/list record when splitting oversized sections.
    """
    if next_record is None or _is_table_row(record) or _is_table_row(next_record):
        return False
    if _content_type(record) != "paragraph":
        return False

    text = _unprefixed_prose_text(record)
    if not text:
        return False

    if text.endswith((":", "?")):
        return True

    # Short standalone label (no sentence-ending period) followed by answer or list items.
    if len(text) <= 80 and not text.endswith((".", "!")):
        return True

    return False


def _group_atomic_prose_blocks(
    records: Sequence[Any],
    max_tokens: int,
    counter: Callable[[str], int],
) -> list[list[Any]]:
    """
    Group lead-in paragraphs (Q&A questions, colon intros, short labels) with their
    immediately following answer/item so splits do not sever questions from answers.
    """
    blocks: list[list[Any]] = []
    i = 0
    n = len(records)
    while i < n:
        rec = records[i]
        next_rec = records[i + 1] if i + 1 < n else None
        if _is_lead_in_paragraph(rec, next_rec):
            assert next_rec is not None
            pair = [rec, next_rec]
            j = i + 2
            # For colon lead-ins, try attaching at least the first answer/list sequence
            # if it stays small, otherwise keep the lead-in with its first item.
            if _unprefixed_prose_text(rec).endswith(":"):
                while j < n and _content_type(records[j]) == "list_item":
                    candidate = pair + [records[j]]
                    if counter(_render_chunk_text(candidate)) <= max_tokens:
                        pair = candidate
                        j += 1
                    else:
                        break
            if counter(_render_chunk_text(pair)) <= max_tokens:
                blocks.append(pair)
                i = j
                continue
        blocks.append([rec])
        i += 1
    return blocks


def _split_records_by_token_budget(
    records: Sequence[Any],
    max_tokens: int,
    counter: Callable[[str], int],
    *,
    is_table: bool,
) -> list[list[Any]]:
    """Split a record sequence at logical block / row boundaries under max_tokens."""
    if is_table:
        blocks = [[record] for record in records]
    else:
        blocks = _group_atomic_prose_blocks(records, max_tokens, counter)

    packed: list[list[Any]] = []
    current: list[Any] = []
    for block in blocks:
        if not current:
            current = list(block)
            continue
        candidate = current + block
        if counter(_render_chunk_text(candidate)) <= max_tokens:
            current = candidate
        else:
            packed.append(current)
            current = list(block)
    if current:
        packed.append(current)
    return packed


def _split_oversized_unit(
    unit_records: Sequence[Any],
    max_tokens: int,
    soft_target_tokens: int,
    counter: Callable[[str], int],
    *,
    is_table: bool,
    leading_intro: list[Any] | None = None,
) -> list[list[Any]]:
    """
    Split an oversized L3 subtree or flat L2 section at L4 boundaries first,
    then at logical record/table-row boundaries, preserving breadcrumbs on each chunk.
    """
    if is_table:
        return _split_records_by_token_budget(unit_records, max_tokens, counter, is_table=True)

    # Check if unit has L4/nested subdivisions below L3.
    subgroups: list[list[Any]] = []
    cur_group: list[Any] = []
    cur_sub: tuple[str, ...] | None = None
    for record in unit_records:
        _, _, sub = _effective_hierarchy(record)
        if cur_group and sub != cur_sub:
            subgroups.append(cur_group)
            cur_group = [record]
        else:
            cur_group.append(record)
        cur_sub = sub
    if cur_group:
        subgroups.append(cur_group)

    if len(subgroups) <= 1:
        combined = (leading_intro or []) + list(unit_records)
        return _split_records_by_token_budget(combined, max_tokens, counter, is_table=False)

    # If the first subgroup is an L3 intro (depth 1 in subpath) followed by L4s (depth >= 2),
    # pin the L3 intro to the first L4 subgroup so it never becomes a dangling chunk.
    units: list[list[Any]] = []
    pending_prefix: list[Any] = list(leading_intro or [])
    for idx, sg in enumerate(subgroups):
        _, _, sub = _effective_hierarchy(sg[0])
        has_following_deeper = (
            idx + 1 < len(subgroups)
            and len(_effective_hierarchy(subgroups[idx + 1][0])[2]) > len(sub)
        )
        if has_following_deeper and len(sub) == 1:
            pending_prefix.extend(sg)
            continue
        if pending_prefix:
            units.append(pending_prefix + sg)
            pending_prefix = []
        else:
            units.append(sg)
    if pending_prefix:
        if units:
            units[-1].extend(pending_prefix)
        else:
            units.append(pending_prefix)

    chunks_records: list[list[Any]] = []
    current: list[Any] = []
    for sub_recs in units:
        if counter(_render_chunk_text(sub_recs)) > max_tokens:
            if current:
                chunks_records.append(current)
                current = []
            chunks_records.extend(
                _split_records_by_token_budget(sub_recs, max_tokens, counter, is_table=False)
            )
            continue

        if not current:
            current = list(sub_recs)
        else:
            candidate = current + sub_recs
            if counter(_render_chunk_text(candidate)) <= soft_target_tokens:
                current = candidate
            else:
                chunks_records.append(current)
                current = list(sub_recs)

    if current:
        chunks_records.append(current)

    return chunks_records


def _partition_l2_units(l2_records: Sequence[Any]) -> list[dict[str, Any]]:
    """
    Partition an L2 bucket into ordered structural units:
    - direct L2 prose blocks (`subpath == ()`)
    - L3 subtrees (`subpath[0]`)
    - table blocks (`table_row`, keyed by `(subpath, table_index)`)
    """
    units: list[dict[str, Any]] = []
    current_records: list[Any] = []
    current_kind: str | None = None
    current_key: Any = None

    def flush_unit() -> None:
        nonlocal current_records, current_kind, current_key
        if current_records:
            units.append({
                "kind": current_kind,
                "records": current_records,
            })
            current_records = []
            current_kind = None
            current_key = None

    for record in l2_records:
        _, _, subpath = _effective_hierarchy(record)
        is_table = _is_table_row(record)
        if is_table:
            kind = "table"
            key = ("table", _table_key(record))
        elif subpath:
            kind = "l3"
            key = ("l3", subpath[0])
        else:
            kind = "l2_prose"
            key = ("l2_prose",)

        if current_records and (kind != current_kind or key != current_key):
            flush_unit()

        current_kind = kind
        current_key = key
        current_records.append(record)

    flush_unit()

    # Mark direct L2 prose units that immediately precede an L3/table unit as intros
    # so they stay attached to their child content rather than dangling.
    for idx, unit in enumerate(units):
        unit["is_intro"] = (
            unit["kind"] == "l2_prose"
            and idx + 1 < len(units)
            and units[idx + 1]["kind"] in ("l3", "table")
        )

    return units


def _pack_l2_bucket(
    l2_records: Sequence[Any],
    soft_target_tokens: int,
    max_tokens: int,
    counter: Callable[[str], int],
) -> list[list[Any]]:
    """Pack structural units within one L2 bucket into token-bounded chunks."""
    units = _partition_l2_units(l2_records)
    packed_groups: list[list[Any]] = []
    current_records: list[Any] = []
    current_is_table = False
    current_is_unattached_intro = False
    pending_intro: list[Any] | None = None

    def flush_current() -> None:
        nonlocal current_records, current_is_table, current_is_unattached_intro
        if current_records:
            packed_groups.append(current_records)
            current_records = []
            current_is_table = False
            current_is_unattached_intro = False

    for unit in units:
        u_recs: list[Any] = unit["records"]
        u_is_table = unit["kind"] == "table"
        u_is_intro = unit["is_intro"]

        if u_is_intro and not current_records and not u_is_table:
            pending_intro = list(u_recs)
            continue

        if pending_intro is not None:
            combined_intro = pending_intro + u_recs
            if counter(_render_chunk_text(combined_intro)) <= max_tokens:
                u_recs = combined_intro
                pending_intro = None
            elif counter(_render_chunk_text(u_recs)) > max_tokens:
                # Oversized unit with intro: attach intro to the first split chunk when possible.
                split_groups = _split_oversized_unit(
                    u_recs,
                    max_tokens,
                    soft_target_tokens,
                    counter,
                    is_table=u_is_table,
                    leading_intro=pending_intro if not u_is_table else None,
                )
                if u_is_table:
                    if split_groups and counter(_render_chunk_text(pending_intro + split_groups[0])) <= max_tokens:
                        split_groups[0] = pending_intro + split_groups[0]
                    else:
                        packed_groups.append(pending_intro)
                packed_groups.extend(split_groups)
                pending_intro = None
                continue
            else:
                packed_groups.append(pending_intro)
                pending_intro = None

        current_table_rec = next((r for r in current_records if _is_table_row(r)), None)
        unit_table_rec = next((r for r in u_recs if _is_table_row(r)), None)
        table_changed = (
            u_is_table
            and current_is_table
            and current_table_rec is not None
            and unit_table_rec is not None
            and _table_key(unit_table_rec) != _table_key(current_table_rec)
        )
        if current_records and (u_is_table != current_is_table or table_changed):
            if not (current_is_unattached_intro and not u_is_table):
                flush_current()

        unit_tokens = counter(_render_chunk_text(u_recs))
        if unit_tokens > max_tokens:
            flush_current()
            packed_groups.extend(
                _split_oversized_unit(
                    u_recs,
                    max_tokens,
                    soft_target_tokens,
                    counter,
                    is_table=u_is_table,
                )
            )
            continue

        if not current_records:
            current_records = list(u_recs)
            current_is_table = u_is_table
            current_is_unattached_intro = u_is_intro
            continue

        candidate = current_records + u_recs
        candidate_tokens = counter(_render_chunk_text(candidate))
        limit = max_tokens if current_is_unattached_intro else soft_target_tokens

        if candidate_tokens <= limit:
            current_records = candidate
            current_is_unattached_intro = False
        else:
            flush_current()
            current_records = list(u_recs)
            current_is_table = u_is_table
            current_is_unattached_intro = u_is_intro

    if pending_intro is not None:
        if current_records:
            packed_groups.append(pending_intro)
        else:
            current_records = pending_intro

    flush_current()
    return packed_groups


def chunk_docx_records(
    records: Sequence[Any],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
    *,
    soft_target_tokens: int = DEFAULT_SOFT_TOKENS,
) -> list[KBChunk]:
    """
    Convert normalized DOCX KnowledgeRecords into hierarchy-aware retrieval chunks.

    Rules:
    - Never cross L1 product or L2 section boundaries.
    - Merge small sibling L3 subtrees within the same L2 up to soft_target_tokens.
    - Enforce hard max_tokens using the E5 WordPiece tokenizer (`passage: ` prefix).
    - Attach L2/L3 intro paragraphs to child content; keep Q&A lead-ins with answers.
    - Render the relevant hierarchy breadcrumb once per chunk and compact table rows.
    - Fail explicitly if an individual atomic record exceeds max_tokens.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if soft_target_tokens <= 0:
        raise ValueError("soft_target_tokens must be greater than zero")

    effective_soft = min(soft_target_tokens, max_tokens)
    counter = token_counter or count_e5_tokens

    # Filter empty records and validate every atomic record upfront.
    non_empty_records: list[Any] = []
    for record in records:
        if not _record_body_text(record):
            continue
        _validate_atomic_record(record, max_tokens, counter)
        non_empty_records.append(record)

    if not non_empty_records:
        return []

    # Partition strictly into contiguous (source_document, L1, L2) buckets.
    l2_buckets: list[list[Any]] = []
    current_bucket: list[Any] = []
    current_key: tuple[Any, ...] | None = None

    for record in non_empty_records:
        key = _l2_bucket_key(record)
        if current_bucket and key != current_key:
            l2_buckets.append(current_bucket)
            current_bucket = [record]
        else:
            current_bucket.append(record)
        current_key = key

    if current_bucket:
        l2_buckets.append(current_bucket)

    chunks: list[KBChunk] = []
    for bucket in l2_buckets:
        record_groups = _pack_l2_bucket(
            bucket,
            soft_target_tokens=effective_soft,
            max_tokens=max_tokens,
            counter=counter,
        )
        for group in record_groups:
            token_count = counter(_render_chunk_text(group))
            if token_count > max_tokens:
                raise ValueError(
                    f"Generated chunk exceeded max_tokens ({token_count} > {max_tokens})"
                )
            chunks.append(_build_chunk(group, token_count=token_count))

    return chunks


def chunk_normalization_result(
    result: Any,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
    *,
    soft_target_tokens: int = DEFAULT_SOFT_TOKENS,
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
        soft_target_tokens=soft_target_tokens,
    )
