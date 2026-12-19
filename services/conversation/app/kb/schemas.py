
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------
# Enums
# ---------------------------------------------------------

class ContentType(str, Enum):
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE_ROW = "table_row"


# ---------------------------------------------------------
# Source location
# ---------------------------------------------------------

class SourceLocation(BaseModel):
    """
    Identifies where a normalized record originated.

    Indices are zero-based.
    """

    model_config = ConfigDict(extra="forbid")

    block_index: int | None = None
    table_index: int | None = None
    row_index: int | None = None


# ---------------------------------------------------------
# Normalized knowledge record
# ---------------------------------------------------------

class KnowledgeRecord(BaseModel):
    """
    A single normalized knowledge unit.

    A record can originate from:
    - A paragraph
    - A list item
    - A table row
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    # Unique identifier
    record_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    # Product and hierarchy context
    product: str | None = None

    section: str | None = None

    subsection: str | None = None

    # Complete hierarchy, including product and nested headings
    heading_path: list[str] = Field(
        default_factory=list
    )

    # Record type
    content_type: ContentType

    # Human-readable content suitable for retrieval
    content: str = Field(
        min_length=1
    )

    # Table-specific information
    table_headers: list[str] = Field(
        default_factory=list
    )

    table_values: list[str] = Field(
        default_factory=list
    )

    # Source information
    source_document: str

    source_location: SourceLocation = Field(
        default_factory=SourceLocation
    )

    # Additional information that may be useful later
    metadata: dict[str, Any] = Field(
        default_factory=dict
    )


# ---------------------------------------------------------
# Normalization result
# ---------------------------------------------------------

class NormalizationResult(BaseModel):
    """
    Output produced after normalizing one source document.
    """

    model_config = ConfigDict(extra="forbid")

    source_document: str

    total_records: int = 0

    records: list[KnowledgeRecord] = Field(
        default_factory=list
    )
