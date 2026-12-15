
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class KBChunk(BaseModel):
    """Common chunk representation for KB ingestion."""

    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    payload: Any = None

    @field_validator("id", "text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Value cannot be empty")
        return value
