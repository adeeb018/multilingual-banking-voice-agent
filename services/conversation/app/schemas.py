"""Pydantic event models used by the Section A/B conversation protocol."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class UserTranscriptEvent(BaseModel):
    """Transcript event received from Section A."""

    model_config = ConfigDict(extra="forbid")

    event: str
    call_session_id: Annotated[str, Field(min_length=1)]
    turn_id: Annotated[str, Field(min_length=1)]
    transcript: str
    stt_confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    detected_language: Annotated[str, Field(min_length=1)]
    barge_in: bool


class AgentResponseEvent(BaseModel):
    """Response event sent back to Section A."""

    model_config = ConfigDict(extra="forbid")

    event: str
    call_session_id: Annotated[str, Field(min_length=1)]
    turn_id: Annotated[str, Field(min_length=1)]
    spoken_response: str
    response_language: Annotated[str, Field(min_length=1)]
    decision: str
    response_type: str
