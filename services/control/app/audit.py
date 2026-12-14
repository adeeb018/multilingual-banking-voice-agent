"""Writing audit records to the append-only `audit_log` table.

The table and its no-update, no-delete trigger live in `services/bank/db/schema.sql`.
"""

import re
from typing import Any, Protocol

from contracts import AuditRecord

_LONG_DIGITS = re.compile(r"\d{5,}")
MAX_VALUE_LENGTH = 64


class AuditUnavailable(Exception):
    """The record was not written."""


class AuditSink(Protocol):
    def write(self, record: AuditRecord) -> None: ...


def mask_digits(text: str) -> str:
    """Keep only the last four of any run of five or more digits."""
    return _LONG_DIGITS.sub(lambda m: "X" * (len(m.group()) - 4) + m.group()[-4:], text)


def mask_parameters(arguments: dict[str, Any]) -> dict[str, str]:
    return {str(key): mask_digits(str(value)[:MAX_VALUE_LENGTH]) for key, value in arguments.items()}


def scrub(record: AuditRecord) -> AuditRecord:
    """A last line of defence for records written by other layers."""
    return record.model_copy(update={
        "masked_transcript": mask_digits(record.masked_transcript),
        "masked_parameters": {k: mask_digits(v) for k, v in record.masked_parameters.items()},
    })


class MemoryAuditSink:
    """For tests, and for running without PostgreSQL when explicitly asked to."""

    def __init__(self) -> None:
        self.records: list[AuditRecord] = []
        self.available = True

    def write(self, record: AuditRecord) -> None:
        if not self.available:
            raise AuditUnavailable("simulated outage")
        self.records.append(record)


class PostgresAuditSink:
    _COLUMNS = tuple(AuditRecord.model_fields)

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._sql = (
            f"INSERT INTO audit_log ({', '.join(self._COLUMNS)})"
            f" VALUES ({', '.join(['%s'] * len(self._COLUMNS))})"
        )

    def write(self, record: AuditRecord) -> None:
        import psycopg
        from psycopg.types.json import Jsonb

        values = record.model_dump()
        values["masked_parameters"] = Jsonb(values["masked_parameters"])
        try:
            with psycopg.connect(self._database_url, connect_timeout=3) as conn:
                conn.execute(self._sql, [values[c] for c in self._COLUMNS])
        except psycopg.Error as exc:
            raise AuditUnavailable(type(exc).__name__) from exc
