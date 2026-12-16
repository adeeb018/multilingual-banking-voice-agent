import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, TypeAlias

import psycopg
from fastapi import Depends, HTTPException
from psycopg.rows import DictRow, dict_row


@contextmanager
def bank_connection(*, writable: bool = False) -> Iterator[psycopg.Connection[DictRow]]:
    database_url = os.environ.get("BANK_DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="bank_unavailable")
    with psycopg.connect(database_url, row_factory=dict_row, connect_timeout=5) as conn:
        conn.read_only = not writable
        yield conn


def connect_bank() -> Iterator[psycopg.Connection[DictRow]]:
    with bank_connection() as conn:
        yield conn


BankConnection: TypeAlias = Annotated[psycopg.Connection[DictRow], Depends(connect_bank)]
