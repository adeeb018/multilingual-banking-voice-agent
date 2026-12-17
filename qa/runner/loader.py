import json
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from qa.runner.models import QARecord

Record = TypeVar("Record", bound=QARecord)


def load_json(path: Path, schema: type[Record]) -> Record:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return schema.model_validate(data)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as error:
        raise ValueError(f"{path}: {error}") from error
