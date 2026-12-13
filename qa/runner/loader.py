from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import ValidationError

from qa.runner.models import QARecord

Record = TypeVar("Record", bound=QARecord)


def load_yaml(path: Path, schema: type[Record]) -> Record:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return schema.model_validate(data)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as error:
        raise ValueError(f"{path}: {error}") from error
