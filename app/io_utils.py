import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.exceptions import (
    InputFileError,
    InputValidationError,
    ResultWriteError,
)
from app.schemas import (
    BatchOutput,
    Question,
)

def load_questions(
    path: Path,
) -> list[Question]:
    """Load and validate questions from JSON."""

    try:
        text = path.read_text(
            encoding="utf-8"
        )
    except OSError as exc:
        raise InputFileError(
            f"Unable to read input file: {path}"
        ) from exc

    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(
            f"Input file is not valid JSON: {exc}"
        ) from exc

    if not isinstance(payload, list):
        raise InputValidationError(
            "Input JSON root must be a list"
        )

    try:
        questions = [
            Question.model_validate(item)
            for item in payload
        ]
    except ValidationError as exc:
        raise InputValidationError(
            f"Question validation failed: {exc}"
        ) from exc

    if not questions:
        raise InputValidationError(
            "Input question list must not be empty"
        )

    ids = [
        question.id
        for question in questions
    ]

    if len(ids) != len(set(ids)):
        raise InputValidationError(
            "Question IDs must be unique"
        )

    return questions

def save_batch_output(
    path: Path,
    output: BatchOutput,
) -> None:
    """Save batch output as UTF-8 JSON."""

    try:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            output.model_dump_json(
                indent=2,
            ),
            encoding="utf-8",
        )

    except OSError as exc:
        raise ResultWriteError(
            f"Unable to write result file: {path}"
        ) from exc