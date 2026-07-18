import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.exceptions import (
    InputFileError,
    InputValidationError,
    ResultWriteError,
)
from app.schemas import GenerationResult, Question

def load_questions(
    path: Path,
) -> list[Question]:
    """Load and validate questions from JSON."""

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            raw_data: Any = json.load(file)

    except FileNotFoundError as exc:
        raise InputFileError(
            f"Input file does not exist: {path}"
        ) from exc

    except PermissionError as exc:
        raise InputFileError(
            f"Permission denied while reading: {path}"
        ) from exc

    except json.JSONDecodeError as exc:
        raise InputFileError(
            f"Input file contains invalid JSON: {path}"
        ) from exc

    except OSError as exc:
        raise InputFileError(
            f"Unable to read input file: {path}"
        ) from exc

    if not isinstance(raw_data, list):
        raise InputValidationError(
            "The root value of input JSON must be a list"
        )

    if not raw_data:
        raise InputValidationError(
            "The input question list must not be empty"
        )

    questions: list[Question] = []

    for index, item in enumerate(raw_data):
        try:
            question = Question.model_validate(item)

        except ValidationError as exc:
            raise InputValidationError(
                f"Invalid question at index {index}"
            ) from exc

        questions.append(question)

    return questions

def save_results(
    path: Path,
    results: list[GenerationResult],
) -> None:
    """Serialize and save generation results."""

    payload = [
        result.model_dump(mode="json")
        for result in results
    ]

    try:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=2,
            )

    except (OSError, TypeError) as exc:
        raise ResultWriteError(
            f"Unable to save results to: {path}"
        ) from exc