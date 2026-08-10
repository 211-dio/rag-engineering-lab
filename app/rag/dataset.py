from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.exceptions import (
    InputFileError,
    InputValidationError,
)
from app.rag.eval_models import RAGEvalCase

def load_eval_cases(
    path: Path,
) -> list[RAGEvalCase]:
    """从 JSON 文件读取并校验 RAG 评测样例。"""

    try:
        content = path.read_text(
            encoding="utf-8",
        )
    except OSError as exc:
        raise InputFileError(
            f"Unable to read RAG evaluation file: {path}"
        ) from exc

    try:
        payload: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise InputValidationError(
            (
                "RAG evaluation file is not valid JSON: "
                f"{exc}"
            )
        ) from exc

    if not isinstance(payload, list):
        raise InputValidationError(
            "RAG evaluation JSON root must be a list"
        )

    try:
        cases = [
            RAGEvalCase.model_validate(item)
            for item in payload
        ]
    except ValidationError as exc:
        raise InputValidationError(
            f"RAG evaluation case validation failed: {exc}"
        ) from exc

    if not cases:
        raise InputValidationError(
            "RAG evaluation case list must not be empty"
        )

    case_ids = [case.case_id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise InputValidationError(
            "RAG evaluation case IDs must be unique"
        )

    return cases