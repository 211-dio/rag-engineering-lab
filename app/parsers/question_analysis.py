import json
from typing import Any

from pydantic import ValidationError

from app.exceptions import (
    EmptyModelOutputError,
    JsonParseError,
    SchemaValidationError,
)
from app.schemas import QuestionAnalysis

def strip_json_fence(content: str) -> str:
    """Remove one outer Markdown code fence."""

    text = content.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].lstrip()

        if text.endswith("```"):
            text = text[:-3].rstrip()

        return text

    if text.startswith("```"):
        text = text[3:].lstrip()

        if text.endswith("```"):
            text = text[:-3].rstrip()

        return text

    return text

def parse_json_object(
    content: str,
) -> dict[str, Any]:
    """Parse model content as one JSON object."""

    cleaned = strip_json_fence(content)

    if not cleaned:
        raise EmptyModelOutputError(
            "Model returned empty content"
        )

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JsonParseError(
            "Model response is not valid JSON: "
            f"{exc.msg} at line {exc.lineno}, "
            f"column {exc.colno}"
        ) from exc

    if not isinstance(payload, dict):
        raise JsonParseError(
            "Model response must be a JSON object"
        )

    return payload

def parse_question_analysis(
    content: str,
) -> QuestionAnalysis:
    """Parse and validate question analysis."""

    payload = parse_json_object(content)

    try:
        return QuestionAnalysis.model_validate(
            payload
        )
    except ValidationError as exc:
        raise SchemaValidationError(
            "Model response does not match schema: "
            f"{exc}"
        ) from exc