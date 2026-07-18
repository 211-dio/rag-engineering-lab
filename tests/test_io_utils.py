import json
from pathlib import Path

import pytest

from app.exceptions import (
    InputFileError,
    InputValidationError,
)
from app.io_utils import load_questions, save_results
from app.schemas import (
    GenerationResult,
    RunStatus,
    TokenUsage,
)

def test_load_valid_questions(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "questions.json"

    input_file.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "什么是RAG？",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    questions = load_questions(input_file)

    assert len(questions) == 1
    assert questions[0].id == "q001"

def test_missing_input_file_raises_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(InputFileError):
        load_questions(
            tmp_path / "missing.json"
        )

def test_invalid_json_raises_error(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "invalid.json"

    input_file.write_text(
        "{invalid-json",
        encoding="utf-8",
    )

    with pytest.raises(InputFileError):
        load_questions(input_file)

def test_non_list_root_is_rejected(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "questions.json"

    input_file.write_text(
        '{"id": "q001", "question": "test"}',
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError):
        load_questions(input_file)

def test_invalid_question_is_rejected(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "questions.json"

    input_file.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError):
        load_questions(input_file)

def test_empty_questions_are_rejected(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "questions.json"

    input_file.write_text(
        "[]",
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError):
        load_questions(input_file)

def test_save_results(
    tmp_path: Path,
) -> None:
    output_file = (
        tmp_path
        / "results"
        / "output.json"
    )

    result = GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        answer="RAG是检索增强生成。",
        status=RunStatus.SUCCESS,
        model="mock-model",
        latency_ms=10,
        attempts=1,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
        finish_reason="stop",
    )

    save_results(
        path=output_file,
        results=[result],
    )

    assert output_file.exists()

    payload = json.loads(
        output_file.read_text(
            encoding="utf-8"
        )
    )

    assert len(payload) == 1
    assert payload[0]["status"] == "success"
    assert payload[0]["usage"]["total_tokens"] == 30