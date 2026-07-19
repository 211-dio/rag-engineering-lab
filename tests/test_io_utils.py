import json
from pathlib import Path

import pytest

from app.exceptions import (
    InputFileError,
    InputValidationError,
)
from app.io_utils import (
    load_questions,
    save_batch_output,
)
from app.schemas import (
    BatchOutput,
    Difficulty,
    EvaluationSummary,
    GenerationResult,
    QuestionAnalysis,
    RunStatus,
    TokenUsage,
)

def create_success_result() -> GenerationResult:
    """Create one valid successful result."""

    return GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        status=RunStatus.SUCCESS,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer=(
            '{"topic":"RAG",'
            '"difficulty":"beginner",'
            '"keywords":["检索","生成"],'
            '"answer":"RAG是检索增强生成。"}'
        ),
        parsed_answer=QuestionAnalysis(
            topic="RAG",
            difficulty=Difficulty.BEGINNER,
            keywords=[
                "检索",
                "生成",
            ],
            answer="RAG是检索增强生成。",
        ),
        network_attempts=1,
        repair_attempts=0,
        latency_ms=100.0,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
        finish_reason="stop",
        error_type=None,
        error=None,
    )

def create_summary() -> EvaluationSummary:
    """Create one valid evaluation summary."""

    return EvaluationSummary(
        total=1,
        success=1,
        failed=0,
        json_parse_success=1,
        schema_success=1,
        repair_used=0,
        repair_success=0,
        success_rate=1.0,
        json_parse_success_rate=1.0,
        schema_success_rate=1.0,
        repair_success_rate=0.0,
        average_latency_ms=100.0,
        average_total_tokens=30.0,
        total_tokens=30,
    )

def test_load_questions(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "什么是RAG？",
                },
                {
                    "id": "q002",
                    "question": "什么是Agent？",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    questions = load_questions(input_path)

    assert len(questions) == 2
    assert questions[0].id == "q001"
    assert questions[0].question == "什么是RAG？"
    assert questions[1].id == "q002"

def test_load_questions_preserves_chinese(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        """
        [
          {
            "id": "q001",
            "question": "请解释检索增强生成。"
          }
        ]
        """,
        encoding="utf-8",
    )

    questions = load_questions(input_path)

    assert (
        questions[0].question
        == "请解释检索增强生成。"
    )

def test_missing_input_file_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "missing.json"

    with pytest.raises(InputFileError):
        load_questions(input_path)

def test_invalid_json_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "invalid.json"

    input_path.write_text(
        '{"id":',
        encoding="utf-8",
    )

    with pytest.raises(
        InputValidationError
    ):
        load_questions(input_path)

def test_json_root_must_be_list(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        json.dumps(
            {
                "id": "q001",
                "question": "什么是RAG？",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        InputValidationError
    ):
        load_questions(input_path)

def test_empty_question_list_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        "[]",
        encoding="utf-8",
    )

    with pytest.raises(
        InputValidationError
    ):
        load_questions(input_path)

def test_invalid_question_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        InputValidationError
    ):
        load_questions(input_path)

def test_duplicate_question_ids_are_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "questions.json"

    input_path.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "question": "问题一",
                },
                {
                    "id": "q001",
                    "question": "问题二",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        InputValidationError
    ):
        load_questions(input_path)

def test_save_batch_output(
    tmp_path: Path,
) -> None:
    output_path = (
        tmp_path
        / "nested"
        / "result.json"
    )

    output = BatchOutput(
        generated_at=(
            "2026-07-19T10:00:00+08:00"
        ),
        provider="mock",
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        summary=create_summary(),
        results=[
            create_success_result(),
        ],
    )

    save_batch_output(
        path=output_path,
        output=output,
    )

    assert output_path.exists()

    payload = json.loads(
        output_path.read_text(
            encoding="utf-8"
        )
    )

    assert payload["provider"] == "mock"
    assert payload["model"] == "mock-model"
    assert (
        payload["prompt_name"]
        == "question_analysis"
    )

    assert payload["summary"]["total"] == 1
    assert payload["summary"]["success"] == 1

    assert len(payload["results"]) == 1

    result = payload["results"][0]

    assert result["question_id"] == "q001"
    assert result["status"] == "success"

    assert (
        result["parsed_answer"]["topic"]
        == "RAG"
    )

    assert (
        result["parsed_answer"]["answer"]
        == "RAG是检索增强生成。"
    )

    assert result["network_attempts"] == 1
    assert result["repair_attempts"] == 0
    assert result["usage"]["total_tokens"] == 30

def test_save_batch_output_writes_utf8_chinese(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "result.json"

    output = BatchOutput(
        generated_at=(
            "2026-07-19T10:00:00+08:00"
        ),
        provider="mock",
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        summary=create_summary(),
        results=[
            create_success_result(),
        ],
    )

    save_batch_output(
        path=output_path,
        output=output,
    )

    content = output_path.read_text(
        encoding="utf-8"
    )

    assert "什么是RAG？" in content
    assert "RAG是检索增强生成。" in content