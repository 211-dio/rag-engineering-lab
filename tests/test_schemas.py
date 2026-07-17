import pytest
from pydantic import ValidationError

from app.schemas import (
    BatchSummary,
    GenerationResult,
    Question,
    RunStatus,
)

def test_valid_question() -> None:
    question = Question(
        id="q001",
        question="什么是RAG？",
    )

    assert question.id == "q001"
    assert question.question == "什么是RAG？"

def test_empty_question_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Question(
            id="q001",
            question="",
        )

def test_success_result_requires_answer() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            answer=None,
            status=RunStatus.SUCCESS,
            model="mock-model",
            latency_ms=10.0,
            error=None,
        )

def test_success_result_must_not_contain_error() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            answer="RAG是检索增强生成。",
            status=RunStatus.SUCCESS,
            model="mock-model",
            latency_ms=10.0,
            error="Unexpected error",
        )

def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            answer=None,
            status=RunStatus.FAILED,
            model="mock-model",
            latency_ms=10.0,
            error=None,
        )

def test_result_can_be_dumped_for_json() -> None:
    result = GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        answer="RAG是检索增强生成。",
        status=RunStatus.SUCCESS,
        model="mock-model",
        latency_ms=10.0,
        error=None,
    )

    payload = result.model_dump(mode="json")

    assert payload["status"] == "success"
    assert isinstance(payload["created_at"], str)

def test_invalid_batch_counts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        BatchSummary(
            total=10,
            success=7,
            failed=2,
            total_latency_ms=100.0,
        )