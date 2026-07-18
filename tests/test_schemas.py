import pytest
from pydantic import ValidationError

from app.schemas import (
    BatchSummary,
    GenerationResult,
    Question,
    RunStatus,
    TokenUsage,
)

def test_valid_question() -> None:
    question = Question(
        id="q001",
        question="什么是RAG？",
    )

    assert question.id == "q001"

def test_empty_question_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Question(
            id="q001",
            question="",
        )

def test_valid_token_usage() -> None:
    usage = TokenUsage(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
    )

    assert usage.total_tokens == 30

def test_negative_token_usage_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(
            prompt_tokens=-1,
            completion_tokens=20,
            total_tokens=19,
        )

def test_success_result_requires_answer() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            answer=None,
            status=RunStatus.SUCCESS,
            model="mock-model",
            latency_ms=10,
            attempts=1,
            usage=TokenUsage(),
            error=None,
        )

def test_success_result_can_be_created() -> None:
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
        error=None,
    )

    assert result.status == RunStatus.SUCCESS
    assert result.usage.total_tokens == 30

def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            answer=None,
            status=RunStatus.FAILED,
            model="mock-model",
            latency_ms=10,
            attempts=1,
            usage=TokenUsage(),
            error=None,
        )

def test_failed_result_can_be_created() -> None:
    result = GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        answer=None,
        status=RunStatus.FAILED,
        model="mock-model",
        latency_ms=10,
        attempts=3,
        usage=TokenUsage(),
        error="Request timeout",
    )

    assert result.status == RunStatus.FAILED
    assert result.attempts == 3

def test_attempts_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="test",
            answer="answer",
            status=RunStatus.SUCCESS,
            model="mock-model",
            latency_ms=10,
            attempts=0,
            usage=TokenUsage(),
        )

def test_result_can_be_dumped_for_json() -> None:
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

    payload = result.model_dump(mode="json")

    assert payload["status"] == "success"
    assert payload["created_at"]
    assert payload["usage"]["total_tokens"] == 30

def test_invalid_batch_counts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        BatchSummary(
            total=10,
            success=7,
            failed=2,
            total_latency_ms=100,
            total_tokens=100,
        )

def test_valid_batch_summary() -> None:
    summary = BatchSummary(
        total=3,
        success=2,
        failed=1,
        total_latency_ms=100,
        total_tokens=90,
    )

    assert summary.total == 3
    assert summary.total_tokens == 90