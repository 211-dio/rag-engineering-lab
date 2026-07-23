import pytest
from pydantic import ValidationError

from app.schemas import (
    BatchOutput,
    Difficulty,
    EvaluationSummary,
    GenerationResult,
    Question,
    QuestionAnalysis,
    RunStatus,
    TokenUsage,
)


def create_analysis() -> QuestionAnalysis:
    """Create one valid structured answer."""

    return QuestionAnalysis(
        topic="RAG",
        difficulty=Difficulty.BEGINNER,
        keywords=[
            "检索",
            "大模型",
        ],
        answer="RAG是检索增强生成。",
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


def test_question_is_valid() -> None:
    question = Question(
        id="q001",
        question="什么是RAG？",
    )

    assert question.id == "q001"
    assert question.question == "什么是RAG？"


def test_question_strips_whitespace() -> None:
    question = Question(
        id="  q001  ",
        question="  什么是RAG？  ",
    )

    assert question.id == "q001"
    assert question.question == "什么是RAG？"


def test_empty_question_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Question(
            id="",
            question="什么是RAG？",
        )


def test_empty_question_content_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Question(
            id="q001",
            question="   ",
        )


def test_question_analysis_is_valid() -> None:
    analysis = create_analysis()

    assert analysis.topic == "RAG"

    assert analysis.difficulty == Difficulty.BEGINNER

    assert analysis.keywords == [
        "检索",
        "大模型",
    ]

    assert analysis.answer


def test_invalid_difficulty_is_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis(
            topic="RAG",
            difficulty="easy",
            keywords=["检索"],
            answer="测试答案",
        )


def test_empty_topic_is_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis(
            topic="",
            difficulty=Difficulty.BEGINNER,
            keywords=["检索"],
            answer="测试答案",
        )


def test_empty_answer_is_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis(
            topic="RAG",
            difficulty=Difficulty.BEGINNER,
            keywords=["检索"],
            answer="   ",
        )


def test_empty_keywords_are_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis(
            topic="RAG",
            difficulty=Difficulty.BEGINNER,
            keywords=[],
            answer="测试答案",
        )


def test_blank_keywords_are_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis(
            topic="RAG",
            difficulty=Difficulty.BEGINNER,
            keywords=[
                "   ",
                "",
            ],
            answer="测试答案",
        )


def test_duplicate_keywords_are_removed() -> None:
    analysis = QuestionAnalysis(
        topic="RAG",
        difficulty=Difficulty.BEGINNER,
        keywords=[
            "RAG",
            "rag",
            "检索",
            "检索",
        ],
        answer="测试答案",
    )

    assert analysis.keywords == [
        "RAG",
        "检索",
    ]


def test_extra_analysis_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionAnalysis.model_validate(
            {
                "topic": "RAG",
                "difficulty": "beginner",
                "keywords": ["检索"],
                "answer": "测试答案",
                "unknown_field": "不允许",
            }
        )


def test_default_token_usage_is_zero() -> None:
    usage = TokenUsage()

    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


def test_negative_token_usage_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(
            prompt_tokens=-1,
            completion_tokens=0,
            total_tokens=0,
        )


def test_token_usage_can_be_added() -> None:
    first = TokenUsage(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
    )

    second = TokenUsage(
        prompt_tokens=5,
        completion_tokens=7,
        total_tokens=12,
    )

    total = first.add(second)

    assert total.prompt_tokens == 15
    assert total.completion_tokens == 27
    assert total.total_tokens == 42


def test_success_result_is_valid() -> None:
    result = GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        status=RunStatus.SUCCESS,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer='{"topic": "RAG"}',
        parsed_answer=create_analysis(),
        network_attempts=1,
        repair_attempts=0,
        latency_ms=100.0,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
        finish_reason="stop",
    )

    assert result.status == RunStatus.SUCCESS
    assert result.parsed_answer is not None
    assert result.error is None


def test_success_result_requires_parsed_answer() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            status=RunStatus.SUCCESS,
            model="mock-model",
            prompt_name="question_analysis",
            prompt_version="v1",
            raw_answer="{}",
            parsed_answer=None,
            network_attempts=1,
            repair_attempts=0,
            latency_ms=100.0,
        )


def test_success_result_cannot_have_error() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q001",
            question="什么是RAG？",
            status=RunStatus.SUCCESS,
            model="mock-model",
            prompt_name="question_analysis",
            prompt_version="v1",
            parsed_answer=create_analysis(),
            network_attempts=1,
            repair_attempts=0,
            latency_ms=100.0,
            error="不应该存在的错误",
        )


def test_failed_result_is_valid() -> None:
    result = GenerationResult(
        question_id="q002",
        question="测试失败",
        status=RunStatus.FAILED,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer="not json",
        parsed_answer=None,
        network_attempts=1,
        repair_attempts=1,
        latency_ms=100.0,
        error_type="JsonParseError",
        error="Invalid JSON",
    )

    assert result.status == RunStatus.FAILED
    assert result.parsed_answer is None
    assert result.error == "Invalid JSON"


def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q002",
            question="测试失败",
            status=RunStatus.FAILED,
            model="mock-model",
            prompt_name="question_analysis",
            prompt_version="v1",
            parsed_answer=None,
            network_attempts=1,
            repair_attempts=1,
            latency_ms=100.0,
            error=None,
        )


def test_network_attempts_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q002",
            question="测试失败",
            status=RunStatus.FAILED,
            model="mock-model",
            prompt_name="question_analysis",
            prompt_version="v1",
            network_attempts=0,
            repair_attempts=0,
            latency_ms=100.0,
            error="测试错误",
        )


def test_negative_latency_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            question_id="q002",
            question="测试失败",
            status=RunStatus.FAILED,
            model="mock-model",
            prompt_name="question_analysis",
            prompt_version="v1",
            network_attempts=1,
            repair_attempts=0,
            latency_ms=-1,
            error="测试错误",
        )


def test_evaluation_summary_is_valid() -> None:
    summary = create_summary()

    assert summary.total == 1
    assert summary.success == 1
    assert summary.failed == 0
    assert summary.success_rate == 1.0


def test_invalid_success_rate_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EvaluationSummary(
            total=1,
            success=1,
            failed=0,
            json_parse_success=1,
            schema_success=1,
            repair_used=0,
            repair_success=0,
            success_rate=1.5,
            json_parse_success_rate=1.0,
            schema_success_rate=1.0,
            repair_success_rate=0.0,
            average_latency_ms=100.0,
            average_total_tokens=30.0,
            total_tokens=30,
        )


def test_batch_output_is_valid() -> None:
    result = GenerationResult(
        question_id="q001",
        question="什么是RAG？",
        status=RunStatus.SUCCESS,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer='{"topic": "RAG"}',
        parsed_answer=create_analysis(),
        network_attempts=1,
        repair_attempts=0,
        latency_ms=100.0,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )

    output = BatchOutput(
        generated_at="2026-07-19T10:00:00+08:00",
        provider="mock",
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        summary=create_summary(),
        results=[result],
    )

    assert output.provider == "mock"
    assert len(output.results) == 1
