import pytest

from app.evaluator import (
    build_evaluation_summary,
)
from app.exceptions import (
    SchemaValidationError,
)
from app.schemas import (
    Difficulty,
    GenerationResult,
    QuestionAnalysis,
    RunStatus,
    TokenUsage,
)

def successful_result(
    question_id: str,
    repair_attempts: int = 0,
    latency_ms: float = 100,
    total_tokens: int = 30,
) -> GenerationResult:
    """Create one successful generation result."""

    return GenerationResult(
        question_id=question_id,
        question="测试",
        status=RunStatus.SUCCESS,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer="{}",
        parsed_answer=QuestionAnalysis(
            topic="测试",
            difficulty=Difficulty.BEGINNER,
            keywords=["测试"],
            answer="答案",
        ),
        network_attempts=1,
        repair_attempts=repair_attempts,
        latency_ms=latency_ms,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=total_tokens,
        ),
    )

def failed_json_result() -> GenerationResult:
    """Create one JSON parsing failure."""

    return GenerationResult(
        question_id="json-failed",
        question="测试",
        status=RunStatus.FAILED,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer="not json",
        parsed_answer=None,
        network_attempts=1,
        repair_attempts=1,
        latency_ms=200,
        usage=TokenUsage(
            total_tokens=40,
        ),
        error_type="JsonParseError",
        error="invalid JSON",
    )

def failed_schema_result() -> GenerationResult:
    """Create one Schema validation failure."""

    return GenerationResult(
        question_id="schema-failed",
        question="测试",
        status=RunStatus.FAILED,
        model="mock-model",
        prompt_name="question_analysis",
        prompt_version="v1",
        raw_answer=(
            '{"topic":"test",'
            '"difficulty":"unknown"}'
        ),
        parsed_answer=None,
        network_attempts=1,
        repair_attempts=1,
        latency_ms=300,
        usage=TokenUsage(
            total_tokens=50,
        ),
        error_type=(
            SchemaValidationError.__name__
        ),
        error="invalid schema",
    )

def test_evaluation_summary() -> None:
    results = [
        successful_result("q1"),
        successful_result(
            "q2",
            repair_attempts=1,
        ),
        failed_json_result(),
    ]

    summary = build_evaluation_summary(
        results=results,
        batch_latency_ms=1000,
    )

    assert summary.total == 3
    assert summary.success == 2
    assert summary.failed == 1

    assert summary.json_parse_success == 2
    assert summary.schema_success == 2

    assert summary.repair_used == 2
    assert summary.repair_success == 1

    assert summary.success_rate == pytest.approx(
        2 / 3
    )

    assert (
        summary.json_parse_success_rate
        == pytest.approx(2 / 3)
    )

    assert (
        summary.schema_success_rate
        == pytest.approx(2 / 3)
    )

    assert (
        summary.repair_success_rate
        == pytest.approx(1 / 2)
    )

    assert summary.total_tokens == 100

    assert summary.average_total_tokens == (
        pytest.approx(100 / 3)
    )

    assert summary.average_latency_ms == (
        pytest.approx(400 / 3)
    )

    assert summary.batch_latency_ms == 1000

    assert summary.throughput_per_second == (
        pytest.approx(3.0)
    )

def test_schema_failure_counts_as_json_success() -> None:
    results = [
        failed_schema_result(),
    ]

    summary = build_evaluation_summary(
        results=results,
        batch_latency_ms=500,
    )

    assert summary.total == 1
    assert summary.success == 0
    assert summary.failed == 1

    # JSON was valid, only the Schema was invalid.
    assert summary.json_parse_success == 1
    assert summary.schema_success == 0

    assert (
        summary.json_parse_success_rate
        == 1.0
    )

    assert summary.schema_success_rate == 0.0

def test_batch_throughput() -> None:
    results = [
        successful_result("q1"),
        successful_result("q2"),
    ]

    summary = build_evaluation_summary(
        results=results,
        batch_latency_ms=1000,
    )

    assert summary.batch_latency_ms == 1000
    assert summary.throughput_per_second == 2

def test_zero_batch_latency_has_zero_throughput() -> None:
    results = [
        successful_result("q1"),
    ]

    summary = build_evaluation_summary(
        results=results,
        batch_latency_ms=0,
    )

    assert summary.throughput_per_second == 0

def test_empty_summary() -> None:
    summary = build_evaluation_summary(
        results=[],
        batch_latency_ms=0,
    )

    assert summary.total == 0
    assert summary.success == 0
    assert summary.failed == 0

    assert summary.success_rate == 0
    assert summary.json_parse_success_rate == 0
    assert summary.schema_success_rate == 0
    assert summary.repair_success_rate == 0

    assert summary.average_latency_ms == 0
    assert summary.average_total_tokens == 0
    assert summary.total_tokens == 0

    assert summary.batch_latency_ms == 0
    assert summary.throughput_per_second == 0

def test_negative_batch_latency_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "batch_latency_ms must not be negative"
        ),
    ):
        build_evaluation_summary(
            results=[],
            batch_latency_ms=-1,
        )