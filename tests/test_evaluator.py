from app.evaluator import (
    build_evaluation_summary,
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
) -> GenerationResult:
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
        latency_ms=100,
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )

def failed_result() -> GenerationResult:
    return GenerationResult(
        question_id="failed",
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

def test_evaluation_summary() -> None:
    results = [
        successful_result("q1"),
        successful_result(
            "q2",
            repair_attempts=1,
        ),
        failed_result(),
    ]

    summary = build_evaluation_summary(
        results
    )

    assert summary.total == 3
    assert summary.success == 2
    assert summary.failed == 1
    assert summary.repair_used == 2
    assert summary.repair_success == 1
    assert summary.total_tokens == 100

def test_empty_summary() -> None:
    summary = build_evaluation_summary([])

    assert summary.total == 0
    assert summary.success_rate == 0
    assert summary.average_latency_ms == 0