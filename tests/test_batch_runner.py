from app.batch_runner import process_questions
from app.clients.mock_client import MockLLMClient
from app.config import Settings
from app.schemas import (
    Question,
    RunStatus,
)

def create_settings(
    max_workers: int = 4,
) -> Settings:
    return Settings(
        app_env="testing",
        llm_provider="mock",
        model_name="mock-model",
        max_workers=max_workers,
        max_retries=0,
        retry_base_delay=0,
        retry_max_delay=1,
        max_repair_attempts=1,
        _env_file=None,
    )

def test_process_questions_preserves_order() -> None:
    questions = [
        Question(
            id="q1",
            question="问题一",
        ),
        Question(
            id="q2",
            question="问题二",
        ),
        Question(
            id="q3",
            question="问题三",
        ),
    ]

    results = process_questions(
        questions=questions,
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert [
        result.question_id
        for result in results
    ] == [
        "q1",
        "q2",
        "q3",
    ]

    assert all(
        result.status == RunStatus.SUCCESS
        for result in results
    )
def test_one_failure_does_not_stop_batch() -> None:
    questions = [
        Question(
            id="q1",
            question="正常问题",
        ),
        Question(
            id="q2",
            question="模拟失败 [FAIL]",
        ),
        Question(
            id="q3",
            question="另一个正常问题",
        ),
    ]

    results = process_questions(
        questions=questions,
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert len(results) == 3

    assert results[0].status == (
        RunStatus.SUCCESS
    )

    assert results[1].status == (
        RunStatus.FAILED
    )

    assert results[2].status == (
        RunStatus.SUCCESS
    )
def test_empty_question_list_returns_empty() -> None:
    results = process_questions(
        questions=[],
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert results == []
def test_single_worker_mode_succeeds() -> None:
    questions = [
        Question(
            id="q1",
            question="问题一",
        ),
        Question(
            id="q2",
            question="问题二",
        ),
    ]

    results = process_questions(
        questions=questions,
        client=MockLLMClient(),
        settings=create_settings(
            max_workers=1
        ),
    )

    assert len(results) == 2

    assert all(
        result.status == RunStatus.SUCCESS
        for result in results
    )