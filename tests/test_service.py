from app.clients.mock_client import (
    MockLLMClient,
)
from app.config import Settings
from app.schemas import (
    Question,
    RunStatus,
)
from app.service import process_question

def create_settings() -> Settings:
    return Settings(
        app_env="testing",
        llm_provider="mock",
        model_name="mock-model",
        max_retries=0,
        retry_base_delay=0,
        retry_max_delay=1,
        max_repair_attempts=1,
        _env_file=None,
    )

def test_normal_output_succeeds() -> None:
    result = process_question(
        question=Question(
            id="q1",
            question="正常问题",
        ),
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.repair_attempts == 0
    assert result.parsed_answer is not None

def test_invalid_json_is_repaired() -> None:
    result = process_question(
        question=Question(
            id="q2",
            question=(
                "测试修复 [INVALID_JSON]"
            ),
        ),
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.repair_attempts == 1
    assert result.repair_raw_answer

def test_invalid_schema_is_repaired() -> None:
    result = process_question(
        question=Question(
            id="q3",
            question=(
                "测试修复 [INVALID_SCHEMA]"
            ),
        ),
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.repair_attempts == 1

def test_always_invalid_output_fails() -> None:
    result = process_question(
        question=Question(
            id="q4",
            question=(
                "始终失败 [ALWAYS_INVALID]"
            ),
        ),
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert result.status == RunStatus.FAILED
    assert result.repair_attempts == 1
    assert result.error

def test_fenced_json_succeeds() -> None:
    result = process_question(
        question=Question(
            id="q5",
            question=(
                "围栏JSON [FENCED_JSON]"
            ),
        ),
        client=MockLLMClient(),
        settings=create_settings(),
    )

    assert result.status == RunStatus.SUCCESS
    assert result.repair_attempts == 0