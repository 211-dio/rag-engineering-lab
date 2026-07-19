import pytest
from pydantic import ValidationError

from app.config import Settings

def test_mock_settings_are_valid() -> None:
    settings = Settings(
        llm_provider="mock",
        model_name="mock-model",
        _env_file=None,
    )

    assert settings.llm_provider == "mock"

def test_deepseek_settings_are_valid() -> None:
    settings = Settings(
        llm_provider="deepseek",
        model_name="deepseek-chat",
        deepseek_api_key="test-api-key",
        _env_file=None,
    )

    assert (
        settings.model_name
        == "deepseek-chat"
    )

def test_deepseek_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        Settings(
            llm_provider="deepseek",
            model_name="deepseek-chat",
            deepseek_api_key=None,
            _env_file=None,
        )

def test_deepseek_rejects_invalid_model() -> None:
    with pytest.raises(ValidationError):
        Settings(
            llm_provider="deepseek",
            model_name="unknown-model",
            deepseek_api_key="test-api-key",
            _env_file=None,
        )

def test_invalid_timeout_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            llm_provider="mock",
            model_name="mock-model",
            request_timeout=0,
            _env_file=None,
        )

def test_invalid_retry_delay_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            llm_provider="mock",
            model_name="mock-model",
            retry_base_delay=10,
            retry_max_delay=1,
            _env_file=None,
        )