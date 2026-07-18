from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings

def test_default_settings_are_valid() -> None:
    settings = Settings(
        _env_file=None,
    )

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "mock"
    assert settings.request_timeout == 30.0
    assert settings.max_retries == 2

def test_input_file_is_converted_to_path() -> None:
    settings = Settings(
        input_file="data/test.json",
        _env_file=None,
    )

    assert isinstance(settings.input_file, Path)
    assert settings.input_file == Path(
        "data/test.json"
    )

def test_negative_timeout_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            request_timeout=-1,
            _env_file=None,
        )

def test_excessive_timeout_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            request_timeout=301,
            _env_file=None,
        )

def test_negative_max_retries_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            max_retries=-1,
            _env_file=None,
        )

def test_excessive_max_retries_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            max_retries=6,
            _env_file=None,
        )

def test_empty_model_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            model_name="",
            _env_file=None,
        )

def test_invalid_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            llm_provider="unknown",
            _env_file=None,
        )