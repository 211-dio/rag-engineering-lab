from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

class Settings(BaseSettings):
    """Application configuration."""

    app_env: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    input_file: Path = Path(
        "data/questions.json"
    )

    output_dir: Path = Path(
        "data/results"
    )

    log_dir: Path = Path(
        "logs"
    )

    llm_provider: Literal[
        "mock",
        "deepseek",
    ] = "mock"

    deepseek_api_key: str | None = None

    deepseek_base_url: str = (
        "https://api.deepseek.com"
    )

    model_name: Literal[
        "mock-model",
        "deepseek-chat",
        "deepseek-reasoner",
    ] = "mock-model"

    request_timeout: float = Field(
        default=60.0,
        gt=0,
        le=300,
    )

    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
    )

    retry_base_delay: float = Field(
        default=0.5,
        ge=0,
        le=10,
    )

    retry_max_delay: float = Field(
        default=8.0,
        gt=0,
        le=60,
    )

    temperature: float = Field(
        default=0.7,
        ge=0,
        le=2,
    )

    max_tokens: int = Field(
        default=2048,
        ge=1,
        le=8192,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_provider_settings(
        self,
    ) -> "Settings":
        if self.llm_provider == "mock":
            if self.model_name != "mock-model":
                raise ValueError(
                    "MODEL_NAME must be mock-model when "
                    "LLM_PROVIDER=mock"
                )

        if self.llm_provider == "deepseek":
            if not self.deepseek_api_key:
                raise ValueError(
                    "DEEPSEEK_API_KEY is required when "
                    "LLM_PROVIDER=deepseek"
                )

            if not self.deepseek_api_key.strip():
                raise ValueError(
                    "DEEPSEEK_API_KEY must not be empty"
                )

            if self.model_name not in {
                "deepseek-chat",
                "deepseek-reasoner",
            }:
                raise ValueError(
                    "MODEL_NAME must be deepseek-chat or "
                    "deepseek-reasoner when "
                    "LLM_PROVIDER=deepseek"
                )

        if (
            self.retry_base_delay
            > self.retry_max_delay
        ):
            raise ValueError(
                "RETRY_BASE_DELAY must not be greater "
                "than RETRY_MAX_DELAY"
            )

        return self

@lru_cache
def get_settings() -> Settings:
    """Return one cached Settings instance."""

    return Settings()