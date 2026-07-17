from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_env: Literal["development", "testing", "production"] = "development"
    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    input_file: Path = Path("data/questions.json")
    output_dir: Path = Path("data/results")
    log_dir: Path = Path("logs")

    model_name: str = Field(
        default="mock-model",
        min_length=1,
    )
    request_timeout: float = Field(
        default=30.0,
        gt=0,
        le=300,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

@lru_cache
def get_settings() -> Settings:
    """Create and cache one Settings instance per process."""

    return Settings()