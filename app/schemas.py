from datetime import datetime, timezone
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator

class RunStatus(str, Enum):
    """Status of one generation task."""

    SUCCESS = "success"
    FAILED = "failed"

class Question(BaseModel):
    """One input question."""

    id: str = Field(
        min_length=1,
        max_length=100,
    )

    question: str = Field(
        min_length=1,
        max_length=10_000,
    )

class TokenUsage(BaseModel):
    """Token usage returned by a model provider."""

    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )

    total_tokens: int = Field(
        default=0,
        ge=0,
    )

class GenerationResult(BaseModel):
    """Result of processing one question."""

    question_id: str = Field(
        min_length=1,
        max_length=100,
    )

    question: str = Field(
        min_length=1,
        max_length=10_000,
    )

    answer: str | None = None

    status: RunStatus

    model: str = Field(
        min_length=1,
    )

    latency_ms: float = Field(
        ge=0,
    )

    attempts: int = Field(
        default=1,
        ge=1,
    )

    usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )

    finish_reason: str | None = None

    error: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        if self.status == RunStatus.SUCCESS:
            if not self.answer or not self.answer.strip():
                raise ValueError(
                    "Successful result must contain a non-empty answer"
                )

            if self.error is not None:
                raise ValueError(
                    "Successful result must not contain an error"
                )

        if self.status == RunStatus.FAILED:
            if not self.error or not self.error.strip():
                raise ValueError(
                    "Failed result must contain an error message"
                )

        return self

class BatchSummary(BaseModel):
    """Summary of one batch execution."""

    total: int = Field(
        ge=0,
    )

    success: int = Field(
        ge=0,
    )

    failed: int = Field(
        ge=0,
    )

    total_latency_ms: float = Field(
        ge=0,
    )

    total_tokens: int = Field(
        ge=0,
    )

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.success + self.failed != self.total:
            raise ValueError(
                "success + failed must equal total"
            )

        return self