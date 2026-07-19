from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

class RunStatus(str, Enum):
    """Question execution status."""

    SUCCESS = "success"
    FAILED = "failed"

class Difficulty(str, Enum):
    """Question difficulty level."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"

class Question(BaseModel):
    """One input question."""

    model_config = ConfigDict(
        str_strip_whitespace=True
    )

    id: str = Field(
        min_length=1,
        max_length=100,
    )

    question: str = Field(
        min_length=1,
        max_length=10000,
    )

class QuestionAnalysis(BaseModel):
    """Structured question analysis."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    topic: str = Field(
        min_length=1,
        max_length=100,
    )

    difficulty: Difficulty

    keywords: list[str] = Field(
        min_length=1,
        max_length=8,
    )

    answer: str = Field(
        min_length=1,
        max_length=4000,
    )

    @model_validator(mode="after")
    def normalize_keywords(
        self,
    ) -> "QuestionAnalysis":
        normalized: list[str] = []
        seen: set[str] = set()

        for keyword in self.keywords:
            cleaned = keyword.strip()

            if not cleaned:
                continue

            lowered = cleaned.lower()

            if lowered in seen:
                continue

            seen.add(lowered)
            normalized.append(cleaned)

        if not normalized:
            raise ValueError(
                "keywords must contain at least one "
                "non-empty item"
            )

        self.keywords = normalized
        return self

class TokenUsage(BaseModel):
    """Normalized token usage."""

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

    def add(
        self,
        other: "TokenUsage",
    ) -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=(
                self.prompt_tokens
                + other.prompt_tokens
            ),
            completion_tokens=(
                self.completion_tokens
                + other.completion_tokens
            ),
            total_tokens=(
                self.total_tokens
                + other.total_tokens
            ),
        )

class GenerationResult(BaseModel):
    """Result for one question."""

    question_id: str
    question: str

    status: RunStatus
    model: str

    prompt_name: str
    prompt_version: str

    raw_answer: str | None = None
    repair_raw_answer: str | None = None

    parsed_answer: QuestionAnalysis | None = None

    network_attempts: int = Field(
        default=1,
        ge=1,
    )

    repair_attempts: int = Field(
        default=0,
        ge=0,
    )

    latency_ms: float = Field(
        ge=0,
    )

    usage: TokenUsage = Field(
        default_factory=TokenUsage
    )

    finish_reason: str | None = None
    error_type: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_status_fields(
        self,
    ) -> "GenerationResult":
        if self.status == RunStatus.SUCCESS:
            if self.parsed_answer is None:
                raise ValueError(
                    "Successful result must contain "
                    "parsed_answer"
                )

            if self.error is not None:
                raise ValueError(
                    "Successful result must not contain "
                    "an error"
                )

        if self.status == RunStatus.FAILED:
            if not self.error:
                raise ValueError(
                    "Failed result must contain an error"
                )

        return self

class EvaluationSummary(BaseModel):
    """Evaluation summary for one batch."""

    total: int = Field(ge=0)
    success: int = Field(ge=0)
    failed: int = Field(ge=0)

    json_parse_success: int = Field(ge=0)
    schema_success: int = Field(ge=0)

    repair_used: int = Field(ge=0)
    repair_success: int = Field(ge=0)

    success_rate: float = Field(ge=0, le=1)
    json_parse_success_rate: float = Field(
        ge=0,
        le=1,
    )
    schema_success_rate: float = Field(
        ge=0,
        le=1,
    )
    repair_success_rate: float = Field(
        ge=0,
        le=1,
    )

    average_latency_ms: float = Field(ge=0)
    average_total_tokens: float = Field(ge=0)
    total_tokens: int = Field(ge=0)

class BatchOutput(BaseModel):
    """Complete saved batch output."""

    generated_at: str
    provider: str
    model: str

    prompt_name: str
    prompt_version: str

    summary: EvaluationSummary
    results: list[GenerationResult]