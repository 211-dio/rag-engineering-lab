from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EvalCaseType = Literal[
    "answerable",
    "unanswerable",
    "distractor",
    "prompt_injection",
]

class RAGEvalCase(BaseModel):
    """一条 RAG 评测样例。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    case_id: str = Field(
        min_length=1,
        max_length=100,
    )

    question: str = Field(
        min_length=1,
        max_length=10000,
    )

    case_type: EvalCaseType

    # 期望命中的文档 ID。
    # 无答案问题通常为空列表。
    expected_source_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    # 当没有足够证据时，是否应该拒答。
    should_refuse: bool = False

    tags: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

class RetrievedDocument(BaseModel):
    """一次检索返回的文档。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_id: str = Field(
        min_length=1,
        max_length=200,
    )

    content: str = Field(
        min_length=1,
        max_length=50000,
    )

    score: float = Field(
        ge=0,
    )

    rank: int = Field(
        ge=1,
    )

class RAGEvalResult(BaseModel):
    """一条 RAG 评测结果。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    case_id: str
    question: str
    case_type: EvalCaseType

    retrieved_documents: list[RetrievedDocument] = Field(
        default_factory=list,
    )

    answer: str | None = None

    # 检索阶段指标
    hit_at_k: bool = False
    reciprocal_rank: float = Field(
        default=0.0,
        ge=0,
        le=1,
    )

    # 生成阶段指标
    is_refusal: bool = False
    is_grounded: bool = False

    latency_ms: float = Field(
        default=0.0,
        ge=0,
    )

    total_tokens: int = Field(
        default=0,
        ge=0,
    )

    error_type: str | None = None
    error: str | None = None

class RetrievalEvaluationSummary(BaseModel):
    """批量检索评测汇总。"""

    total_cases: int = Field(
        ge=0,
    )

    evaluated_cases: int = Field(
        ge=0,
    )

    hit_count: int = Field(
        ge=0,
    )

    hit_rate_at_k: float = Field(
        ge=0,
        le=1,
    )

    mean_reciprocal_rank: float = Field(
        ge=0,
        le=1,
    )

    # 检索器执行异常的样例数。
    # 与 evaluated_cases 无关：无标注样例失败也计入。
    retrieval_failed_cases: int = Field(
        default=0,
        ge=0,
    )

    k: int = Field(
        ge=1,
    )
class RetrievalEvaluationOutput(BaseModel):
    """一次批量检索评测的完整输出。"""

    model_config = ConfigDict(
        extra="forbid",
    )

    summary: RetrievalEvaluationSummary

    results: list[RAGEvalResult] = Field(
        default_factory=list,
    )