from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.clients.base import LLMClient
from app.config import Settings
from app.rag.qa import answer_question
from app.rag.retriever import Retriever

class RagQaCase(BaseModel):
    """One RAG QA evaluation case."""

    id: str
    question: str
    answerable: bool
    expected_sources: list[str]

class RagQaCaseResult(BaseModel):
    """Evaluation result for one RAG QA case."""

    case_id: str
    question: str
    answerable: bool
    refused: bool

    expected_sources: list[str]
    cited_sources: list[str]
    citations: list[str]

    source_matched: bool
    citations_valid: bool
    llm_called: bool

    latency_ms: float = Field(ge=0)

    # 回答质量是否通过。
    quality_passed: bool

    # 不可回答问题是否避免了 LLM 调用。
    llm_avoidance_passed: bool

    # 质量和调用效率是否全部通过。
    strict_passed: bool

    # 保留旧字段，兼容已有分析脚本。
    # 它与 strict_passed 含义相同。
    passed: bool

    answer: str

class RagQaSummary(BaseModel):
    """Summary metrics for one RAG QA evaluation."""

    total: int

    # 旧字段，表示严格工程通过数。
    passed: int

    # 回答质量通过数。
    quality_passed: int

    # 严格工程通过数。
    strict_passed: int

    answerable_total: int
    answerable_passed: int

    unanswerable_total: int
    correctly_refused: int

    valid_citation_cases: int
    source_matched_cases: int
    avoided_llm_calls: int

    answerable_success_rate: float
    refusal_accuracy: float
    citation_validity_rate: float
    source_accuracy: float

    # 单纯衡量回答质量。
    quality_accuracy: float

    # 同时衡量质量和 LLM 调用效率。
    strict_accuracy: float

    # 保留旧字段，含义与 strict_accuracy 相同。
    overall_accuracy: float

    llm_call_avoidance_rate: float
    average_latency_ms: float

def normalize_source(source: str) -> str:
    """Normalize a source path to its lowercase filename."""

    return Path(source).name.lower()

def evaluate_case(
    case: RagQaCase,
    retriever: Retriever,
    client: LLMClient,
    settings: Settings,
    top_k: int,
    min_score: float,
) -> RagQaCaseResult:
    """Evaluate one RAG QA case."""

    started = time.perf_counter()

    result = answer_question(
        question=case.question,
        retriever=retriever,
        client=client,
        settings=settings,
        top_k=top_k,
        min_score=min_score,
    )

    latency_ms = (
        time.perf_counter() - started
    ) * 1000

    cited_sources = [
        normalize_source(source.source)
        for source in result.sources
    ]

    expected_sources = {
        normalize_source(source)
        for source in case.expected_sources
    }

    source_matched = bool(
        expected_sources.intersection(
            cited_sources
        )
    )

    source_ids = {
        source.citation_id
        for source in result.sources
    }

    citations_valid = (
        set(result.citations) == source_ids
    )

    llm_called = result.network_attempts > 0

    # 1. 回答质量判断
    if case.answerable:
        quality_passed = (
            not result.refused
            and source_matched
            and citations_valid
            and bool(result.citations)
        )
    else:
        quality_passed = (
            result.refused
            and not result.citations
            and not result.sources
        )

    # 2. LLM 调用效率判断
    #
    # 可回答问题本来就应该调用 LLM，因此自动通过。
    # 不可回答问题只有在未调用 LLM 时才通过。
    llm_avoidance_passed = (
        case.answerable
        or not llm_called
    )

    # 3. 严格工程判断
    #
    # 既要求回答质量正确，也要求没有不必要的
    # LLM 调用。
    strict_passed = (
        quality_passed
        and llm_avoidance_passed
    )

    return RagQaCaseResult(
        case_id=case.id,
        question=case.question,
        answerable=case.answerable,
        refused=result.refused,
        expected_sources=(
            case.expected_sources
        ),
        cited_sources=cited_sources,
        citations=result.citations,
        source_matched=source_matched,
        citations_valid=citations_valid,
        llm_called=llm_called,
        latency_ms=latency_ms,
        quality_passed=quality_passed,
        llm_avoidance_passed=(
            llm_avoidance_passed
        ),
        strict_passed=strict_passed,

        # 保留旧字段，避免已有 PowerShell
        # 命令和报告脚本失效。
        passed=strict_passed,

        answer=result.answer,
    )

def build_summary(
    results: list[RagQaCaseResult],
) -> RagQaSummary:
    """Build summary metrics from RAG QA results."""

    total = len(results)

    answerable = [
        result
        for result in results
        if result.answerable
    ]

    unanswerable = [
        result
        for result in results
        if not result.answerable
    ]

    quality_passed = sum(
        result.quality_passed
        for result in results
    )

    strict_passed = sum(
        result.strict_passed
        for result in results
    )

    # 对可回答问题来说，本来就允许调用 LLM，
    # 所以这里使用 quality_passed。
    answerable_passed = sum(
        result.quality_passed
        for result in answerable
    )

    correctly_refused = sum(
        result.refused
        for result in unanswerable
    )

    valid_citations = sum(
        result.citations_valid
        for result in answerable
    )

    source_matched = sum(
        result.source_matched
        for result in answerable
    )

    avoided_calls = sum(
        not result.llm_called
        for result in unanswerable
    )

    average_latency = (
        sum(
            result.latency_ms
            for result in results
        )
        / total
        if total
        else 0.0
    )

    quality_accuracy = (
        quality_passed / total
        if total
        else 0.0
    )

    strict_accuracy = (
        strict_passed / total
        if total
        else 0.0
    )

    return RagQaSummary(
        total=total,

        # 旧字段保持原有严格含义。
        passed=strict_passed,

        quality_passed=quality_passed,
        strict_passed=strict_passed,

        answerable_total=len(answerable),
        answerable_passed=answerable_passed,

        unanswerable_total=len(unanswerable),
        correctly_refused=correctly_refused,

        valid_citation_cases=valid_citations,
        source_matched_cases=source_matched,
        avoided_llm_calls=avoided_calls,

        answerable_success_rate=(
            answerable_passed
            / len(answerable)
            if answerable
            else 0.0
        ),

        refusal_accuracy=(
            correctly_refused
            / len(unanswerable)
            if unanswerable
            else 0.0
        ),

        citation_validity_rate=(
            valid_citations
            / len(answerable)
            if answerable
            else 0.0
        ),

        source_accuracy=(
            source_matched
            / len(answerable)
            if answerable
            else 0.0
        ),

        quality_accuracy=quality_accuracy,
        strict_accuracy=strict_accuracy,

        # 兼容原有字段。
        overall_accuracy=strict_accuracy,

        llm_call_avoidance_rate=(
            avoided_calls
            / len(unanswerable)
            if unanswerable
            else 0.0
        ),

        average_latency_ms=average_latency,
    )