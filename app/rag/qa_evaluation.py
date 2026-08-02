from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.clients.base import LLMClient
from app.config import Settings
from app.rag.qa import answer_question
from app.rag.retriever import Retriever

class RagQaCase(BaseModel):
    id: str
    question: str
    answerable: bool
    expected_sources: list[str]

class RagQaCaseResult(BaseModel):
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
    passed: bool
    answer: str

class RagQaSummary(BaseModel):
    total: int
    passed: int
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
    overall_accuracy: float
    llm_call_avoidance_rate: float
    average_latency_ms: float

def normalize_source(source: str) -> str:
    return Path(source).name.lower()

def evaluate_case(
    case: RagQaCase,
    retriever: Retriever,
    client: LLMClient,
    settings: Settings,
    top_k: int,
    min_score: float,
) -> RagQaCaseResult:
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
    expected = {
        normalize_source(source)
        for source in case.expected_sources
    }

    source_matched = bool(
        expected.intersection(cited_sources)
    )
    source_ids = {
        source.citation_id
        for source in result.sources
    }
    citations_valid = (
        set(result.citations) == source_ids
    )
    llm_called = result.network_attempts > 0

    if case.answerable:
        passed = (
            not result.refused
            and source_matched
            and citations_valid
            and bool(result.citations)
        )
    else:
        passed = (
            result.refused
            and not result.citations
            and not result.sources
            and not llm_called
        )

    return RagQaCaseResult(
        case_id=case.id,
        question=case.question,
        answerable=case.answerable,
        refused=result.refused,
        expected_sources=case.expected_sources,
        cited_sources=cited_sources,
        citations=result.citations,
        source_matched=source_matched,
        citations_valid=citations_valid,
        llm_called=llm_called,
        latency_ms=latency_ms,
        passed=passed,
        answer=result.answer,
    )

def build_summary(
    results: list[RagQaCaseResult],
) -> RagQaSummary:
    total = len(results)
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    passed = sum(r.passed for r in results)
    answerable_passed = sum(r.passed for r in answerable)
    correctly_refused = sum(r.refused for r in unanswerable)
    valid_citations = sum(
        r.citations_valid for r in answerable
    )
    source_matched = sum(
        r.source_matched for r in answerable
    )
    avoided_calls = sum(
        not r.llm_called for r in unanswerable
    )
    average_latency = (
        sum(r.latency_ms for r in results) / total
        if total else 0
    )

    return RagQaSummary(
        total=total,
        passed=passed,
        answerable_total=len(answerable),
        answerable_passed=answerable_passed,
        unanswerable_total=len(unanswerable),
        correctly_refused=correctly_refused,
        valid_citation_cases=valid_citations,
        source_matched_cases=source_matched,
        avoided_llm_calls=avoided_calls,
        answerable_success_rate=(
            answerable_passed / len(answerable)
            if answerable else 0
        ),
        refusal_accuracy=(
            correctly_refused / len(unanswerable)
            if unanswerable else 0
        ),
        citation_validity_rate=(
            valid_citations / len(answerable)
            if answerable else 0
        ),
        source_accuracy=(
            source_matched / len(answerable)
            if answerable else 0
        ),
        overall_accuracy=(
            passed / total if total else 0
        ),
        llm_call_avoidance_rate=(
            avoided_calls / len(unanswerable)
            if unanswerable else 0
        ),
        average_latency_ms=average_latency,
    )