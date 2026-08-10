from collections.abc import Iterator

import pytest

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievedDocument,
)
from app.rag.eval_runner import (
    run_retrieval_evaluation,
)
from app.rag.retrievers import MockRetriever

def make_document(
    document_id: str,
    rank: int,
    score: float,
) -> RetrievedDocument:
    return RetrievedDocument(
        document_id=document_id,
        content=f"文档内容：{document_id}",
        rank=rank,
        score=score,
    )

def make_cases() -> list[RAGEvalCase]:
    return [
        RAGEvalCase(
            case_id="case-001",
            question="什么是 RAG？",
            case_type="answerable",
            expected_source_ids=["doc-rag"],
        ),
        RAGEvalCase(
            case_id="case-002",
            question="什么是 Agent？",
            case_type="answerable",
            expected_source_ids=["doc-agent"],
        ),
    ]

def make_retriever() -> MockRetriever:
    return MockRetriever(
        responses_by_query={
            "什么是 RAG？": [
                make_document(
                    document_id="doc-rag",
                    rank=1,
                    score=0.98,
                ),
            ],
            "什么是 Agent？": [
                make_document(
                    document_id="doc-other",
                    rank=1,
                    score=0.95,
                ),
                make_document(
                    document_id="doc-agent",
                    rank=2,
                    score=0.90,
                ),
            ],
        }
    )

def make_clock(
    values: list[float],
):
    iterator: Iterator[float] = iter(values)

    def clock() -> float:
        return next(iterator)

    return clock

def test_runner_builds_results_and_summary() -> None:
    output = run_retrieval_evaluation(
        cases=make_cases(),
        retriever=make_retriever(),
        k=2,
        clock=make_clock(
            [
                1.000,
                1.025,
                2.000,
                2.010,
            ]
        ),
    )

    assert len(output.results) == 2

    first_result = output.results[0]
    second_result = output.results[1]

    assert first_result.case_id == "case-001"
    assert first_result.hit_at_k is True
    assert first_result.reciprocal_rank == 1.0
    assert first_result.latency_ms == pytest.approx(
        25.0
    )

    assert second_result.case_id == "case-002"
    assert second_result.hit_at_k is True
    assert second_result.reciprocal_rank == 0.5
    assert second_result.latency_ms == pytest.approx(
        10.0
    )

    assert output.summary.total_cases == 2
    assert output.summary.evaluated_cases == 2
    assert output.summary.hit_count == 2
    assert output.summary.hit_rate_at_k == 1.0

    assert (
        output.summary.mean_reciprocal_rank
        == pytest.approx(0.75)
    )

    assert output.summary.k == 2

def test_runner_calls_retriever_with_question_and_k() -> None:
    retriever = make_retriever()

    run_retrieval_evaluation(
        cases=make_cases(),
        retriever=retriever,
        k=2,
        clock=make_clock(
            [
                1.0,
                1.1,
                2.0,
                2.1,
            ]
        ),
    )

    assert retriever.calls == (
        ("什么是 RAG？", 2),
        ("什么是 Agent？", 2),
    )

def test_runner_preserves_case_order() -> None:
    cases = list(reversed(make_cases()))

    output = run_retrieval_evaluation(
        cases=cases,
        retriever=make_retriever(),
        k=2,
        clock=make_clock(
            [
                1.0,
                1.1,
                2.0,
                2.1,
            ]
        ),
    )

    assert [
        result.case_id
        for result in output.results
    ] == [
        "case-002",
        "case-001",
    ]

def test_unknown_query_becomes_retrieval_miss() -> None:
    case = RAGEvalCase(
        case_id="missing-001",
        question="知识库不存在的问题",
        case_type="answerable",
        expected_source_ids=["doc-missing"],
    )

    retriever = MockRetriever(
        responses_by_query={}
    )

    output = run_retrieval_evaluation(
        cases=[case],
        retriever=retriever,
        k=3,
        clock=make_clock(
            [
                1.0,
                1.01,
            ]
        ),
    )

    result = output.results[0]

    assert result.retrieved_documents == []
    assert result.hit_at_k is False
    assert result.reciprocal_rank == 0.0

    assert output.summary.evaluated_cases == 1
    assert output.summary.hit_count == 0
    assert output.summary.hit_rate_at_k == 0.0

def test_unanswerable_case_is_excluded_from_summary_metrics() -> None:
    case = RAGEvalCase(
        case_id="unknown-001",
        question="无法回答的问题",
        case_type="unanswerable",
        expected_source_ids=[],
        should_refuse=True,
    )

    retriever = MockRetriever(
        responses_by_query={
            "无法回答的问题": [
                make_document(
                    document_id="irrelevant",
                    rank=1,
                    score=0.70,
                )
            ]
        }
    )

    output = run_retrieval_evaluation(
        cases=[case],
        retriever=retriever,
        k=3,
        clock=make_clock(
            [
                1.0,
                1.02,
            ]
        ),
    )

    assert len(output.results) == 1
    assert output.results[0].hit_at_k is False
    assert output.results[0].reciprocal_rank == 0.0

    assert output.summary.total_cases == 1
    assert output.summary.evaluated_cases == 0
    assert output.summary.hit_count == 0
    assert output.summary.hit_rate_at_k == 0.0

    assert (
        output.summary.mean_reciprocal_rank
        == 0.0
    )

def test_empty_case_list_returns_empty_output() -> None:
    retriever = MockRetriever(
        responses_by_query={}
    )

    output = run_retrieval_evaluation(
        cases=[],
        retriever=retriever,
        k=3,
    )

    assert output.results == []
    assert output.summary.total_cases == 0
    assert output.summary.evaluated_cases == 0
    assert output.summary.hit_count == 0
    assert output.summary.hit_rate_at_k == 0.0
    assert output.summary.mean_reciprocal_rank == 0.0
    assert retriever.calls == ()

def test_duplicate_case_ids_are_rejected_before_retrieval() -> None:
    cases = [
        RAGEvalCase(
            case_id="duplicate",
            question="问题一",
            case_type="answerable",
            expected_source_ids=["doc-001"],
        ),
        RAGEvalCase(
            case_id="duplicate",
            question="问题二",
            case_type="answerable",
            expected_source_ids=["doc-002"],
        ),
    ]

    retriever = MockRetriever(
        responses_by_query={}
    )

    with pytest.raises(
        ValueError,
        match="Duplicate case_id",
    ):
        run_retrieval_evaluation(
            cases=cases,
            retriever=retriever,
            k=3,
        )

    assert retriever.calls == ()

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_runner_rejects_invalid_k(
    invalid_k: int,
) -> None:
    retriever = MockRetriever(
        responses_by_query={}
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        run_retrieval_evaluation(
            cases=[],
            retriever=retriever,
            k=invalid_k,
        )

    assert retriever.calls == ()

def test_clock_must_not_move_backwards() -> None:
    case = RAGEvalCase(
        case_id="case-001",
        question="测试问题",
        case_type="answerable",
        expected_source_ids=["doc-001"],
    )

    retriever = MockRetriever(
        responses_by_query={
            "测试问题": [
                make_document(
                    document_id="doc-001",
                    rank=1,
                    score=0.99,
                )
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match="clock must not move backwards",
    ):
        run_retrieval_evaluation(
            cases=[case],
            retriever=retriever,
            k=1,
            clock=make_clock(
                [
                    2.0,
                    1.0,
                ]
            ),
        )