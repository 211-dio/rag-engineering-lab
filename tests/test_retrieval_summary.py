import pytest

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievedDocument,
)
from app.rag.retrieval_summary import (
    build_retrieval_summary,
)

def make_document(
    document_id: str,
    rank: int,
    score: float,
) -> RetrievedDocument:
    return RetrievedDocument(
        document_id=document_id,
        content=f"内容：{document_id}",
        score=score,
        rank=rank,
    )

def test_build_summary_calculates_hit_rate_and_mean_mrr() -> None:
    cases = [
        RAGEvalCase(
            case_id="case-001",
            question="问题一",
            case_type="answerable",
            expected_source_ids=["doc-001"],
        ),
        RAGEvalCase(
            case_id="case-002",
            question="问题二",
            case_type="answerable",
            expected_source_ids=["doc-002"],
        ),
        RAGEvalCase(
            case_id="case-003",
            question="问题三",
            case_type="answerable",
            expected_source_ids=["doc-003"],
        ),
    ]

    documents_by_case = {
        "case-001": [
            make_document("doc-001", 1, 0.98),
        ],
        "case-002": [
            make_document("wrong-001", 1, 0.95),
            make_document("doc-002", 2, 0.90),
        ],
        "case-003": [
            make_document("wrong-002", 1, 0.95),
        ],
    }

    summary = build_retrieval_summary(
        cases=cases,
        retrieved_documents_by_case=documents_by_case,
        k=2,
    )

    assert summary.total_cases == 3
    assert summary.evaluated_cases == 3
    assert summary.hit_count == 2
    assert summary.hit_rate_at_k == pytest.approx(2 / 3)
    assert summary.mean_reciprocal_rank == pytest.approx(
        (1.0 + 0.5 + 0.0) / 3
    )
    assert summary.k == 2

def test_unanswerable_cases_are_excluded_from_metrics() -> None:
    cases = [
        RAGEvalCase(
            case_id="answerable-001",
            question="什么是RAG？",
            case_type="answerable",
            expected_source_ids=["doc-rag"],
        ),
        RAGEvalCase(
            case_id="unknown-001",
            question="未知问题",
            case_type="unanswerable",
            expected_source_ids=[],
            should_refuse=True,
        ),
    ]

    documents_by_case = {
        "answerable-001": [
            make_document("doc-rag", 1, 0.99),
        ],
        "unknown-001": [
            make_document("irrelevant", 1, 0.80),
        ],
    }

    summary = build_retrieval_summary(
        cases=cases,
        retrieved_documents_by_case=documents_by_case,
        k=3,
    )

    assert summary.total_cases == 2
    assert summary.evaluated_cases == 1
    assert summary.hit_count == 1
    assert summary.hit_rate_at_k == 1.0
    assert summary.mean_reciprocal_rank == 1.0

def test_missing_retrieval_results_count_as_misses() -> None:
    cases = [
        RAGEvalCase(
            case_id="case-001",
            question="问题一",
            case_type="answerable",
            expected_source_ids=["doc-001"],
        ),
    ]

    summary = build_retrieval_summary(
        cases=cases,
        retrieved_documents_by_case={},
        k=3,
    )

    assert summary.total_cases == 1
    assert summary.evaluated_cases == 1
    assert summary.hit_count == 0
    assert summary.hit_rate_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0

def test_empty_cases_do_not_divide_by_zero() -> None:
    summary = build_retrieval_summary(
        cases=[],
        retrieved_documents_by_case={},
        k=3,
    )

    assert summary.total_cases == 0
    assert summary.evaluated_cases == 0
    assert summary.hit_count == 0
    assert summary.hit_rate_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0

def test_duplicate_case_ids_are_rejected() -> None:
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

    with pytest.raises(
        ValueError,
        match="Duplicate case_id",
    ):
        build_retrieval_summary(
            cases=cases,
            retrieved_documents_by_case={},
            k=3,
        )

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_summary_k_must_be_positive(
    invalid_k: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        build_retrieval_summary(
            cases=[],
            retrieved_documents_by_case={},
            k=invalid_k,
        )