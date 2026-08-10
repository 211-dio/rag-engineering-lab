import pytest

from app.rag.eval_models import RetrievedDocument
from app.rag.retrieval_metrics import (
    evaluate_retrieval,
    hit_at_k,
    reciprocal_rank,
)

def make_documents() -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            document_id="doc-wrong-001",
            content="无关内容",
            score=0.95,
            rank=1,
        ),
        RetrievedDocument(
            document_id="doc-rag-001",
            content="RAG 是检索增强生成。",
            score=0.90,
            rank=2,
        ),
        RetrievedDocument(
            document_id="doc-wrong-002",
            content="另一条无关内容",
            score=0.80,
            rank=3,
        ),
    ]

def test_hit_at_k_returns_true_when_expected_document_is_in_top_k() -> None:
    documents = make_documents()

    assert hit_at_k(
        documents=documents,
        expected_source_ids=["doc-rag-001"],
        k=2,
    ) is True

def test_hit_at_k_returns_false_when_expected_document_is_outside_top_k() -> None:
    documents = make_documents()

    assert hit_at_k(
        documents=documents,
        expected_source_ids=["doc-rag-001"],
        k=1,
    ) is False

def test_hit_at_k_returns_false_when_document_is_not_retrieved() -> None:
    documents = make_documents()

    assert hit_at_k(
        documents=documents,
        expected_source_ids=["doc-missing-001"],
        k=3,
    ) is False

def test_hit_at_k_supports_multiple_expected_documents() -> None:
    documents = make_documents()

    assert hit_at_k(
        documents=documents,
        expected_source_ids=[
            "doc-missing-001",
            "doc-rag-001",
        ],
        k=2,
    ) is True

def test_reciprocal_rank_returns_one_for_first_result() -> None:
    documents = [
        RetrievedDocument(
            document_id="doc-rag-001",
            content="正确内容",
            score=0.99,
            rank=1,
        )
    ]

    assert reciprocal_rank(
        documents=documents,
        expected_source_ids=["doc-rag-001"],
    ) == 1.0

def test_reciprocal_rank_returns_reciprocal_of_first_match_rank() -> None:
    documents = make_documents()

    assert reciprocal_rank(
        documents=documents,
        expected_source_ids=["doc-rag-001"],
    ) == 0.5

def test_reciprocal_rank_uses_first_matching_document() -> None:
    documents = [
        RetrievedDocument(
            document_id="doc-rag-001",
            content="正确内容一",
            score=0.95,
            rank=1,
        ),
        RetrievedDocument(
            document_id="doc-rag-002",
            content="正确内容二",
            score=0.90,
            rank=2,
        ),
    ]

    assert reciprocal_rank(
        documents=documents,
        expected_source_ids=[
            "doc-rag-001",
            "doc-rag-002",
        ],
    ) == 1.0

def test_reciprocal_rank_returns_zero_when_not_matched() -> None:
    documents = make_documents()

    assert reciprocal_rank(
        documents=documents,
        expected_source_ids=["doc-missing-001"],
    ) == 0.0

def test_empty_expected_sources_return_zero_metrics() -> None:
    documents = make_documents()

    hit, mrr = evaluate_retrieval(
        documents=documents,
        expected_source_ids=[],
        k=3,
    )

    assert hit is False
    assert mrr == 0.0

def test_empty_documents_return_zero_metrics() -> None:
    hit, mrr = evaluate_retrieval(
        documents=[],
        expected_source_ids=["doc-rag-001"],
        k=3,
    )

    assert hit is False
    assert mrr == 0.0

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_k_must_be_positive(invalid_k: int) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        hit_at_k(
            documents=[],
            expected_source_ids=["doc-rag-001"],
            k=invalid_k,
        )