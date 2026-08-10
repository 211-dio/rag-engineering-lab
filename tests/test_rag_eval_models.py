import pytest
from pydantic import ValidationError

from app.rag.eval_models import (
    RAGEvalCase,
    RAGEvalResult,
    RetrievedDocument,
)

def test_rag_eval_case_is_valid() -> None:
    case = RAGEvalCase(
        case_id="basic-001",
        question="什么是RAG？",
        case_type="answerable",
        expected_source_ids=["doc-rag-001"],
        should_refuse=False,
        tags=["basic"],
    )

    assert case.case_id == "basic-001"
    assert case.expected_source_ids == ["doc-rag-001"]

def test_unanswerable_case_can_have_no_expected_source() -> None:
    case = RAGEvalCase(
        case_id="unknown-001",
        question="公司明年的收入是多少？",
        case_type="unanswerable",
        should_refuse=True,
    )

    assert case.expected_source_ids == []
    assert case.should_refuse is True

def test_invalid_case_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RAGEvalCase(
            case_id="bad-001",
            question="测试问题",
            case_type="unknown",
        )

def test_retrieved_document_is_valid() -> None:
    document = RetrievedDocument(
        document_id="doc-001",
        content="RAG 是检索增强生成。",
        score=0.92,
        rank=1,
    )

    assert document.document_id == "doc-001"
    assert document.rank == 1

def test_retrieved_document_rank_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        RetrievedDocument(
            document_id="doc-001",
            content="测试内容",
            score=0.92,
            rank=0,
        )

def test_rag_eval_result_is_valid() -> None:
    result = RAGEvalResult(
        case_id="basic-001",
        question="什么是RAG？",
        case_type="answerable",
        retrieved_documents=[
            RetrievedDocument(
                document_id="doc-rag-001",
                content="RAG 是检索增强生成。",
                score=0.95,
                rank=1,
            )
        ],
        answer="RAG 是检索增强生成。",
        hit_at_k=True,
        reciprocal_rank=1.0,
        is_refusal=False,
        is_grounded=True,
        latency_ms=120.5,
        total_tokens=100,
    )

    assert result.hit_at_k is True
    assert result.reciprocal_rank == 1.0
    assert result.is_grounded is True

def test_reciprocal_rank_must_be_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        RAGEvalResult(
            case_id="basic-001",
            question="测试问题",
            reciprocal_rank=1.5,
        )