import pytest

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievedDocument,
)
from app.rag.eval_service import (
    build_retrieval_eval_result,
)

def make_case(
    expected_source_ids: list[str] | None = None,
) -> RAGEvalCase:
    return RAGEvalCase(
        case_id="case-001",
        question="什么是 RAG？",
        case_type="answerable",
        expected_source_ids=(
            expected_source_ids
            if expected_source_ids is not None
            else ["doc-rag"]
        ),
    )

def make_document(
    document_id: str,
    rank: int,
    score: float,
) -> RetrievedDocument:
    return RetrievedDocument(
        document_id=document_id,
        content=f"文档内容：{document_id}",
        score=score,
        rank=rank,
    )

def test_build_result_when_first_document_matches() -> None:
    result = build_retrieval_eval_result(
        case=make_case(),
        documents=[
            make_document(
                document_id="doc-rag",
                rank=1,
                score=0.98,
            ),
            make_document(
                document_id="doc-other",
                rank=2,
                score=0.90,
            ),
        ],
        k=2,
        latency_ms=25.5,
        total_tokens=0,
    )

    assert result.case_id == "case-001"
    assert result.hit_at_k is True
    assert result.reciprocal_rank == 1.0

    assert len(result.retrieved_documents) == 2
    assert (
        result.retrieved_documents[0].document_id
        == "doc-rag"
    )

    assert result.latency_ms == 25.5
    assert result.total_tokens == 0
    assert result.answer is None
    assert result.error is None

def test_build_result_when_expected_document_is_second() -> None:
    result = build_retrieval_eval_result(
        case=make_case(),
        documents=[
            make_document(
                document_id="doc-other",
                rank=1,
                score=0.98,
            ),
            make_document(
                document_id="doc-rag",
                rank=2,
                score=0.90,
            ),
        ],
        k=2,
    )

    assert result.hit_at_k is True
    assert result.reciprocal_rank == 0.5

def test_document_rank_controls_evaluation_order() -> None:
    result = build_retrieval_eval_result(
        case=make_case(),
        documents=[
            make_document(
                document_id="doc-rag",
                rank=2,
                score=0.90,
            ),
            make_document(
                document_id="doc-other",
                rank=1,
                score=0.98,
            ),
        ],
        k=1,
    )

    assert (
        result.retrieved_documents[0].document_id
        == "doc-other"
    )
    assert (
        result.retrieved_documents[1].document_id
        == "doc-rag"
    )

    assert result.hit_at_k is False
    assert result.reciprocal_rank == 0.5

def test_missing_expected_document_is_a_miss() -> None:
    result = build_retrieval_eval_result(
        case=make_case(),
        documents=[
            make_document(
                document_id="doc-other",
                rank=1,
                score=0.95,
            )
        ],
        k=3,
    )

    assert result.hit_at_k is False
    assert result.reciprocal_rank == 0.0

def test_empty_documents_are_supported() -> None:
    result = build_retrieval_eval_result(
        case=make_case(),
        documents=[],
        k=3,
    )

    assert result.retrieved_documents == []
    assert result.hit_at_k is False
    assert result.reciprocal_rank == 0.0
    assert result.error is None

def test_unanswerable_case_has_zero_retrieval_metrics() -> None:
    case = RAGEvalCase(
        case_id="unknown-001",
        question="知识库中不存在的问题",
        case_type="unanswerable",
        expected_source_ids=[],
        should_refuse=True,
    )

    result = build_retrieval_eval_result(
        case=case,
        documents=[
            make_document(
                document_id="doc-other",
                rank=1,
                score=0.70,
            )
        ],
        k=3,
    )

    assert result.case_type == "unanswerable"
    assert result.hit_at_k is False
    assert result.reciprocal_rank == 0.0

    # 当前仅执行检索评测，尚未执行生成。
    assert result.is_refusal is False
    assert result.is_grounded is False

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_k_must_be_positive(
    invalid_k: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        build_retrieval_eval_result(
            case=make_case(),
            documents=[],
            k=invalid_k,
        )

def test_negative_latency_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="latency_ms must not be negative",
    ):
        build_retrieval_eval_result(
            case=make_case(),
            documents=[],
            k=3,
            latency_ms=-1,
        )

def test_negative_tokens_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="total_tokens must not be negative",
    ):
        build_retrieval_eval_result(
            case=make_case(),
            documents=[],
            k=3,
            total_tokens=-1,
        )