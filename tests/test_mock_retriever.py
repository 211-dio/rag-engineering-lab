import pytest

from app.rag.eval_models import RetrievedDocument
from app.rag.retrievers import (
    MockRetriever,
    Retriever,
)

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

def make_retriever() -> MockRetriever:
    return MockRetriever(
        responses_by_query={
            "什么是 RAG？": [
                make_document(
                    document_id="doc-rag",
                    rank=1,
                    score=0.98,
                ),
                make_document(
                    document_id="doc-retrieval",
                    rank=2,
                    score=0.90,
                ),
                make_document(
                    document_id="doc-agent",
                    rank=3,
                    score=0.75,
                ),
            ]
        }
    )

def test_mock_retriever_matches_protocol() -> None:
    retriever = make_retriever()

    assert isinstance(retriever, MockRetriever)

    protocol_retriever: Retriever = retriever

    assert protocol_retriever is retriever

def test_retrieve_returns_top_k_documents() -> None:
    retriever = make_retriever()

    documents = retriever.retrieve(
        query="什么是 RAG？",
        k=2,
    )

    assert len(documents) == 2

    assert [
        document.document_id
        for document in documents
    ] == [
        "doc-rag",
        "doc-retrieval",
    ]

def test_documents_are_sorted_by_rank() -> None:
    retriever = MockRetriever(
        responses_by_query={
            "测试问题": [
                make_document(
                    document_id="doc-second",
                    rank=2,
                    score=0.80,
                ),
                make_document(
                    document_id="doc-first",
                    rank=1,
                    score=0.90,
                ),
            ]
        }
    )

    documents = retriever.retrieve(
        query="测试问题",
        k=2,
    )

    assert [
        document.document_id
        for document in documents
    ] == [
        "doc-first",
        "doc-second",
    ]

def test_unknown_query_returns_empty_list() -> None:
    retriever = make_retriever()

    documents = retriever.retrieve(
        query="知识库中不存在的问题",
        k=3,
    )

    assert documents == []

def test_query_whitespace_is_stripped() -> None:
    retriever = make_retriever()

    documents = retriever.retrieve(
        query="  什么是 RAG？  ",
        k=1,
    )

    assert len(documents) == 1
    assert documents[0].document_id == "doc-rag"

def test_retrieval_call_is_recorded() -> None:
    retriever = make_retriever()

    retriever.retrieve(
        query="什么是 RAG？",
        k=2,
    )

    assert retriever.calls == (
        ("什么是 RAG？", 2),
    )

def test_multiple_calls_are_recorded_in_order() -> None:
    retriever = make_retriever()

    retriever.retrieve(
        query="什么是 RAG？",
        k=1,
    )

    retriever.retrieve(
        query="未知问题",
        k=3,
    )

    assert retriever.calls == (
        ("什么是 RAG？", 1),
        ("未知问题", 3),
    )

def test_returned_documents_do_not_modify_internal_data() -> None:
    retriever = make_retriever()

    first_result = retriever.retrieve(
        query="什么是 RAG？",
        k=1,
    )

    first_result[0].content = "被调用方修改"

    second_result = retriever.retrieve(
        query="什么是 RAG？",
        k=1,
    )

    assert (
        second_result[0].content
        == "文档内容：doc-rag"
    )

def test_empty_query_is_rejected() -> None:
    retriever = make_retriever()

    with pytest.raises(
        ValueError,
        match="query must not be empty",
    ):
        retriever.retrieve(
            query="   ",
            k=3,
        )

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_invalid_k_is_rejected(
    invalid_k: int,
) -> None:
    retriever = make_retriever()

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        retriever.retrieve(
            query="什么是 RAG？",
            k=invalid_k,
        )

def test_empty_configured_query_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="must not be empty",
    ):
        MockRetriever(
            responses_by_query={
                "   ": [],
            }
        )