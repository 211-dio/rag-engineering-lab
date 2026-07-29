import numpy as np
import pytest

from app.rag.retriever import Retriever
from app.rag.schemas import Chunk
from app.rag.vector_store import VectorStore

class FakeEmbedding:
    @property
    def model_name(self) -> str:
        return "fake-embedding"

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        return np.asarray(
            [
                self._embed(text)
                for text in texts
            ],
            dtype=np.float32,
        )

    def embed_query(
        self,
        text: str,
    ) -> np.ndarray:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        lowered = text.lower()

        vector = np.asarray(
            [
                lowered.count("rag"),
                lowered.count("prompt"),
                lowered.count("agent"),
            ],
            dtype=np.float32,
        )

        norm = np.linalg.norm(vector)

        if norm:
            return vector / norm

        return vector

def make_store() -> VectorStore:
    chunks = [
        Chunk(
            chunk_id="rag-1",
            document_id="doc-rag",
            source="knowledge/rag.md",
            content="RAG 检索增强生成",
            position=0,
            metadata={
                "filename": "rag.md",
                "department": "ai",
            },
        ),
        Chunk(
            chunk_id="rag-2",
            document_id="doc-rag",
            source="knowledge/rag.md",
            content="RAG 外部知识",
            position=1,
            metadata={
                "filename": "rag.md",
                "department": "ai",
            },
        ),
        Chunk(
            chunk_id="prompt-1",
            document_id="doc-prompt",
            source="knowledge/prompt.md",
            content="Prompt 结构化输出",
            position=0,
            metadata={
                "filename": "prompt.md",
                "department": "platform",
            },
        ),
        Chunk(
            chunk_id="agent-1",
            document_id="doc-agent",
            source="knowledge/agent.md",
            content="Agent 工具调用",
            position=0,
            metadata={
                "filename": "agent.md",
                "department": "ai",
            },
        ),
    ]

    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(chunks)

    return store

def test_retrieve_returns_ranked_results() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="RAG",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].chunk.source.endswith(
        "rag.md"
    )
    assert results[0].score > 0

def test_score_threshold_filters_results() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="RAG",
        top_k=3,
        min_score=0.9,
    )

    assert results
    assert all(
        result.score >= 0.9
        for result in results
    )

def test_high_threshold_can_reject_query() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="unknown content",
        top_k=3,
        min_score=0.1,
    )

    assert results == []

def test_metadata_filter() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="Prompt",
        top_k=3,
        min_score=-1,
        metadata_filter={
            "department": "platform",
        },
    )

    assert len(results) == 1
    assert (
        results[0].chunk.metadata[
            "department"
        ]
        == "platform"
    )

def test_source_deduplication() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="RAG",
        top_k=3,
        min_score=-1,
        deduplicate_sources=True,
    )

    rag_results = [
        result
        for result in results
        if result.chunk.source.endswith(
            "rag.md"
        )
    ]

    assert len(rag_results) == 1

def test_source_deduplication_can_be_disabled() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    results = retriever.retrieve(
        query="RAG",
        top_k=4,
        min_score=-1,
        deduplicate_sources=False,
    )

    rag_results = [
        result
        for result in results
        if result.chunk.source.endswith(
            "rag.md"
        )
    ]

    assert len(rag_results) == 2

def test_empty_query_is_rejected() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    with pytest.raises(ValueError):
        retriever.retrieve("   ")

def test_invalid_top_k_is_rejected() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            query="RAG",
            top_k=0,
        )

def test_invalid_min_score_is_rejected() -> None:
    retriever = Retriever(
        vector_store=make_store()
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            query="RAG",
            min_score=2,
        )