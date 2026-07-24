from pathlib import Path

import numpy as np
import pytest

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
            vector = vector / norm

        return vector

def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="chunk-rag",
            document_id="doc-1",
            source="rag.md",
            content="RAG 使用外部知识进行检索。",
            position=0,
        ),
        Chunk(
            chunk_id="chunk-prompt",
            document_id="doc-2",
            source="prompt.md",
            content="Prompt 用于控制模型输出。",
            position=0,
        ),
        Chunk(
            chunk_id="chunk-agent",
            document_id="doc-3",
            source="agent.md",
            content="Agent 可以调用外部工具。",
            position=0,
        ),
    ]

def test_build_vector_store() -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )

    store.build(make_chunks())

    assert len(store.chunks) == 3
    assert store.embeddings.shape == (3, 3)

def test_search_returns_relevant_chunk() -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(make_chunks())

    results = store.search(
        query="什么是 RAG",
        top_k=2,
    )

    assert len(results) == 2
    assert (
        results[0].chunk.chunk_id
        == "chunk-rag"
    )
    assert results[0].score > 0

def test_search_limits_top_k() -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(make_chunks())

    results = store.search(
        query="RAG",
        top_k=100,
    )

    assert len(results) == 3

def test_empty_query_is_rejected() -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(make_chunks())

    with pytest.raises(ValueError):
        store.search("   ")

def test_empty_chunks_are_rejected() -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )

    with pytest.raises(ValueError):
        store.build([])

def test_vector_store_can_be_saved_and_loaded(
    tmp_path: Path,
) -> None:
    embedding = FakeEmbedding()

    store = VectorStore(
        embedding_model=embedding
    )
    store.build(make_chunks())
    store.save(tmp_path)

    loaded = VectorStore.load(
        directory=tmp_path,
        embedding_model=embedding,
    )

    assert len(loaded.chunks) == 3

    assert np.allclose(
        loaded.embeddings,
        store.embeddings,
    )

    results = loaded.search(
        query="Prompt",
        top_k=1,
    )

    assert (
        results[0].chunk.chunk_id
        == "chunk-prompt"
    )

def test_loading_with_wrong_model_is_rejected(
    tmp_path: Path,
) -> None:
    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(make_chunks())
    store.save(tmp_path)

    class OtherEmbedding(FakeEmbedding):
        @property
        def model_name(self) -> str:
            return "other-model"

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        VectorStore.load(
            directory=tmp_path,
            embedding_model=OtherEmbedding(),
        )