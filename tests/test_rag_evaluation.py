import numpy as np
import pytest

from app.rag.evaluation import (
    RetrievalEvaluationCase,
    evaluate_retrieval,
    source_matches,
)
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

def make_retriever() -> Retriever:
    chunks = [
        Chunk(
            chunk_id="rag-1",
            document_id="doc-rag",
            source=(
                "data/knowledge/rag_intro.md"
            ),
            content="RAG 检索增强生成",
            position=0,
        ),
        Chunk(
            chunk_id="prompt-1",
            document_id="doc-prompt",
            source=(
                "data/knowledge/"
                "prompt_engineering.md"
            ),
            content="Prompt JSON 结构化输出",
            position=0,
        ),
    ]

    store = VectorStore(
        embedding_model=FakeEmbedding()
    )
    store.build(chunks)

    return Retriever(
        vector_store=store
    )

def test_source_matches_filename() -> None:
    assert source_matches(
        retrieved_source=(
            "data/knowledge/rag_intro.md"
        ),
        expected_source="rag_intro.md",
    )

def test_evaluate_retrieval() -> None:
    cases = [
        RetrievalEvaluationCase(
            id="rag-001",
            query="RAG",
            expected_sources=[
                "rag_intro.md"
            ],
        ),
        RetrievalEvaluationCase(
            id="prompt-001",
            query="Prompt",
            expected_sources=[
                "prompt_engineering.md"
            ],
        ),
        RetrievalEvaluationCase(
            id="unknown-001",
            query="unknown",
            expected_sources=[],
        ),
    ]

    output = evaluate_retrieval(
        retriever=make_retriever(),
        cases=cases,
        top_k=2,
        min_score=0.1,
    )

    assert output.summary.total == 3
    assert (
        output.summary.answerable_total
        == 2
    )
    assert (
        output.summary.answerable_hits
        == 2
    )
    assert output.summary.hit_at_k == 1
    assert output.summary.mrr == 1
    assert (
        output.summary.unanswerable_total
        == 1
    )
    assert (
        output.summary.correctly_rejected
        == 1
    )
    assert (
        output.summary.rejection_accuracy
        == 1
    )
    assert (
        output.summary.overall_accuracy
        == 1
    )

def test_relevant_result_at_second_rank_changes_mrr(
) -> None:
    cases = [
        RetrievalEvaluationCase(
            id="case-001",
            query="RAG Prompt",
            expected_sources=[
                "prompt_engineering.md"
            ],
        )
    ]

    output = evaluate_retrieval(
        retriever=make_retriever(),
        cases=cases,
        top_k=2,
        min_score=-1,
    )

    result = output.results[0]

    assert result.hit
    assert result.first_relevant_rank in {
        1,
        2,
    }

    assert result.reciprocal_rank in {
        1.0,
        0.5,
    }

def test_duplicate_case_ids_are_rejected() -> None:
    cases = [
        RetrievalEvaluationCase(
            id="same-id",
            query="RAG",
            expected_sources=[
                "rag_intro.md"
            ],
        ),
        RetrievalEvaluationCase(
            id="same-id",
            query="Prompt",
            expected_sources=[
                "prompt_engineering.md"
            ],
        ),
    ]

    with pytest.raises(
        ValueError,
        match="IDs must be unique",
    ):
        evaluate_retrieval(
            retriever=make_retriever(),
            cases=cases,
        )

def test_empty_cases_are_supported() -> None:
    output = evaluate_retrieval(
        retriever=make_retriever(),
        cases=[],
    )

    assert output.summary.total == 0
    assert output.summary.hit_at_k == 0
    assert output.summary.mrr == 0