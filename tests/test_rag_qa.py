from dataclasses import dataclass

import pytest

from app.clients.base import (
    ClientTokenUsage,
    LLMResponse,
)
from app.config import Settings
from app.exceptions import (
    SchemaValidationError,
)
from app.rag.qa import (
    answer_question,
    build_context,
    build_rag_prompt,
)
from app.rag.retriever import RetrievalResult
from app.rag.schemas import Chunk

@dataclass
class FakeRetriever:
    results: list[RetrievalResult]

    def retrieve(
        self,
        query: str,
        top_k: int,
        min_score: float,
    ) -> list[RetrievalResult]:
        return self.results[:top_k]

class FakeClient:
    def __init__(
        self,
        content: str,
    ) -> None:
        self.content = content
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1

        return LLMResponse(
            content=self.content,
            model=self.model_name,
            usage=ClientTokenUsage(),
            finish_reason="stop",
        )

def make_settings() -> Settings:
    return Settings(
        app_env="testing",
        llm_provider="mock",
        model_name="mock-model",
        max_retries=0,
        retry_base_delay=0,
        retry_max_delay=1,
        _env_file=None,
    )

def make_result() -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id="prompt-1",
            document_id="prompt-doc",
            source=(
                "data/knowledge/"
                "prompt_engineering.md"
            ),
            content=(
                "结构化输出应定义 JSON Schema，"
                "并使用 Pydantic 校验字段。"
            ),
            position=0,
        ),
        score=0.82,
        rank=1,
    )

def test_build_context_assigns_source_ids() -> None:
    context, source_map = build_context(
        [make_result()]
    )

    assert "[S1]" in context
    assert "S1" in source_map
    assert (
        source_map["S1"].chunk.chunk_id
        == "prompt-1"
    )

def test_prompt_contains_question_and_context(
) -> None:
    prompt = build_rag_prompt(
        question="如何校验 JSON？",
        context="[S1]\n使用 Pydantic。",
    )

    assert "如何校验 JSON" in prompt
    assert "使用 Pydantic" in prompt

def test_grounded_answer_succeeds() -> None:
    client = FakeClient(
        content="""
        {
          "answer": "可以使用 Pydantic 校验字段。[S1]",
          "citations": ["S1"],
          "refused": false,
          "reason": null
        }
        """
    )

    result = answer_question(
        question="如何校验 JSON？",
        retriever=FakeRetriever(
            [make_result()]
        ),
        client=client,
        settings=make_settings(),
        top_k=2,
        min_score=0.45,
    )

    assert not result.refused
    assert result.citations == ["S1"]
    assert len(result.sources) == 1
    assert client.calls == 1

def test_no_retrieval_result_refuses_without_llm(
) -> None:
    client = FakeClient(
        content="not used"
    )

    result = answer_question(
        question="公司的年假流程是什么？",
        retriever=FakeRetriever([]),
        client=client,
        settings=make_settings(),
    )

    assert result.refused
    assert result.sources == []
    assert result.network_attempts == 0
    assert client.calls == 0

def test_unknown_citation_is_rejected() -> None:
    client = FakeClient(
        content="""
        {
          "answer": "这是答案。[S9]",
          "citations": ["S9"],
          "refused": false,
          "reason": null
        }
        """
    )

    with pytest.raises(
        SchemaValidationError,
        match="unknown citations",
    ):
        answer_question(
            question="如何校验 JSON？",
            retriever=FakeRetriever(
                [make_result()]
            ),
            client=client,
            settings=make_settings(),
        )

def test_missing_marker_is_rejected() -> None:
    client = FakeClient(
        content="""
        {
          "answer": "这是一个没有引用标记的答案。",
          "citations": ["S1"],
          "refused": false,
          "reason": null
        }
        """
    )

    with pytest.raises(
        SchemaValidationError,
        match="does not match schema",
    ):
        answer_question(
            question="如何校验 JSON？",
            retriever=FakeRetriever(
                [make_result()]
            ),
            client=client,
            settings=make_settings(),
        )