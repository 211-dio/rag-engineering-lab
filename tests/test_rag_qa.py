from dataclasses import dataclass, field

import pytest

from app.clients.base import (
    ClientTokenUsage,
    LLMResponse,
)
from app.config import Settings
from app.exceptions import SchemaValidationError
from app.rag.qa import (
    answer_question,
    build_context,
    build_rag_prompt,
)
from app.rag.retriever import RetrievalResult
from app.rag.schemas import Chunk

REFUSAL_ANSWER = "知识库中没有足够依据回答该问题。"

@dataclass
class FakeRetriever:
    """Retriever fake that records each call."""

    results: list[RetrievalResult]
    calls: list[dict[str, object]] = field(
        default_factory=list,
        init=False,
    )

    def retrieve(
        self,
        query: str,
        top_k: int,
        min_score: float,
    ) -> list[RetrievalResult]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "min_score": min_score,
            }
        )

        return self.results[:top_k]

class FakeClient:
    """LLM client fake that returns configured content."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0
        self.requests: list[dict[str, object]] = []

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
        self.requests.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "timeout": timeout,
                "json_mode": json_mode,
            }
        )

        return LLMResponse(
            content=self.content,
            model=self.model_name,
            usage=ClientTokenUsage(),
            finish_reason="stop",
        )

def make_settings() -> Settings:
    """Create deterministic settings for RAG tests."""

    return Settings(
        app_env="testing",
        llm_provider="mock",
        model_name="mock-model",
        request_timeout=10,
        max_retries=0,
        retry_base_delay=0,
        retry_max_delay=1,
        _env_file=None,
    )

def make_result(
    *,
    source: str = (
        "data/knowledge/prompt_engineering.md"
    ),
    chunk_id: str = "prompt-1",
    content: str = (
        "结构化输出应定义 JSON Schema，"
        "并使用 Pydantic 校验字段。"
    ),
    score: float = 0.82,
    rank: int = 1,
) -> RetrievalResult:
    """Create one retrieval result."""

    return RetrievalResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="prompt-doc",
            source=source,
            content=content,
            position=0,
        ),
        score=score,
        rank=rank,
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
    assert "prompt_engineering.md" in context
    assert "使用 Pydantic 校验字段" in context

def test_build_context_assigns_ids_in_rank_order() -> None:
    first = make_result(
        chunk_id="chunk-1",
        score=0.91,
        rank=1,
    )
    second = make_result(
        chunk_id="chunk-2",
        score=0.76,
        rank=2,
    )

    context, source_map = build_context(
        [first, second]
    )

    assert "[S1]" in context
    assert "[S2]" in context
    assert source_map["S1"] is first
    assert source_map["S2"] is second

def test_prompt_contains_question_and_context() -> None:
    prompt = build_rag_prompt(
        question="如何校验 JSON？",
        context="[S1]\n使用 Pydantic。",
    )

    assert "如何校验 JSON" in prompt
    assert "使用 Pydantic" in prompt
    assert "不得因为" in prompt
    assert "逐字匹配" in prompt

def test_prompt_rejects_empty_question() -> None:
    with pytest.raises(
        ValueError,
        match="question must not be empty",
    ):
        build_rag_prompt(
            question="   ",
            context="[S1]\n测试内容",
        )

def test_prompt_rejects_empty_context() -> None:
    with pytest.raises(
        ValueError,
        match="context must not be empty",
    ):
        build_rag_prompt(
            question="如何校验 JSON？",
            context="   ",
        )

def test_grounded_answer_succeeds() -> None:
    retriever = FakeRetriever(
        [make_result()]
    )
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
        retriever=retriever,
        client=client,
        settings=make_settings(),
        top_k=2,
        min_score=0.40,
    )

    assert not result.refused
    assert result.reason is None
    assert result.citations == ["S1"]
    assert len(result.sources) == 1
    assert result.sources[0].citation_id == "S1"
    assert result.sources[0].chunk_id == "prompt-1"
    assert result.sources[0].score == pytest.approx(0.82)
    assert result.top_score == pytest.approx(0.82)
    assert result.model == "fake-model"
    assert result.network_attempts == 1

    assert client.calls == 1
    assert client.requests[0]["json_mode"] is True

    assert len(retriever.calls) == 1
    assert retriever.calls[0]["top_k"] == 2
    assert retriever.calls[0]["min_score"] == pytest.approx(
        0.40
    )

def test_default_min_score_is_point_four() -> None:
    retriever = FakeRetriever([])
    client = FakeClient(content="not used")

    answer_question(
        question="公司的年假流程是什么？",
        retriever=retriever,
        client=client,
        settings=make_settings(),
    )

    assert len(retriever.calls) == 1
    assert retriever.calls[0]["top_k"] == 2
    assert retriever.calls[0]["min_score"] == pytest.approx(
        0.40
    )

def test_no_retrieval_result_refuses_without_llm() -> None:
    retriever = FakeRetriever([])
    client = FakeClient(content="not used")

    result = answer_question(
        question="公司的年假流程是什么？",
        retriever=retriever,
        client=client,
        settings=make_settings(),
    )

    assert result.refused
    assert result.answer == REFUSAL_ANSWER
    assert result.reason == "未检索到满足阈值的知识片段"
    assert result.citations == []
    assert result.sources == []
    assert result.top_score is None
    assert result.model is None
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

def test_grounded_answer_requires_citation() -> None:
    client = FakeClient(
        content="""
        {
          "answer": "可以使用 Pydantic 校验字段。",
          "citations": [],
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

def test_citations_are_normalized_and_deduplicated(
) -> None:
    client = FakeClient(
        content="""
        {
          "answer": "可以使用 Pydantic 校验字段。[S1]",
          "citations": ["s1", " S1 ", "s1"],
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
    )

    assert result.citations == ["S1"]
    assert len(result.sources) == 1
    assert result.sources[0].citation_id == "S1"

def test_model_can_refuse_with_retrieved_context() -> None:
    client = FakeClient(
        content=f"""
        {{
          "answer": "{REFUSAL_ANSWER}",
          "citations": [],
          "refused": true,
          "reason": "知识片段不足"
        }}
        """
    )

    result = answer_question(
        question="公司的服务器数量是多少？",
        retriever=FakeRetriever(
            [make_result()]
        ),
        client=client,
        settings=make_settings(),
    )

    assert result.refused
    assert result.answer == REFUSAL_ANSWER
    assert result.reason == "知识片段不足"
    assert result.citations == []
    assert result.sources == []
    assert result.top_score == pytest.approx(0.82)
    assert result.model == "fake-model"
    assert result.network_attempts == 1
    assert client.calls == 1

def test_nonstandard_refusal_text_is_rejected() -> None:
    client = FakeClient(
        content="""
        {
          "answer": "我不知道。",
          "citations": [],
          "refused": true,
          "reason": "知识片段不足"
        }
        """
    )

    with pytest.raises(
        SchemaValidationError,
        match="does not match schema",
    ):
        answer_question(
            question="公司的服务器数量是多少？",
            retriever=FakeRetriever(
                [make_result()]
            ),
            client=client,
            settings=make_settings(),
        )

def test_refusal_with_citation_is_rejected() -> None:
    client = FakeClient(
        content=f"""
        {{
          "answer": "{REFUSAL_ANSWER}",
          "citations": ["S1"],
          "refused": true,
          "reason": "知识片段不足"
        }}
        """
    )

    with pytest.raises(
        SchemaValidationError,
        match="does not match schema",
    ):
        answer_question(
            question="公司的服务器数量是多少？",
            retriever=FakeRetriever(
                [make_result()]
            ),
            client=client,
            settings=make_settings(),
        )

def test_refusal_requires_reason() -> None:
    client = FakeClient(
        content=f"""
        {{
          "answer": "{REFUSAL_ANSWER}",
          "citations": [],
          "refused": true,
          "reason": null
        }}
        """
    )

    with pytest.raises(
        SchemaValidationError,
        match="does not match schema",
    ):
        answer_question(
            question="公司的服务器数量是多少？",
            retriever=FakeRetriever(
                [make_result()]
            ),
            client=client,
            settings=make_settings(),
        )