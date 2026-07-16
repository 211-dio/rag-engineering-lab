import pytest

from app.llm_client import (
    LLMClientError,
    MockLLMClient,
)

def test_chat_returns_response() -> None:
    client = MockLLMClient(model="test-model")

    messages = [
        {
            "role": "user",
            "content": "什么是RAG？",
        }
    ]

    response = client.chat(messages)

    assert response.model == "test-model"
    assert "什么是RAG" in response.content
    assert response.elapsed_seconds >= 0
    assert response.metadata["provider"] == "mock"

def test_chat_rejects_empty_messages() -> None:
    client = MockLLMClient()

    with pytest.raises(
        LLMClientError,
        match="messages不能为空",
    ):
        client.chat([])

def test_chat_rejects_invalid_role() -> None:
    client = MockLLMClient()

    messages = [
        {
            "role": "invalid-role",
            "content": "测试内容",
        }
    ]

    with pytest.raises(
        LLMClientError,
        match="role不合法",
    ):
        client.chat(messages)

def test_chat_rejects_empty_content() -> None:
    client = MockLLMClient()

    messages = [
        {
            "role": "user",
            "content": "   ",
        }
    ]

    with pytest.raises(
        LLMClientError,
        match="content不能为空",
    ):
        client.chat(messages)