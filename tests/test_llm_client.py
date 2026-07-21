from unittest.mock import MagicMock

import pytest

from app.clients.base import (
    ClientTokenUsage,
    LLMResponse,
)
from app.clients.mock_client import (
    MockLLMClient,
)
from app.exceptions import (
    InvalidRequestClientError,
)

def test_llm_response_is_normalized() -> None:
    response = LLMResponse(
        content='{"answer": "测试回答"}',
        model="mock-model",
        usage=ClientTokenUsage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
        finish_reason="stop",
    )

    assert response.content == (
        '{"answer": "测试回答"}'
    )
    assert response.model == "mock-model"
    assert response.usage.total_tokens == 30
    assert response.finish_reason == "stop"

def test_mock_client_implements_generate() -> None:
    client = MockLLMClient()

    response = client.generate(
        system_prompt="系统提示",
        user_prompt="普通问题",
        timeout=10,
        json_mode=True,
    )

    assert isinstance(response, LLMResponse)
    assert response.model == "mock-model"
    assert response.content
    assert response.usage.total_tokens == 160

def test_mock_client_rejects_empty_system_prompt() -> None:
    client = MockLLMClient()

    with pytest.raises(
        InvalidRequestClientError,
        match="System prompt must not be empty",
    ):
        client.generate(
            system_prompt="",
            user_prompt="普通问题",
            timeout=10,
        )

def test_mock_client_rejects_empty_user_prompt() -> None:
    client = MockLLMClient()

    with pytest.raises(
        InvalidRequestClientError,
        match="User prompt must not be empty",
    ):
        client.generate(
            system_prompt="系统提示",
            user_prompt="",
            timeout=10,
        )

def test_mock_client_rejects_invalid_timeout() -> None:
    client = MockLLMClient()

    with pytest.raises(
        InvalidRequestClientError,
        match="Timeout must be greater than zero",
    ):
        client.generate(
            system_prompt="系统提示",
            user_prompt="普通问题",
            timeout=0,
        )

def test_mock_client_returns_different_result_after_repair() -> None:
    client = MockLLMClient()

    first_response = client.generate(
        system_prompt="系统提示",
        user_prompt="测试 [INVALID_JSON]",
        timeout=10,
        json_mode=True,
    )

    repair_response = client.generate(
        system_prompt="系统提示",
        user_prompt=(
            "上一次输出未通过校验 "
            "测试 [INVALID_JSON]"
        ),
        timeout=10,
        json_mode=True,
    )

    assert first_response.content != (
        repair_response.content
    )
    assert repair_response.content

def test_mock_client_retry_scenario() -> None:
    client = MockLLMClient()

    with pytest.raises(Exception):
        client.generate(
            system_prompt="系统提示",
            user_prompt="测试 [TRANSIENT]",
            timeout=10,
            json_mode=True,
        )