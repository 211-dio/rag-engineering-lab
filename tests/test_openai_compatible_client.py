from unittest.mock import MagicMock

import pytest

from app.clients.base import LLMResponse
from app.clients.openai_compatible_client import (
    OpenAICompatibleClient,
)
from app.exceptions import (
    InvalidRequestClientError,
)

def create_client() -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        api_key="test-api-key",
        model_name="test-model",
        base_url="https://example.com/v1",
    )

def build_response() -> MagicMock:
    response = MagicMock()

    response.model = "test-model"

    response.choices = [
        MagicMock(
            message=MagicMock(
                content="测试回答",
            ),
            finish_reason="stop",
        )
    ]

    response.usage = MagicMock(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
    )

    return response

def test_client_can_be_created() -> None:
    client = create_client()

    assert client.model_name == "test-model"

def test_generate_uses_unified_signature() -> None:
    client = create_client()

    mock_create = MagicMock(
        return_value=build_response()
    )

    client._client.chat.completions.create = (
        mock_create
    )

    response = client.generate(
        system_prompt="系统提示",
        user_prompt="用户问题",
        timeout=10,
        json_mode=True,
    )

    assert isinstance(response, LLMResponse)
    assert response.content == "测试回答"
    assert response.model == "test-model"
    assert response.usage.total_tokens == 30

    mock_create.assert_called_once()

    request = mock_create.call_args.kwargs

    assert request["model"] == "test-model"
    assert request["timeout"] == 10
    assert request["response_format"] == {
        "type": "json_object"
    }

    assert request["messages"] == [
        {
            "role": "system",
            "content": "系统提示",
        },
        {
            "role": "user",
            "content": "用户问题",
        },
    ]

def test_empty_system_prompt_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="System prompt must not be empty",
    ):
        client.generate(
            system_prompt="",
            user_prompt="用户问题",
            timeout=10,
        )

def test_empty_user_prompt_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="User prompt must not be empty",
    ):
        client.generate(
            system_prompt="系统提示",
            user_prompt="",
            timeout=10,
        )

def test_invalid_timeout_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="Timeout must be greater than zero",
    ):
        client.generate(
            system_prompt="系统提示",
            user_prompt="用户问题",
            timeout=0,
        )