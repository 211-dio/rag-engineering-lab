import pytest

from app.clients.deepseek_client import DeepSeekClient
from app.exceptions import InvalidRequestClientError


def create_client(
    api_key: str = "test-api-key",
    model_name: str = "deepseek-chat",
) -> DeepSeekClient:
    """Create a client without making a real API request."""

    return DeepSeekClient(
        api_key=api_key,
        model_name=model_name,
        base_url="https://api.deepseek.com",
        temperature=0.2,
        max_tokens=2048,
    )


def test_deepseek_client_can_be_created() -> None:
    client = create_client()

    assert client.model_name == "deepseek-chat"


def test_deepseek_reasoner_can_be_created() -> None:
    client = create_client(
        model_name="deepseek-reasoner",
    )

    assert client.model_name == "deepseek-reasoner"


def test_empty_api_key_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="API key must not be empty",
    ):
        create_client(api_key="")


def test_whitespace_api_key_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="API key must not be empty",
    ):
        create_client(api_key="   ")


def test_invalid_model_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported DeepSeek model",
    ):
        create_client(
            model_name="unknown-model",
        )


def test_empty_system_prompt_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="System prompt must not be empty",
    ):
        client.generate(
            system_prompt="",
            user_prompt="什么是RAG？",
            timeout=10,
            json_mode=True,
        )


def test_empty_user_prompt_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="User prompt must not be empty",
    ):
        client.generate(
            system_prompt="你是一名AI助手。",
            user_prompt="",
            timeout=10,
            json_mode=True,
        )


def test_invalid_timeout_is_rejected() -> None:
    client = create_client()

    with pytest.raises(
        InvalidRequestClientError,
        match="Timeout must be greater than zero",
    ):
        client.generate(
            system_prompt="你是一名AI助手。",
            user_prompt="什么是RAG？",
            timeout=0,
            json_mode=True,
        )
