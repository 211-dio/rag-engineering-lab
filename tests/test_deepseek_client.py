import pytest

from app.clients.deepseek_client import (
    DeepSeekClient,
)
from app.exceptions import (
    InvalidRequestClientError,
)

def test_deepseek_client_can_be_created() -> None:
    client = DeepSeekClient(
        api_key="test-api-key",
        model_name="deepseek-chat",
    )

    assert client.model_name == "deepseek-chat"

def test_deepseek_reasoner_can_be_created() -> None:
    client = DeepSeekClient(
        api_key="test-api-key",
        model_name="deepseek-reasoner",
    )

    assert (
        client.model_name
        == "deepseek-reasoner"
    )

def test_empty_api_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        DeepSeekClient(
            api_key="",
            model_name="deepseek-chat",
        )

def test_invalid_model_is_rejected() -> None:
    with pytest.raises(ValueError):
        DeepSeekClient(
            api_key="test-api-key",
            model_name="unknown-model",
        )

def test_empty_prompt_is_rejected() -> None:
    client = DeepSeekClient(
        api_key="test-api-key",
        model_name="deepseek-chat",
    )

    with pytest.raises(
        InvalidRequestClientError
    ):
        client.generate(
            prompt="",
            timeout=60,
        )

def test_invalid_timeout_is_rejected() -> None:
    client = DeepSeekClient(
        api_key="test-api-key",
        model_name="deepseek-chat",
    )

    with pytest.raises(
        InvalidRequestClientError
    ):
        client.generate(
            prompt="test",
            timeout=0,
        )