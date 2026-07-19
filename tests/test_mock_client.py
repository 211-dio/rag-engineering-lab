import pytest

from app.clients.mock_client import (
    MockLLMClient,
)
from app.exceptions import (
    InvalidRequestClientError,
)

def test_mock_client_returns_json() -> None:
    client = MockLLMClient()

    response = client.generate(
        system_prompt="system",
        user_prompt="normal question",
        timeout=10,
        json_mode=True,
    )

    assert response.content
    assert response.usage.total_tokens == 160

def test_mock_rejects_empty_prompt() -> None:
    client = MockLLMClient()

    with pytest.raises(
        InvalidRequestClientError
    ):
        client.generate(
            system_prompt="system",
            user_prompt="",
            timeout=10,
        )

def test_mock_rejects_invalid_timeout() -> None:
    client = MockLLMClient()

    with pytest.raises(
        InvalidRequestClientError
    ):
        client.generate(
            system_prompt="system",
            user_prompt="question",
            timeout=0,
        )