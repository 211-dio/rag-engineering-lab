import pytest

from app.clients.deepseek_client import MockLLMClient
from app.exceptions import (
    ClientTimeoutError,
    InvalidRequestClientError,
    PermanentClientError,
    TransientClientError,
)

def test_mock_client_returns_structured_response() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    response = client.generate(
        prompt="什么是RAG？",
        timeout=30,
    )

    assert response.model == "mock-model"
    assert response.content
    assert response.finish_reason == "stop"
    assert response.usage.total_tokens == 30

def test_empty_prompt_is_rejected() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    with pytest.raises(InvalidRequestClientError):
        client.generate(
            prompt="",
            timeout=30,
        )

def test_invalid_timeout_is_rejected() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    with pytest.raises(InvalidRequestClientError):
        client.generate(
            prompt="test",
            timeout=0,
        )

def test_permanent_failure_is_not_retryable() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    with pytest.raises(PermanentClientError):
        client.generate(
            prompt="[FAIL] test",
            timeout=30,
        )

def test_timeout_is_retryable() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    with pytest.raises(ClientTimeoutError):
        client.generate(
            prompt="[TIMEOUT] test",
            timeout=30,
        )

def test_transient_failure_succeeds_on_third_attempt() -> None:
    client = MockLLMClient(
        model_name="mock-model",
    )

    prompt = "[TRANSIENT] test"

    with pytest.raises(TransientClientError):
        client.generate(
            prompt=prompt,
            timeout=30,
        )

    with pytest.raises(TransientClientError):
        client.generate(
            prompt=prompt,
            timeout=30,
        )

    response = client.generate(
        prompt=prompt,
        timeout=30,
    )

    assert response.content