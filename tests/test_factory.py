from app.clients.deepseek_client import (
    DeepSeekClient,
)
from app.clients.factory import (
    create_llm_client,
)
from app.clients.mock_client import (
    MockLLMClient,
)
from app.config import Settings


def test_factory_creates_mock_client() -> None:
    settings = Settings(
        llm_provider="mock",
        model_name="mock-model",
        _env_file=None,
    )

    client = create_llm_client(settings)

    assert isinstance(
        client,
        MockLLMClient,
    )


def test_factory_creates_deepseek_client() -> None:
    settings = Settings(
        llm_provider="deepseek",
        model_name="deepseek-chat",
        deepseek_api_key="test-api-key",
        _env_file=None,
    )

    client = create_llm_client(settings)

    assert isinstance(
        client,
        DeepSeekClient,
    )
