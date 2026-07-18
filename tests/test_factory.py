import pytest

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
from app.exceptions import ConfigurationError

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

    assert client.model_name == "mock-model"

def test_factory_creates_deepseek_client() -> None:
    settings = Settings(
        llm_provider="deepseek",
        deepseek_api_key="test-api-key",
        deepseek_base_url=(
            "https://api.deepseek.com"
        ),
        model_name="deepseek-chat",
        _env_file=None,
    )

    client = create_llm_client(settings)

    assert isinstance(
        client,
        DeepSeekClient,
    )

    assert client.model_name == "deepseek-chat"

def test_deepseek_requires_api_key() -> None:
    # 绕过Settings中的跨字段验证，
    # 专门测试工厂本身的防御逻辑。
    settings = Settings.model_construct(
        app_env="testing",
        log_level="INFO",
        input_file="data/questions.json",
        output_dir="data/results",
        log_dir="logs",
        llm_provider="deepseek",
        deepseek_api_key=None,
        deepseek_base_url=(
            "https://api.deepseek.com"
        ),
        model_name="deepseek-chat",
        request_timeout=60.0,
        max_retries=2,
        retry_base_delay=0.5,
        retry_max_delay=8.0,
        temperature=0.7,
        max_tokens=2048,
    )

    with pytest.raises(ConfigurationError):
        create_llm_client(settings)