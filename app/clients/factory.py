from app.clients.base import LLMClient
from app.clients.deepseek_client import (
    DeepSeekClient,
)
from app.clients.mock_client import (
    MockLLMClient,
)
from app.config import Settings
from app.exceptions import ConfigurationError

def create_llm_client(
    settings: Settings,
) -> LLMClient:
    """Create an LLM client from settings."""

    if settings.llm_provider == "mock":
        return MockLLMClient(
            model_name=settings.model_name,
        )

    if settings.llm_provider == "deepseek":
        if not settings.deepseek_api_key:
            raise ConfigurationError(
                "DEEPSEEK_API_KEY is required when "
                "LLM_PROVIDER=deepseek"
            )

        return DeepSeekClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model_name=settings.model_name,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )

    raise ConfigurationError(
        "Unsupported LLM provider: "
        f"{settings.llm_provider}"
    )