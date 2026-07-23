from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ClientTokenUsage:
    """Provider token usage."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """Normalized provider response."""

    content: str
    model: str
    usage: ClientTokenUsage
    finish_reason: str | None = None


class LLMClient(Protocol):
    """
    Common interface for all LLM clients.

    DeepSeek、Mock、OpenAI-compatible provider
    都必须实现这个接口。
    """

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        ...

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate one model response."""
        ...
