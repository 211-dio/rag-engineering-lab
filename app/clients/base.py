from dataclasses import dataclass
from typing import Protocol

@dataclass(frozen=True)
class ClientTokenUsage:
    """Token usage returned by an LLM provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM response."""

    content: str
    model: str
    usage: ClientTokenUsage
    finish_reason: str | None = None

class LLMClient(Protocol):
    """Common interface implemented by LLM clients."""

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        ...

    def generate(
        self,
        prompt: str,
        timeout: float,
    ) -> LLMResponse:
        """Generate one model response."""
        ...