from app.clients.base import (
    ClientTokenUsage,
    LLMResponse,
)
from app.exceptions import (
    ClientTimeoutError,
    InvalidRequestClientError,
    PermanentClientError,
    TransientClientError,
)

class MockLLMClient:
    """Fake LLM client for local testing."""

    def __init__(
        self,
        model_name: str = "mock-model",
    ) -> None:
        if not model_name.strip():
            raise ValueError(
                "model_name must not be empty"
            )

        self._model_name = model_name
        self._attempts: dict[str, int] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_attempt_number(
        self,
        prompt: str,
    ) -> int:
        current_attempt = (
            self._attempts.get(prompt, 0) + 1
        )

        self._attempts[prompt] = current_attempt

        return current_attempt

    def generate(
        self,
        prompt: str,
        timeout: float,
    ) -> LLMResponse:
        if not prompt or not prompt.strip():
            raise InvalidRequestClientError(
                "Prompt must not be empty"
            )

        if timeout <= 0:
            raise InvalidRequestClientError(
                "Timeout must be greater than zero"
            )

        attempt = self._get_attempt_number(
            prompt
        )

        if "[TIMEOUT]" in prompt:
            raise ClientTimeoutError(
                "Simulated request timeout"
            )

        if (
            "[TRANSIENT]" in prompt
            and attempt < 3
        ):
            raise TransientClientError(
                "Simulated temporary service failure"
            )

        if "[FAIL]" in prompt:
            raise PermanentClientError(
                "Simulated permanent client failure"
            )

        answer = (
            f"[{self.model_name}] "
            f"Mock answer for: {prompt}"
        )

        return LLMResponse(
            content=answer,
            model=self.model_name,
            usage=ClientTokenUsage(
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
            ),
            finish_reason="stop",
        )