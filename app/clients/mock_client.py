from app.exceptions import ClientError

class MockLLMClient:
    """A deterministic fake LLM client for local development."""

    def __init__(self, model_name: str) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")

        self.model_name = model_name

    def generate(
        self,
        prompt: str,
        timeout: float,
    ) -> str:
        """
        Generate a deterministic mock response.

        The timeout parameter is preserved so that this interface can
        later be replaced by a real API client.
        """

        if timeout <= 0:
            raise ClientError("Timeout must be greater than zero")

        if not prompt.strip():
            raise ClientError("Prompt must not be empty")

        # Used to test the failure path intentionally.
        if "[FAIL]" in prompt:
            raise ClientError(
                "Simulated model client failure"
            )

        return (
            f"[{self.model_name}] "
            f"Mock answer for: {prompt}"
        )