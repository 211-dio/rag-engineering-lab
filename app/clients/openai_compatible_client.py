from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from app.clients.base import (
    ClientTokenUsage,
    LLMResponse,
)
from app.exceptions import (
    AuthenticationClientError,
    ClientTimeoutError,
    InvalidRequestClientError,
    RateLimitClientError,
    TransientClientError,
)

class OpenAICompatibleClient:
    """Client for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError(
                "api_key must not be empty"
            )

        if not model_name.strip():
            raise ValueError(
                "model_name must not be empty"
            )

        self._model_name = model_name

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
        }

        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = OpenAI(**client_kwargs)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        timeout: float,
    ) -> LLMResponse:
        if not prompt.strip():
            raise InvalidRequestClientError(
                "Prompt must not be empty"
            )

        if timeout <= 0:
            raise InvalidRequestClientError(
                "Timeout must be greater than zero"
            )

        try:
            response = (
                self._client.chat.completions.create(
                    model=self._model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    timeout=timeout,
                )
            )

        except APITimeoutError as exc:
            raise ClientTimeoutError(
                f"LLM request timed out after {timeout} seconds"
            ) from exc

        except AuthenticationError as exc:
            raise AuthenticationClientError(
                "LLM authentication failed"
            ) from exc

        except BadRequestError as exc:
            raise InvalidRequestClientError(
                "LLM request was rejected"
            ) from exc

        except RateLimitError as exc:
            raise RateLimitClientError(
                "LLM rate limit exceeded"
            ) from exc

        except APIConnectionError as exc:
            raise TransientClientError(
                "LLM connection failed"
            ) from exc

        except APIStatusError as exc:
            if exc.status_code in {
                408,
                409,
                500,
                502,
                503,
                504,
            }:
                raise TransientClientError(
                    f"Temporary LLM service error: "
                    f"{exc.status_code}"
                ) from exc

            raise TransientClientError(
                f"LLM service returned status "
                f"{exc.status_code}"
            ) from exc

        usage_data = response.usage

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        if usage_data is not None:
            prompt_tokens = (
                usage_data.prompt_tokens or 0
            )
            completion_tokens = (
                usage_data.completion_tokens or 0
            )
            total_tokens = (
                usage_data.total_tokens or 0
            )

        content = ""

        if response.choices:
            content = (
                response.choices[0].message.content
                or ""
            )

        if not content.strip():
            raise InvalidRequestClientError(
                "LLM returned an empty response"
            )

        finish_reason = None

        if response.choices:
            finish_reason = (
                response.choices[0].finish_reason
            )

        return LLMResponse(
            content=content,
            model=response.model or self._model_name,
            usage=ClientTokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            finish_reason=finish_reason,
        )