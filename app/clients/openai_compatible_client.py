from __future__ import annotations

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
            "api_key": api_key.strip(),
        }

        if base_url and base_url.strip():
            client_kwargs["base_url"] = (
                base_url.strip().rstrip("/")
            )

        self._client = OpenAI(**client_kwargs)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not system_prompt.strip():
            raise InvalidRequestClientError(
                "System prompt must not be empty"
            )

        if not user_prompt.strip():
            raise InvalidRequestClientError(
                "User prompt must not be empty"
            )

        if timeout <= 0:
            raise InvalidRequestClientError(
                "Timeout must be greater than zero"
            )

        request: dict[str, Any] = {
            "model": self._model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "stream": False,
            "timeout": timeout,
        }

        if json_mode:
            request["response_format"] = {
                "type": "json_object",
            }

        try:
            response = (
                self._client.chat.completions.create(
                    **request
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
                    "Temporary LLM service error: "
                    f"{exc.status_code}"
                ) from exc

            raise TransientClientError(
                "LLM service returned status "
                f"{exc.status_code}"
            ) from exc

        if not response.choices:
            raise TransientClientError(
                "LLM returned no choices"
            )

        choice = response.choices[0]
        content = (
            choice.message.content
            or ""
        )

        if not content.strip():
            raise InvalidRequestClientError(
                "LLM returned an empty response"
            )

        usage = response.usage

        client_usage = ClientTokenUsage(
            prompt_tokens=(
                getattr(
                    usage,
                    "prompt_tokens",
                    0,
                )
                or 0
            ),
            completion_tokens=(
                getattr(
                    usage,
                    "completion_tokens",
                    0,
                )
                or 0
            ),
            total_tokens=(
                getattr(
                    usage,
                    "total_tokens",
                    0,
                )
                or 0
            ),
        )

        return LLMResponse(
            content=content,
            model=(
                response.model
                or self._model_name
            ),
            usage=client_usage,
            finish_reason=(
                choice.finish_reason
            ),
        )