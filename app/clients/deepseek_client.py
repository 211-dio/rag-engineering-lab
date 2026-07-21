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
    ModelNotFoundClientError,
    PermissionDeniedClientError,
    RateLimitClientError,
    TransientClientError,
)

SUPPORTED_MODELS = {
    "deepseek-chat",
    "deepseek-reasoner",
}

class DeepSeekClient:
    """Client for the official DeepSeek API."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        cleaned_api_key = api_key.strip()
        cleaned_base_url = base_url.strip().rstrip("/")

        if not cleaned_api_key:
            raise ValueError(
                "DeepSeek API key must not be empty"
            )

        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                "Unsupported DeepSeek model"
            )

        if not cleaned_base_url:
            raise ValueError(
                "DeepSeek base URL must not be empty"
            )

        if temperature < 0:
            raise ValueError(
                "temperature must not be negative"
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens must be greater than zero"
            )

        self._model_name = model_name
        self._temperature = temperature
        self._max_tokens = max_tokens

        self._client = OpenAI(
            api_key=cleaned_api_key,
            base_url=cleaned_base_url,
        )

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
        """Generate one response from DeepSeek."""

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
            "max_tokens": self._max_tokens,
            "stream": False,
            "timeout": timeout,
        }

        # deepseek-reasoner 不建议传 temperature。
        if self._model_name == "deepseek-chat":
            request["temperature"] = self._temperature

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
                "DeepSeek request timed out"
            ) from exc

        except AuthenticationError as exc:
            raise AuthenticationClientError(
                "DeepSeek authentication failed"
            ) from exc

        except BadRequestError as exc:
            raise InvalidRequestClientError(
                f"DeepSeek rejected the request: {exc}"
            ) from exc

        except RateLimitError as exc:
            raise RateLimitClientError(
                "DeepSeek rate limit exceeded or "
                "account balance is insufficient"
            ) from exc

        except APIConnectionError as exc:
            raise TransientClientError(
                "Unable to connect to DeepSeek API"
            ) from exc

        except APIStatusError as exc:
            self._raise_status_error(exc)

        choices = getattr(response, "choices", None)

        if not choices:
            raise TransientClientError(
                "DeepSeek returned no choices"
            )

        first_choice = choices[0]

        message = getattr(
            first_choice,
            "message",
            None,
        )

        if message is None:
            raise TransientClientError(
                "DeepSeek returned no message"
            )

        content = getattr(
            message,
            "content",
            None,
        ) or ""

        if not content.strip():
            raise TransientClientError(
                "DeepSeek returned empty content"
            )

        usage = self._normalize_usage(
            getattr(response, "usage", None)
        )

        return LLMResponse(
            content=content,
            model=(
                getattr(response, "model", None)
                or self._model_name
            ),
            usage=usage,
            finish_reason=getattr(
                first_choice,
                "finish_reason",
                None,
            ),
        )

    @staticmethod
    def _normalize_usage(
        usage: Any,
    ) -> ClientTokenUsage:
        """Normalize provider usage into project format."""

        if usage is None:
            return ClientTokenUsage()

        return ClientTokenUsage(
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

    @staticmethod
    def _raise_status_error(
        exc: APIStatusError,
    ) -> None:
        status_code = exc.status_code

        if status_code == 401:
            raise AuthenticationClientError(
                "DeepSeek authentication failed"
            ) from exc

        if status_code == 403:
            raise PermissionDeniedClientError(
                "DeepSeek permission denied"
            ) from exc

        if status_code == 404:
            raise ModelNotFoundClientError(
                "DeepSeek endpoint or model not found"
            ) from exc

        if status_code == 429:
            raise RateLimitClientError(
                "DeepSeek rate limit exceeded"
            ) from exc

        if status_code in {
            408,
            409,
            500,
            502,
            503,
            504,
        }:
            raise TransientClientError(
                "Temporary DeepSeek error: "
                f"HTTP {status_code}"
            ) from exc

        if 400 <= status_code < 500:
            raise InvalidRequestClientError(
                "Invalid DeepSeek request: "
                f"HTTP {status_code}"
            ) from exc

        raise TransientClientError(
            "Unexpected DeepSeek server error: "
            f"HTTP {status_code}"
        ) from exc