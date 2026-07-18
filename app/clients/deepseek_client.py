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
    PermanentClientError,
    RateLimitClientError,
    TransientClientError,
)

class DeepSeekClient:
    """Client for the official DeepSeek API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "deepseek-chat",
        base_url: str = (
            "https://api.deepseek.com"
        ),
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "DeepSeek API key must not be empty"
            )

        if model_name not in {
            "deepseek-chat",
            "deepseek-reasoner",
        }:
            raise ValueError(
                "DeepSeek model must be "
                "deepseek-chat or deepseek-reasoner"
            )

        if not base_url or not base_url.strip():
            raise ValueError(
                "DeepSeek base URL must not be empty"
            )

        if not 0 <= temperature <= 2:
            raise ValueError(
                "temperature must be between 0 and 2"
            )

        if not 1 <= max_tokens <= 8192:
            raise ValueError(
                "max_tokens must be between 1 and 8192"
            )

        self._model_name = model_name
        self._temperature = temperature
        self._max_tokens = max_tokens

        clean_base_url = base_url.rstrip("/")

        self._client = OpenAI(
            api_key=api_key.strip(),
            base_url=clean_base_url,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        timeout: float,
    ) -> LLMResponse:
        """Generate one non-streaming DeepSeek response."""

        if not prompt or not prompt.strip():
            raise InvalidRequestClientError(
                "Prompt must not be empty"
            )

        if timeout <= 0:
            raise InvalidRequestClientError(
                "Timeout must be greater than zero"
            )

        try:
            request_kwargs: dict[str, Any] = {
                "model": self._model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI assistant. "
                            "Answer clearly and accurately."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt.strip(),
                    },
                ],
                "max_tokens": self._max_tokens,
                "stream": False,
                "timeout": timeout,
            }

            # 推理模型通常不建议随意调高随机性。
            # 为了兼容不同版本的DeepSeek推理接口，
            # 这里只给普通chat模型传temperature。
            if self._model_name == "deepseek-chat":
                request_kwargs["temperature"] = (
                    self._temperature
                )

            response = (
                self._client.chat.completions.create(
                    **request_kwargs
                )
            )

        except APITimeoutError as exc:
            raise ClientTimeoutError(
                "DeepSeek request timed out after "
                f"{timeout:.2f} seconds"
            ) from exc

        except AuthenticationError as exc:
            raise AuthenticationClientError(
                "DeepSeek authentication failed. "
                "Please check DEEPSEEK_API_KEY."
            ) from exc

        except BadRequestError as exc:
            raise InvalidRequestClientError(
                "DeepSeek rejected the request: "
                f"{self._get_error_message(exc)}"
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
            self._raise_for_status_error(exc)

        content = self._extract_content(response)

        usage = self._extract_usage(response)

        finish_reason = self._extract_finish_reason(
            response
        )

        response_model = (
            getattr(response, "model", None)
            or self._model_name
        )

        return LLMResponse(
            content=content,
            model=response_model,
            usage=usage,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _extract_content(
        response: Any,
    ) -> str:
        choices = getattr(
            response,
            "choices",
            None,
        )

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
        )

        if not content or not content.strip():
            raise TransientClientError(
                "DeepSeek returned an empty response"
            )

        return content.strip()

    @staticmethod
    def _extract_usage(
        response: Any,
    ) -> ClientTokenUsage:
        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage is None:
            return ClientTokenUsage()

        prompt_tokens = (
            getattr(
                usage,
                "prompt_tokens",
                0,
            )
            or 0
        )

        completion_tokens = (
            getattr(
                usage,
                "completion_tokens",
                0,
            )
            or 0
        )

        total_tokens = (
            getattr(
                usage,
                "total_tokens",
                0,
            )
            or 0
        )

        return ClientTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _extract_finish_reason(
        response: Any,
    ) -> str | None:
        choices = getattr(
            response,
            "choices",
            None,
        )

        if not choices:
            return None

        return getattr(
            choices[0],
            "finish_reason",
            None,
        )

    @staticmethod
    def _get_error_message(
        exc: APIStatusError,
    ) -> str:
        message = getattr(
            exc,
            "message",
            None,
        )

        if message:
            return str(message)

        return str(exc)

    @classmethod
    def _raise_for_status_error(
        cls,
        exc: APIStatusError,
    ) -> None:
        status_code = exc.status_code

        message = cls._get_error_message(exc)

        if status_code == 401:
            raise AuthenticationClientError(
                "DeepSeek authentication failed"
            ) from exc

        if status_code == 403:
            raise PermissionDeniedClientError(
                "DeepSeek API access was denied"
            ) from exc

        if status_code == 404:
            raise ModelNotFoundClientError(
                "DeepSeek API endpoint or model "
                "was not found"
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
                "Temporary DeepSeek service error: "
                f"HTTP {status_code}"
            ) from exc

        if 400 <= status_code < 500:
            raise InvalidRequestClientError(
                "DeepSeek request failed: "
                f"HTTP {status_code}, {message}"
            ) from exc

        if status_code >= 500:
            raise TransientClientError(
                "DeepSeek server error: "
                f"HTTP {status_code}"
            ) from exc

        raise PermanentClientError(
            "Unexpected DeepSeek API error: "
            f"HTTP {status_code}, {message}"
        ) from exc