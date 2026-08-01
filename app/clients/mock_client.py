from __future__ import annotations

import json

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
from threading import Lock


class MockLLMClient:
    """Deterministic fake LLM client for tests."""

    def __init__(
            self,
            model_name: str = "mock-model",
    ) -> None:
        self._model_name = model_name
        self._attempts: dict[str, int] = {}
        self._attempts_lock = Lock()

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
        if (
                "grounded_rag_answer"
                in system_prompt
                or "citations"
                in system_prompt
        ):
            content = json.dumps(
                {
                    "answer": (
                        "根据知识库内容，可以通过明确 "
                        "JSON Schema 并执行字段校验来提高 "
                        "结构化输出稳定性。[S1]"
                    ),
                    "citations": ["S1"],
                    "refused": False,
                    "reason": None,
                },
                ensure_ascii=False,
            )

            return LLMResponse(
                content=content,
                model=self.model_name,
                usage=ClientTokenUsage(
                    prompt_tokens=100,
                    completion_tokens=60,
                    total_tokens=160,
                ),
                finish_reason="stop",
            )
        
        if not system_prompt.strip():
            raise InvalidRequestClientError("System prompt must not be empty")

        if not user_prompt.strip():
            raise InvalidRequestClientError("User prompt must not be empty")

        if timeout <= 0:
            raise InvalidRequestClientError("Timeout must be greater than zero")

        with self._attempts_lock:
            attempt = (
                    self._attempts.get(
                        user_prompt,
                        0,
                    )
                    + 1
            )

            self._attempts[user_prompt] = attempt

        if "[TIMEOUT]" in user_prompt:
            raise ClientTimeoutError("Simulated timeout")

        if "[TRANSIENT]" in user_prompt and attempt < 3:
            raise TransientClientError("Simulated transient error")

        if "[FAIL]" in user_prompt:
            raise PermanentClientError("Simulated permanent error")

        is_repair = (
            "上一次输出未通过校验" in user_prompt or "修复下面的模型输出" in user_prompt
        )

        if "[ALWAYS_INVALID]" in user_prompt:
            content = "this is not json"

        elif "[INVALID_JSON]" in user_prompt and not is_repair:
            content = '{"topic": "RAG", "difficulty": "beginner"'

        elif "[INVALID_SCHEMA]" in user_prompt and not is_repair:
            content = json.dumps(
                {
                    "topic": "RAG",
                    "difficulty": "unknown",
                    "keywords": [],
                },
                ensure_ascii=False,
            )

        elif "[FENCED_JSON]" in user_prompt:
            content = (
                "```json\n"
                + json.dumps(
                    self._valid_payload(),
                    ensure_ascii=False,
                )
                + "\n```"
            )

        else:
            content = json.dumps(
                self._valid_payload(),
                ensure_ascii=False,
            )

        return LLMResponse(
            content=content,
            model=self.model_name,
            usage=ClientTokenUsage(
                prompt_tokens=100,
                completion_tokens=60,
                total_tokens=160,
            ),
            finish_reason="stop",
        )

    @staticmethod
    def _valid_payload() -> dict[str, object]:
        return {
            "topic": "大模型应用开发",
            "difficulty": "beginner",
            "keywords": [
                "大模型",
                "结构化输出",
                "Python",
            ],
            "answer": ("这是 Mock 客户端生成的结构化答案，用于本地测试。"),
        }
