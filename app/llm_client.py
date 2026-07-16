import time
from dataclasses import asdict, dataclass
from typing import Any

class LLMClientError(Exception):
    """统一的大模型客户端异常。"""

@dataclass
class LLMResponse:
    content: str
    model: str
    elapsed_seconds: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

class MockLLMClient:
    """第一天使用的模拟LLM客户端。

    第二天接入真实API时，只需要替换这个类的内部实现，
    主程序不需要大幅修改。
    """

    def __init__(self, model: str = "mock-model") -> None:
        self.model = model

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self._validate_messages(messages)

        start_time = time.perf_counter()

        # 模拟网络和模型处理时间
        time.sleep(0.1)

        user_message = messages[-1]["content"]
        answer = f"这是模拟模型对问题“{user_message}”的回答。"

        elapsed = time.perf_counter() - start_time

        return LLMResponse(
            content=answer,
            model=self.model,
            elapsed_seconds=round(elapsed, 4),
            metadata={
                "provider": "mock",
                "message_count": len(messages),
            },
        )

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        if not messages:
            raise LLMClientError("messages不能为空")

        allowed_roles = {"system", "user", "assistant"}

        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise LLMClientError(
                    f"第{index}条message必须是字典"
                )

            role = message.get("role")
            content = message.get("content")

            if role not in allowed_roles:
                raise LLMClientError(
                    f"第{index}条message的role不合法：{role}"
                )

            if not isinstance(content, str) or not content.strip():
                raise LLMClientError(
                    f"第{index}条message的content不能为空"
                )