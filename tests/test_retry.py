import pytest

from app.exceptions import (
    PermanentClientError,
    RetryExhaustedError,
    TransientClientError,
)
from app.retry import call_with_retry

def test_first_attempt_success() -> None:
    result, attempts = call_with_retry(
        operation=lambda: "ok",
        max_retries=2,
        base_delay=0.5,
        max_delay=8,
        sleep_func=lambda _seconds: None,
    )

    assert result == "ok"
    assert attempts == 1

def test_transient_failure_then_success() -> None:
    calls = 0
    sleep_calls: list[float] = []

    def operation() -> str:
        nonlocal calls
        calls += 1

        if calls < 3:
            raise TransientClientError(
                "temporary"
            )

        return "ok"

    result, attempts = call_with_retry(
        operation=operation,
        max_retries=2,
        base_delay=0.5,
        max_delay=8,
        sleep_func=sleep_calls.append,
        random_func=lambda _a, _b: 0,
    )

    assert result == "ok"
    assert attempts == 3
    assert sleep_calls == [0.5, 1.0]

def test_retry_exhausted() -> None:
    with pytest.raises(
        RetryExhaustedError
    ) as error:
        call_with_retry(
            operation=lambda: (
                _raise_transient()
            ),
            max_retries=2,
            base_delay=0,
            max_delay=1,
            sleep_func=lambda _seconds: None,
            random_func=lambda _a, _b: 0,
        )

    assert error.value.attempts == 3

def test_permanent_error_is_not_retried() -> None:
    calls = 0

    def operation() -> str:
        nonlocal calls
        calls += 1

        raise PermanentClientError(
            "permanent"
        )

    with pytest.raises(
        PermanentClientError
    ):
        call_with_retry(
            operation=operation,
            max_retries=3,
            base_delay=0,
            max_delay=1,
            sleep_func=lambda _seconds: None,
        )

    assert calls == 1

def _raise_transient() -> None:
    raise TransientClientError("temporary")