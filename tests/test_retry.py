import pytest

from app.exceptions import (
    PermanentClientError,
    RetryExhaustedError,
    TransientClientError,
)
from app.retry import call_with_retry

def test_successful_call_is_not_retried() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    def operation() -> str:
        nonlocal call_count
        call_count += 1
        return "success"

    result, attempts = call_with_retry(
        operation=operation,
        max_retries=2,
        base_delay=0.5,
        max_delay=8,
        sleep_func=sleep_calls.append,
        random_func=lambda _a, _b: 0,
    )

    assert result == "success"
    assert attempts == 1
    assert call_count == 1
    assert sleep_calls == []

def test_permanent_failure_is_not_retried() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    def operation() -> str:
        nonlocal call_count
        call_count += 1
        raise PermanentClientError("permanent failure")

    with pytest.raises(PermanentClientError):
        call_with_retry(
            operation=operation,
            max_retries=2,
            base_delay=0.5,
            max_delay=8,
            sleep_func=sleep_calls.append,
            random_func=lambda _a, _b: 0,
        )

    assert call_count == 1
    assert sleep_calls == []

def test_transient_failure_eventually_succeeds() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    def operation() -> str:
        nonlocal call_count
        call_count += 1

        if call_count < 3:
            raise TransientClientError(
                "temporary failure"
            )

        return "success"

    result, attempts = call_with_retry(
        operation=operation,
        max_retries=2,
        base_delay=0.5,
        max_delay=8,
        sleep_func=sleep_calls.append,
        random_func=lambda _a, _b: 0,
    )

    assert result == "success"
    assert attempts == 3
    assert call_count == 3
    assert sleep_calls == [0.5, 1.0]

def test_retry_stops_after_max_attempts() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    def operation() -> str:
        nonlocal call_count
        call_count += 1
        raise TransientClientError(
            "temporary failure"
        )

    with pytest.raises(RetryExhaustedError) as error_info:
        call_with_retry(
            operation=operation,
            max_retries=2,
            base_delay=0.5,
            max_delay=8,
            sleep_func=sleep_calls.append,
            random_func=lambda _a, _b: 0,
        )

    error = error_info.value

    assert error.attempts == 3
    assert call_count == 3
    assert sleep_calls == [0.5, 1.0]

def test_retry_delay_is_capped() -> None:
    sleep_calls: list[float] = []
    call_count = 0

    def operation() -> str:
        nonlocal call_count
        call_count += 1
        raise TransientClientError(
            "temporary failure"
        )

    with pytest.raises(RetryExhaustedError):
        call_with_retry(
            operation=operation,
            max_retries=3,
            base_delay=5,
            max_delay=6,
            sleep_func=sleep_calls.append,
            random_func=lambda _a, _b: 0,
        )

    assert sleep_calls == [5, 6, 6]