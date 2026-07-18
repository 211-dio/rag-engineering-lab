import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

from app.exceptions import (
    RetryExhaustedError,
    RetryableClientError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

def call_with_retry(
    operation: Callable[[], T],
    max_retries: int,
    base_delay: float,
    max_delay: float,
    sleep_func: Callable[[float], None] = time.sleep,
    random_func: Callable[[float, float], float] = random.uniform,
) -> tuple[T, int]:
    """
    Execute an operation with bounded retry and backoff.

    max_retries=2 means:
    one initial attempt plus two retries,
    for a maximum of three attempts.
    """

    if max_retries < 0:
        raise ValueError(
            "max_retries must be greater than or equal to zero"
        )

    if base_delay < 0:
        raise ValueError(
            "base_delay must not be negative"
        )

    if max_delay <= 0:
        raise ValueError(
            "max_delay must be greater than zero"
        )

    max_attempts = max_retries + 1
    last_error: RetryableClientError | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = operation()
            return result, attempt

        except RetryableClientError as exc:
            last_error = exc

            if attempt >= max_attempts:
                logger.error(
                    (
                        "Retry attempts exhausted "
                        "attempts=%d error=%s"
                    ),
                    attempt,
                    str(exc),
                )

                raise RetryExhaustedError(
                    message=(
                        "LLM request failed after "
                        f"{attempt} attempts: {exc}"
                    ),
                    attempts=attempt,
                    last_error=exc,
                ) from exc

            exponential_delay = (
                base_delay * (2 ** (attempt - 1))
            )

            delay = min(
                exponential_delay,
                max_delay,
            )

            jitter = random_func(
                0,
                delay * 0.2,
            )

            sleep_seconds = delay + jitter

            logger.warning(
                (
                    "Retryable client error "
                    "attempt=%d next_attempt=%d "
                    "sleep_seconds=%.2f error=%s"
                ),
                attempt,
                attempt + 1,
                sleep_seconds,
                str(exc),
            )

            sleep_func(sleep_seconds)

    raise RetryExhaustedError(
        message="Retry loop ended unexpectedly",
        attempts=max_attempts,
        last_error=last_error,
    )