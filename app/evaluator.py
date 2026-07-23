from app.exceptions import (
    JsonParseError,
    SchemaValidationError,
)
from app.schemas import (
    EvaluationSummary,
    GenerationResult,
    RunStatus,
)

def build_evaluation_summary(
    results: list[GenerationResult],
    batch_latency_ms: float = 0.0,
) -> EvaluationSummary:
    """
    Build deterministic batch evaluation metrics.

    Args:
        results:
            Results for all processed questions.

        batch_latency_ms:
            Wall-clock latency for the entire batch,
            including concurrent execution time.

    Returns:
        Complete batch evaluation summary.
    """

    if batch_latency_ms < 0:
        raise ValueError(
            "batch_latency_ms must not be negative"
        )

    total = len(results)

    success = sum(
        result.status == RunStatus.SUCCESS
        for result in results
    )

    failed = total - success

    json_parse_failures = sum(
        result.error_type == JsonParseError.__name__
        for result in results
    )

    schema_failures = sum(
        result.error_type
        == SchemaValidationError.__name__
        for result in results
    )

    # A successful result must have passed both JSON parsing
    # and Schema validation.
    #
    # A final SchemaValidationError means that the response
    # was valid JSON, but the JSON object did not conform to
    # the required Pydantic Schema.
    json_parse_success = (
        success + schema_failures
    )

    # At present, a result is marked as successful only when
    # both JSON parsing and Schema validation have succeeded.
    schema_success = success

    repair_used = sum(
        result.repair_attempts > 0
        for result in results
    )

    repair_success = sum(
        result.repair_attempts > 0
        and result.status == RunStatus.SUCCESS
        for result in results
    )

    total_latency_ms = sum(
        result.latency_ms
        for result in results
    )

    total_tokens = sum(
        result.usage.total_tokens
        for result in results
    )

    if total == 0:
        success_rate = 0.0
        json_parse_success_rate = 0.0
        schema_success_rate = 0.0
        average_latency_ms = 0.0
        average_total_tokens = 0.0
    else:
        success_rate = success / total

        json_parse_success_rate = (
            json_parse_success / total
        )

        schema_success_rate = (
            schema_success / total
        )

        average_latency_ms = (
            total_latency_ms / total
        )

        average_total_tokens = (
            total_tokens / total
        )

    if repair_used == 0:
        repair_success_rate = 0.0
    else:
        repair_success_rate = (
            repair_success / repair_used
        )

    if (
        total == 0
        or batch_latency_ms <= 0
    ):
        throughput_per_second = 0.0
    else:
        throughput_per_second = (
            total
            / (batch_latency_ms / 1000)
        )

    return EvaluationSummary(
        total=total,
        success=success,
        failed=failed,
        json_parse_success=(
            json_parse_success
        ),
        schema_success=schema_success,
        repair_used=repair_used,
        repair_success=repair_success,
        success_rate=success_rate,
        json_parse_success_rate=(
            json_parse_success_rate
        ),
        schema_success_rate=(
            schema_success_rate
        ),
        repair_success_rate=(
            repair_success_rate
        ),
        average_latency_ms=(
            average_latency_ms
        ),
        average_total_tokens=(
            average_total_tokens
        ),
        total_tokens=total_tokens,
        batch_latency_ms=batch_latency_ms,
        throughput_per_second=(
            throughput_per_second
        ),
    )