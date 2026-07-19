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
) -> EvaluationSummary:
    """Build deterministic batch metrics."""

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

    # 最终JSON可解析：
    # 成功结果 + 最终仅Schema失败的结果。
    json_parse_success = (
        success + schema_failures
    )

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

    total_latency = sum(
        result.latency_ms
        for result in results
    )

    total_tokens = sum(
        result.usage.total_tokens
        for result in results
    )

    if total == 0:
        average_latency = 0.0
        average_tokens = 0.0
    else:
        average_latency = total_latency / total
        average_tokens = total_tokens / total

    if repair_used == 0:
        repair_success_rate = 0.0
    else:
        repair_success_rate = (
            repair_success / repair_used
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
        success_rate=(
            success / total
            if total
            else 0.0
        ),
        json_parse_success_rate=(
            json_parse_success / total
            if total
            else 0.0
        ),
        schema_success_rate=(
            schema_success / total
            if total
            else 0.0
        ),
        repair_success_rate=(
            repair_success_rate
        ),
        average_latency_ms=average_latency,
        average_total_tokens=average_tokens,
        total_tokens=total_tokens,
    )