from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.generate_report import load_result_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "model_comparison.md"
)

def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path

def get_number(
    value: Any,
    default: float = 0.0,
) -> float:
    """Read a numeric value safely."""

    if isinstance(value, bool):
        return default

    if isinstance(value, (int, float)):
        return float(value)

    return default

def format_number(value: Any) -> str:
    """Format an integer or decimal metric."""

    number = get_number(value)

    if number.is_integer():
        return str(int(number))

    return f"{number:.2f}"

def format_percentage(value: Any) -> str:
    """Format a 0-1 rate as a percentage."""

    number = get_number(value)

    if 0 <= number <= 1:
        number *= 100

    return f"{number:.2f}%"

def escape_markdown(value: Any) -> str:
    """Escape text used in a Markdown table."""

    text = "" if value is None else str(value)

    return (
        text
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
    )

def get_summary(
    data: dict[str, Any],
) -> dict[str, Any]:
    """Return a validated summary mapping."""

    summary = data.get("summary")

    if not isinstance(summary, dict):
        raise ValueError(
            "结果文件中的 summary 必须是 JSON 对象"
        )

    return summary

def get_results(
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return valid result records."""

    results = data.get("results")

    if not isinstance(results, list):
        raise ValueError(
            "结果文件中的 results 必须是数组"
        )

    return [
        item
        for item in results
        if isinstance(item, dict)
    ]

def get_question_ids(
    data: dict[str, Any],
) -> set[str]:
    """Collect question IDs from one evaluation."""

    return {
        str(item["question_id"])
        for item in get_results(data)
        if item.get("question_id") is not None
    }

def validate_comparable_runs(
    first: dict[str, Any],
    second: dict[str, Any],
) -> None:
    """Validate that two runs can be compared."""

    first_model = str(
        first.get("model", "")
    ).strip()

    second_model = str(
        second.get("model", "")
    ).strip()

    if not first_model:
        raise ValueError(
            "第一个结果文件缺少 model 字段"
        )

    if not second_model:
        raise ValueError(
            "第二个结果文件缺少 model 字段"
        )

    if first_model == second_model:
        raise ValueError(
            "两个结果文件必须来自不同模型"
        )

    first_ids = get_question_ids(first)
    second_ids = get_question_ids(second)

    if first_ids != second_ids:
        missing_in_second = sorted(
            first_ids - second_ids
        )

        missing_in_first = sorted(
            second_ids - first_ids
        )

        raise ValueError(
            "两个结果文件的问题集合不一致。"
            f"仅第一个文件存在：{missing_in_second}；"
            f"仅第二个文件存在：{missing_in_first}"
        )

def calculate_reduction(
    baseline: float,
    candidate: float,
) -> float:
    """
    Calculate how much candidate is lower than baseline.

    The result is a 0-1 ratio. A negative result means
    candidate is higher than baseline.
    """

    if baseline == 0:
        return 0.0

    return (
        baseline - candidate
    ) / baseline

def choose_lower_winner(
    first_model: str,
    first_value: float,
    second_model: str,
    second_value: float,
) -> str:
    """Choose the model with the lower metric."""

    if first_value < second_value:
        return first_model

    if second_value < first_value:
        return second_model

    return "持平"

def choose_higher_winner(
    first_model: str,
    first_value: float,
    second_model: str,
    second_value: float,
) -> str:
    """Choose the model with the higher metric."""

    if first_value > second_value:
        return first_model

    if second_value > first_value:
        return second_model

    return "持平"

def build_comparison_report(
    first: dict[str, Any],
    second: dict[str, Any],
    first_source: str,
    second_source: str,
) -> str:
    """Build a Markdown comparison report."""

    validate_comparable_runs(
        first,
        second,
    )

    first_summary = get_summary(first)
    second_summary = get_summary(second)

    first_model = str(first["model"])
    second_model = str(second["model"])

    first_success_rate = get_number(
        first_summary.get("success_rate")
    )
    second_success_rate = get_number(
        second_summary.get("success_rate")
    )

    first_json_rate = get_number(
        first_summary.get(
            "json_parse_success_rate"
        )
    )
    second_json_rate = get_number(
        second_summary.get(
            "json_parse_success_rate"
        )
    )

    first_schema_rate = get_number(
        first_summary.get(
            "schema_success_rate"
        )
    )
    second_schema_rate = get_number(
        second_summary.get(
            "schema_success_rate"
        )
    )

    first_latency = get_number(
        first_summary.get(
            "average_latency_ms"
        )
    )
    second_latency = get_number(
        second_summary.get(
            "average_latency_ms"
        )
    )

    first_average_tokens = get_number(
        first_summary.get(
            "average_total_tokens"
        )
    )
    second_average_tokens = get_number(
        second_summary.get(
            "average_total_tokens"
        )
    )

    first_total_tokens = get_number(
        first_summary.get("total_tokens")
    )
    second_total_tokens = get_number(
        second_summary.get("total_tokens")
    )

    first_repair_used = get_number(
        first_summary.get("repair_used")
    )
    second_repair_used = get_number(
        second_summary.get("repair_used")
    )

    latency_winner = choose_lower_winner(
        first_model,
        first_latency,
        second_model,
        second_latency,
    )

    token_winner = choose_lower_winner(
        first_model,
        first_average_tokens,
        second_model,
        second_average_tokens,
    )

    success_winner = choose_higher_winner(
        first_model,
        first_success_rate,
        second_model,
        second_success_rate,
    )

    if first_latency <= second_latency:
        faster_model = first_model
        slower_latency = second_latency
        faster_latency = first_latency
    else:
        faster_model = second_model
        slower_latency = first_latency
        faster_latency = second_latency

    if first_average_tokens <= second_average_tokens:
        token_efficient_model = first_model
        larger_tokens = second_average_tokens
        smaller_tokens = first_average_tokens
    else:
        token_efficient_model = second_model
        larger_tokens = first_average_tokens
        smaller_tokens = second_average_tokens

    latency_reduction = calculate_reduction(
        slower_latency,
        faster_latency,
    )

    token_reduction = calculate_reduction(
        larger_tokens,
        smaller_tokens,
    )

    report_time = (
        datetime.now()
        .astimezone()
        .isoformat(timespec="seconds")
    )

    lines: list[str] = [
        "# DeepSeek 模型对比评测报告",
        "",
        f"> 报告生成时间：{report_time}",
        (
            "> 对比文件："
            f"`{escape_markdown(first_source)}`、"
            f"`{escape_markdown(second_source)}`"
        ),
        "",
        "## 1. 对比对象",
        "",
        "| 字段 | 第一个模型 | 第二个模型 |",
        "|---|---|---|",
        (
            f"| Model | {escape_markdown(first_model)} "
            f"| {escape_markdown(second_model)} |"
        ),
        (
            "| Provider | "
            f"{escape_markdown(first.get('provider', '未知'))} | "
            f"{escape_markdown(second.get('provider', '未知'))} |"
        ),
        (
            "| Prompt | "
            f"{escape_markdown(first.get('prompt_name', '未知'))} | "
            f"{escape_markdown(second.get('prompt_name', '未知'))} |"
        ),
        (
            "| Prompt Version | "
            f"{escape_markdown(first.get('prompt_version', '未知'))} | "
            f"{escape_markdown(second.get('prompt_version', '未知'))} |"
        ),
        (
            "| 样例数 | "
            f"{format_number(first_summary.get('total'))} | "
            f"{format_number(second_summary.get('total'))} |"
        ),
        "",
        "## 2. 核心指标",
        "",
        (
            "| 指标 | "
            f"{escape_markdown(first_model)} | "
            f"{escape_markdown(second_model)} | 结果 |"
        ),
        "|---|---:|---:|---|",
        (
            "| 成功率 | "
            f"{format_percentage(first_success_rate)} | "
            f"{format_percentage(second_success_rate)} | "
            f"{escape_markdown(success_winner)} |"
        ),
        (
            "| JSON 解析成功率 | "
            f"{format_percentage(first_json_rate)} | "
            f"{format_percentage(second_json_rate)} | "
            f"{escape_markdown(choose_higher_winner(first_model, first_json_rate, second_model, second_json_rate))} |"
        ),
        (
            "| Schema 校验成功率 | "
            f"{format_percentage(first_schema_rate)} | "
            f"{format_percentage(second_schema_rate)} | "
            f"{escape_markdown(choose_higher_winner(first_model, first_schema_rate, second_model, second_schema_rate))} |"
        ),
        (
            "| 平均延迟(ms) | "
            f"{format_number(first_latency)} | "
            f"{format_number(second_latency)} | "
            f"{escape_markdown(latency_winner)} |"
        ),
        (
            "| 平均 Token | "
            f"{format_number(first_average_tokens)} | "
            f"{format_number(second_average_tokens)} | "
            f"{escape_markdown(token_winner)} |"
        ),
        (
            "| Token 总量 | "
            f"{format_number(first_total_tokens)} | "
            f"{format_number(second_total_tokens)} | "
            f"{escape_markdown(choose_lower_winner(first_model, first_total_tokens, second_model, second_total_tokens))} |"
        ),
        (
            "| 自动修复次数 | "
            f"{format_number(first_repair_used)} | "
            f"{format_number(second_repair_used)} | "
            f"{escape_markdown(choose_lower_winner(first_model, first_repair_used, second_model, second_repair_used))} |"
        ),
        "",
        "## 3. 效率分析",
        "",
        (
            f"- `{faster_model}` 的平均延迟更低，"
            f"相对另一个模型降低 "
            f"{format_percentage(latency_reduction)}。"
        ),
        (
            f"- `{token_efficient_model}` 的平均 Token 用量更低，"
            f"相对另一个模型降低 "
            f"{format_percentage(token_reduction)}。"
        ),
        (
            f"- 两个模型的问题集合一致，共 "
            f"{len(get_question_ids(first))} 条。"
        ),
        "",
        "## 4. 结论",
        "",
    ]

    quality_rates_equal = (
        first_success_rate == second_success_rate
        and first_json_rate == second_json_rate
        and first_schema_rate == second_schema_rate
    )

    if quality_rates_equal:
        lines.append(
            "- 两个模型在当前结构化输出指标上表现持平。"
        )
    else:
        lines.append(
            "- 两个模型在当前结构化输出指标上存在差异，"
            "应优先检查失败样例和修复记录。"
        )

    if (
        quality_rates_equal
        and latency_winner == token_winner
        and latency_winner != "持平"
    ):
        lines.append(
            f"- 在当前任务中，`{latency_winner}` "
            "同时具有更低延迟和更低 Token 用量，"
            "更适合作为默认模型。"
        )
    else:
        lines.append(
            "- 模型选择需要综合考虑结构化成功率、"
            "延迟、Token 用量和实际答案质量。"
        )

    lines.extend(
        [
            "- 当前评测没有答案正确性或语义质量评分，"
            "因此不能据此判断哪个模型推理能力更强。",
            "- 后续应增加复杂推理题、参考答案和"
            "LLM-as-Judge 或人工评分。",
            "",
        ]
    )

    return "\n".join(lines)

def compare_models(
    first_path: Path,
    second_path: Path,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Load two result files and write a report."""

    resolved_first = resolve_project_path(
        first_path
    )
    resolved_second = resolve_project_path(
        second_path
    )
    resolved_output = resolve_project_path(
        output_path
    )

    first = load_result_file(
        resolved_first
    )
    second = load_result_file(
        resolved_second
    )

    report = build_comparison_report(
        first=first,
        second=second,
        first_source=resolved_first.name,
        second_source=resolved_second.name,
    )

    resolved_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    resolved_output.write_text(
        report,
        encoding="utf-8",
    )

    return resolved_output

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare two LLM evaluation result files."
        )
    )

    parser.add_argument(
        "first",
        type=Path,
        help="第一个模型的评测 JSON 文件",
    )

    parser.add_argument(
        "second",
        type=Path,
        help="第二个模型的评测 JSON 文件",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Markdown 输出路径，默认："
            "data/reports/model_comparison.md"
        ),
    )

    return parser.parse_args()

def main() -> None:
    """Command-line entry point."""

    args = parse_args()

    output_path = compare_models(
        first_path=args.first,
        second_path=args.second,
        output_path=args.output,
    )

    try:
        display_path = output_path.relative_to(
            PROJECT_ROOT
        )
    except ValueError:
        display_path = output_path

    print(
        f"模型对比报告已生成：{display_path}"
    )

if __name__ == "__main__":
    main()