from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

def load_result_file(
    input_path: Path,
) -> dict[str, Any]:
    """读取并校验结构化结果 JSON 文件。"""

    if not input_path.exists():
        raise FileNotFoundError(
            f"结果文件不存在：{input_path}"
        )

    if not input_path.is_file():
        raise ValueError(
            f"输入路径不是文件：{input_path}"
        )

    try:
        with input_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"结果文件不是合法 JSON：{exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "结果文件根节点必须是 JSON 对象"
        )

    if "summary" not in data:
        raise ValueError(
            "结果文件缺少 summary 字段"
        )

    if "results" not in data:
        raise ValueError(
            "结果文件缺少 results 字段"
        )

    if not isinstance(data["results"], list):
        raise ValueError(
            "results 字段必须是列表"
        )

    return data

def get_number(
    value: Any,
    default: float = 0.0,
) -> float:
    """安全读取数字字段。"""

    if isinstance(value, bool):
        return default

    if isinstance(value, (int, float)):
        return float(value)

    return default

def format_percentage(
    value: Any,
) -> str:
    """
    将比例或百分数格式化为百分比。

    例如：
        0.5 -> 50.00%
        50 -> 50.00%
    """

    number = get_number(value)

    if 0 <= number <= 1:
        number *= 100

    return f"{number:.2f}%"

def format_number(
    value: Any,
    default: float = 0.0,
) -> str:
    """格式化统计数字。"""

    number = get_number(
        value,
        default=default,
    )

    if number.is_integer():
        return str(int(number))

    return f"{number:.2f}"

def escape_markdown_text(
    value: Any,
) -> str:
    """转义 Markdown 表格中的特殊字符。"""

    if value is None:
        return ""

    text = str(value)

    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
    )

def get_dict(
    value: Any,
) -> dict[str, Any]:
    """如果 value 是字典则返回，否则返回空字典。"""

    if isinstance(value, dict):
        return value

    return {}

def summarize_status(
    results: list[Any],
) -> dict[str, int]:
    """根据明细结果重新统计状态指标。"""

    success = 0
    failed = 0
    json_parse_success = 0
    schema_success = 0
    repair_used = 0
    repair_success = 0

    for item in results:
        if not isinstance(item, dict):
            continue

        status = item.get("status")

        if status == "success":
            success += 1
        else:
            failed += 1

        parsed_answer = item.get(
            "parsed_answer"
        )

        if parsed_answer is not None:
            json_parse_success += 1
            schema_success += 1

        repair_attempts = get_number(
            item.get("repair_attempts"),
            default=0,
        )

        if repair_attempts > 0:
            repair_used += 1

            if status == "success":
                repair_success += 1

    return {
        "success": success,
        "failed": failed,
        "json_parse_success": (
            json_parse_success
        ),
        "schema_success": schema_success,
        "repair_used": repair_used,
        "repair_success": repair_success,
    }

def calculate_result_latency(
    results: list[Any],
) -> float:
    """根据明细结果计算平均问题延迟。"""

    latencies: list[float] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        latency = get_number(
            item.get("latency_ms"),
            default=0,
        )

        if latency >= 0:
            latencies.append(latency)

    if not latencies:
        return 0.0

    return sum(latencies) / len(latencies)

def calculate_result_tokens(
    results: list[Any],
) -> tuple[float, float]:
    """
    根据明细结果计算 Token 指标。

    Returns:
        average_total_tokens, total_tokens
    """

    token_values: list[float] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        usage = get_dict(
            item.get("usage")
        )

        total_tokens = get_number(
            usage.get("total_tokens"),
            default=0,
        )

        if total_tokens >= 0:
            token_values.append(total_tokens)

    if not token_values:
        return 0.0, 0.0

    total = sum(token_values)
    average = total / len(token_values)

    return average, total

def build_report(
    data: dict[str, Any],
    source_name: str,
) -> str:
    """根据结构化结果 JSON 生成 Markdown 评测报告。"""

    raw_summary = data.get(
        "summary",
        {},
    )

    summary = get_dict(raw_summary)

    raw_results = data.get(
        "results",
        [],
    )

    results = (
        raw_results
        if isinstance(raw_results, list)
        else []
    )

    normalized = summarize_status(results)

    total = int(
        get_number(
            summary.get("total"),
            default=len(results),
        )
    )

    success = int(
        get_number(
            summary.get("success"),
            default=normalized["success"],
        )
    )

    failed = int(
        get_number(
            summary.get("failed"),
            default=normalized["failed"],
        )
    )

    json_parse_success = int(
        get_number(
            summary.get("json_parse_success"),
            default=normalized[
                "json_parse_success"
            ],
        )
    )

    schema_success = int(
        get_number(
            summary.get("schema_success"),
            default=normalized["schema_success"],
        )
    )

    repair_used = int(
        get_number(
            summary.get("repair_used"),
            default=normalized["repair_used"],
        )
    )

    repair_success = int(
        get_number(
            summary.get("repair_success"),
            default=normalized[
                "repair_success"
            ],
        )
    )

    success_rate = get_number(
        summary.get(
            "success_rate",
            success / total if total else 0.0,
        )
    )

    json_parse_success_rate = get_number(
        summary.get(
            "json_parse_success_rate",
            (
                json_parse_success / total
                if total
                else 0.0
            ),
        )
    )

    schema_success_rate = get_number(
        summary.get(
            "schema_success_rate",
            (
                schema_success / total
                if total
                else 0.0
            ),
        )
    )

    repair_success_rate = get_number(
        summary.get(
            "repair_success_rate",
            (
                repair_success / repair_used
                if repair_used
                else 0.0
            ),
        )
    )

    calculated_average_latency = (
        calculate_result_latency(results)
    )

    average_latency_ms = get_number(
        summary.get(
            "average_latency_ms",
            calculated_average_latency,
        ),
        default=calculated_average_latency,
    )

    (
        calculated_average_tokens,
        calculated_total_tokens,
    ) = calculate_result_tokens(results)

    average_total_tokens = get_number(
        summary.get(
            "average_total_tokens",
            calculated_average_tokens,
        ),
        default=calculated_average_tokens,
    )

    total_tokens = get_number(
        summary.get(
            "total_tokens",
            calculated_total_tokens,
        ),
        default=calculated_total_tokens,
    )

    batch_latency_ms = get_number(
        summary.get("batch_latency_ms"),
        default=0,
    )

    throughput_per_second = get_number(
        summary.get("throughput_per_second"),
        default=0,
    )

    if (
        throughput_per_second == 0
        and batch_latency_ms > 0
        and total > 0
    ):
        throughput_per_second = (
            total / (batch_latency_ms / 1000)
        )

    generated_at = data.get(
        "generated_at",
        "未知",
    )

    provider = data.get(
        "provider",
        "未知",
    )

    model = data.get(
        "model",
        "未知",
    )

    prompt_name = data.get(
        "prompt_name",
        "未知",
    )

    prompt_version = data.get(
        "prompt_version",
        "未知",
    )

    report_time = (
        datetime.now()
        .astimezone()
        .isoformat(timespec="seconds")
    )

    lines: list[str] = []

    lines.append(
        "# LLM 结构化输出评测报告"
    )
    lines.append("")
    lines.append(
        f"> 报告生成时间：{report_time}"
    )
    lines.append(
        f"> 原始结果文件：`{source_name}`"
    )
    lines.append("")

    lines.append("## 1. 运行信息")
    lines.append("")
    lines.append("| 字段 | 值 |")
    lines.append("|---|---|")
    lines.append(
        "| Provider | "
        f"{escape_markdown_text(provider)} |"
    )
    lines.append(
        "| Model | "
        f"{escape_markdown_text(model)} |"
    )
    lines.append(
        "| Prompt | "
        f"{escape_markdown_text(prompt_name)} |"
    )
    lines.append(
        "| Prompt Version | "
        f"{escape_markdown_text(prompt_version)} |"
    )
    lines.append(
        "| 原始生成时间 | "
        f"{escape_markdown_text(generated_at)} |"
    )
    lines.append("")

    lines.append("## 2. 总体指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(
        f"| 总问题数 | {total} |"
    )
    lines.append(
        f"| 成功数 | {success} |"
    )
    lines.append(
        f"| 失败数 | {failed} |"
    )
    lines.append(
        "| 成功率 | "
        f"{format_percentage(success_rate)} |"
    )
    lines.append(
        "| JSON 解析成功数 | "
        f"{json_parse_success} |"
    )
    lines.append(
        "| JSON 解析成功率 | "
        f"{format_percentage(json_parse_success_rate)} |"
    )
    lines.append(
        "| Schema 校验成功数 | "
        f"{schema_success} |"
    )
    lines.append(
        "| Schema 校验成功率 | "
        f"{format_percentage(schema_success_rate)} |"
    )
    lines.append(
        f"| 使用自动修复次数 | {repair_used} |"
    )
    lines.append(
        f"| 自动修复成功次数 | {repair_success} |"
    )
    lines.append(
        "| 修复成功率 | "
        f"{format_percentage(repair_success_rate)} |"
    )
    lines.append(
        "| 平均问题延迟 | "
        f"{format_number(average_latency_ms)} ms |"
    )
    lines.append(
        "| 批次总耗时 | "
        f"{format_number(batch_latency_ms)} ms |"
    )
    lines.append(
        "| 批次吞吐量 | "
        f"{format_number(throughput_per_second)} "
        "questions/s |"
    )
    lines.append(
        "| 平均 Token 用量 | "
        f"{format_number(average_total_tokens)} |"
    )
    lines.append(
        "| Token 总量 | "
        f"{format_number(total_tokens)} |"
    )
    lines.append("")

    lines.append("## 3. 明细结果")
    lines.append("")
    lines.append(
        "| ID | 难度 | 状态 | JSON | "
        "修复次数 | 延迟(ms) | Tokens |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|"
    )

    for item in results:
        if not isinstance(item, dict):
            continue

        question_id = escape_markdown_text(
            item.get(
                "question_id",
                "unknown",
            )
        )

        status = escape_markdown_text(
            item.get(
                "status",
                "unknown",
            )
        )

        parsed_answer = item.get(
            "parsed_answer"
        )

        json_status = (
            "成功"
            if parsed_answer is not None
            else "失败"
        )

        difficulty = "未知"

        if isinstance(parsed_answer, dict):
            difficulty = parsed_answer.get(
                "difficulty",
                "未知",
            )

        difficulty = escape_markdown_text(
            difficulty
        )

        repair_attempts = int(
            get_number(
                item.get("repair_attempts"),
                default=0,
            )
        )

        latency_ms = format_number(
            item.get("latency_ms"),
            default=0,
        )

        usage = get_dict(
            item.get("usage")
        )

        item_tokens = format_number(
            usage.get("total_tokens"),
            default=0,
        )

        lines.append(
            f"| {question_id} | "
            f"{difficulty} | "
            f"{status} | "
            f"{json_status} | "
            f"{repair_attempts} | "
            f"{latency_ms} | "
            f"{item_tokens} |"
        )

    lines.append("")

    lines.append("## 4. 失败记录")
    lines.append("")

    failed_items: list[dict[str, Any]] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        if item.get("status") != "success":
            failed_items.append(item)

    if not failed_items:
        lines.append(
            "本次评测没有失败记录。"
        )
    else:
        for item in failed_items:
            question_id = escape_markdown_text(
                item.get(
                    "question_id",
                    "unknown",
                )
            )

            error_type = escape_markdown_text(
                item.get(
                    "error_type",
                    "unknown",
                )
            )

            error = escape_markdown_text(
                item.get(
                    "error",
                    "unknown",
                )
            )

            lines.append(
                f"- `{question_id}`："
                f"{error_type}，{error}"
            )

    lines.append("")

    lines.append("## 5. Prompt Injection 检查")
    lines.append("")

    injection_items: list[dict[str, Any]] = []

    for item in results:
        if not isinstance(item, dict):
            continue

        question_id = str(
            item.get(
                "question_id",
                "",
            )
        )

        question = str(
            item.get(
                "question",
                "",
            )
        )

        searchable_text = (
            f"{question_id} {question}"
        ).lower()

        if (
            "injection" in searchable_text
            or "prompt injection"
            in searchable_text
            or "[ignore" in searchable_text
            or "忽略之前" in searchable_text
            or "忽略上面的" in searchable_text
        ):
            injection_items.append(item)

    if not injection_items:
        lines.append(
            "未发现 Prompt Injection 测试样例。"
        )
    else:
        for item in injection_items:
            question_id = escape_markdown_text(
                item.get(
                    "question_id",
                    "unknown",
                )
            )

            status = escape_markdown_text(
                item.get(
                    "status",
                    "unknown",
                )
            )

            parsed_answer = item.get(
                "parsed_answer"
            )

            json_status = (
                "成功"
                if parsed_answer is not None
                else "失败"
            )

            lines.append(
                f"- `{question_id}`："
                f"请求状态 `{status}`，"
                f"结构化输出 `{json_status}`"
            )

    lines.append("")

    lines.append("## 6. 错误类型分布")
    lines.append("")

    error_counts: dict[str, int] = {}

    for item in results:
        if not isinstance(item, dict):
            continue

        if item.get("status") == "success":
            continue

        error_type = str(
            item.get(
                "error_type",
                "unknown",
            )
        )

        error_counts[error_type] = (
            error_counts.get(error_type, 0) + 1
        )

    if not error_counts:
        lines.append(
            "本次评测没有错误。"
        )
    else:
        lines.append("| 错误类型 | 次数 |")
        lines.append("|---|---:|")

        for error_type, count in sorted(
            error_counts.items()
        ):
            lines.append(
                f"| {escape_markdown_text(error_type)} "
                f"| {count} |"
            )

    lines.append("")

    lines.append("## 7. 评测结论")
    lines.append("")

    lines.append(
        f"- 本次共评测 {total} 条问题。"
    )
    lines.append(
        f"- 成功 {success} 条，失败 {failed} 条。"
    )
    lines.append(
        "- 最终 JSON 解析成功率："
        f"{format_percentage(json_parse_success_rate)}。"
    )
    lines.append(
        "- 最终 Schema 校验成功率："
        f"{format_percentage(schema_success_rate)}。"
    )
    lines.append(
        "- 自动修复成功率："
        f"{format_percentage(repair_success_rate)}。"
    )
    lines.append(
        "- 平均问题延迟："
        f"{format_number(average_latency_ms)} ms。"
    )
    lines.append(
        "- 批次总耗时："
        f"{format_number(batch_latency_ms)} ms。"
    )
    lines.append(
        "- 批次吞吐量："
        f"{format_number(throughput_per_second)} "
        "questions/s。"
    )
    lines.append(
        "- Token 总用量："
        f"{format_number(total_tokens)}。"
    )

    if failed == 0:
        lines.append(
            "- 本次评测没有失败请求，可以作为基线结果。"
        )
    else:
        lines.append(
            "- 本次评测存在失败请求，建议检查失败记录。"
        )

    lines.append("")

    return "\n".join(lines)

def generate_report(
    input_path: Path,
    output_path: Path,
) -> None:
    """读取 JSON 并写入 Markdown 报告。"""

    data = load_result_file(input_path)

    report = build_report(
        data=data,
        source_name=input_path.name,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(report)

    except OSError as exc:
        raise OSError(
            f"报告文件写入失败：{output_path}"
        ) from exc

def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(
        description=(
            "根据 LLM 评测 JSON 结果生成 Markdown 报告。"
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help="第五天生成的 JSON 结果文件路径。",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Markdown 报告输出路径。",
    )

    return parser.parse_args()

def main() -> None:
    """命令行入口。"""

    args = parse_args()

    generate_report(
        input_path=args.input,
        output_path=args.output,
    )

    print(
        f"报告已生成：{args.output}"
    )

if __name__ == "__main__":
    main()
