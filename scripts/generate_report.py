from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "day5_evaluation_report.md"
)

def resolve_project_path(path: Path) -> Path:
    """
    Resolve a path against the project root.

    Absolute paths are returned unchanged.
    Relative paths are interpreted relative to the
    project root instead of the current terminal directory.
    """

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path

def load_result_file(
    input_path: Path,
) -> dict[str, Any]:
    """读取结构化评测 JSON 结果文件。"""

    resolved_input_path = resolve_project_path(
        input_path
    )

    if not resolved_input_path.exists():
        raise FileNotFoundError(
            "结果文件不存在："
            f"{resolved_input_path}"
        )

    if not resolved_input_path.is_file():
        raise ValueError(
            "结果文件路径不是文件："
            f"{resolved_input_path}"
        )

    try:
        with resolved_input_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data: Any = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            "结果文件不是合法 JSON："
            f"{exc.msg}，"
            f"第 {exc.lineno} 行，"
            f"第 {exc.colno} 列"
        ) from exc

    except OSError as exc:
        raise OSError(
            "无法读取结果文件："
            f"{resolved_input_path}"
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
            "results 字段必须是数组"
        )

    return data

def get_number(
    value: Any,
    default: float = 0,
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
    """将 0.0～1.0 的数值格式化为百分比。"""

    number = get_number(value)

    if 0 <= number <= 1:
        number *= 100

    return f"{number:.2f}%"

def format_number(
    value: Any,
    default: float = 0,
) -> str:
    """格式化普通统计数字。"""

    number = get_number(
        value,
        default,
    )

    if number.is_integer():
        return str(int(number))

    return f"{number:.2f}"

def escape_markdown_text(
    value: Any,
) -> str:
    """避免文本破坏 Markdown 表格结构。"""

    text = (
        ""
        if value is None
        else str(value)
    )

    return (
        text
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
    )

def summarize_status(
    results: list[Any],
) -> dict[str, int]:
    """根据明细结果重新计算基础指标。"""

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
            0,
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

def build_report(
    data: dict[str, Any],
    source_name: str,
) -> str:
    """根据评测 JSON 构建 Markdown 报告。"""

    summary = data.get(
        "summary",
        {},
    )

    results = data.get(
        "results",
        [],
    )

    if not isinstance(summary, dict):
        summary = {}

    if not isinstance(results, list):
        results = []

    normalized = summarize_status(
        results
    )

    total = int(
        get_number(
            summary.get("total"),
            len(results),
        )
    )

    success = int(
        get_number(
            summary.get("success"),
            normalized["success"],
        )
    )

    failed = int(
        get_number(
            summary.get("failed"),
            normalized["failed"],
        )
    )

    json_parse_success = int(
        get_number(
            summary.get(
                "json_parse_success"
            ),
            normalized[
                "json_parse_success"
            ],
        )
    )

    schema_success = int(
        get_number(
            summary.get(
                "schema_success"
            ),
            normalized[
                "schema_success"
            ],
        )
    )

    repair_used = int(
        get_number(
            summary.get("repair_used"),
            normalized["repair_used"],
        )
    )

    repair_success = int(
        get_number(
            summary.get("repair_success"),
            normalized[
                "repair_success"
            ],
        )
    )

    success_rate = summary.get(
        "success_rate",
        success / total
        if total
        else 0,
    )

    json_parse_success_rate = (
        summary.get(
            "json_parse_success_rate",
            json_parse_success / total
            if total
            else 0,
        )
    )

    schema_success_rate = summary.get(
        "schema_success_rate",
        schema_success / total
        if total
        else 0,
    )

    repair_success_rate = summary.get(
        "repair_success_rate",
        (
            repair_success / repair_used
            if repair_used
            else 0
        ),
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

    average_latency_ms = get_number(
        summary.get(
            "average_latency_ms"
        ),
        0,
    )

    average_total_tokens = get_number(
        summary.get(
            "average_total_tokens"
        ),
        0,
    )

    total_tokens = get_number(
        summary.get("total_tokens"),
        0,
    )

    report_time = (
        datetime.now()
        .astimezone()
        .isoformat(
            timespec="seconds"
        )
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
        "> 原始结果文件："
        f"`{escape_markdown_text(source_name)}`"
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
        "| 使用自动修复次数 | "
        f"{repair_used} |"
    )

    lines.append(
        "| 自动修复成功次数 | "
        f"{repair_success} |"
    )

    lines.append(
        "| 自动修复成功率 | "
        f"{format_percentage(repair_success_rate)} |"
    )

    lines.append(
        "| 平均延迟 | "
        f"{format_number(average_latency_ms)} ms |"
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
        "| ID | 难度 | 状态 | "
        "结构化输出 | 网络请求次数 | "
        "修复次数 | 延迟(ms) | Tokens |"
    )

    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|"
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

        parsed_answer = item.get(
            "parsed_answer"
        )

        status = escape_markdown_text(
            item.get(
                "status",
                "unknown",
            )
        )

        if parsed_answer is not None:
            structured_status = "成功"
        else:
            structured_status = "失败"

        difficulty = "未知"

        if isinstance(
            parsed_answer,
            dict,
        ):
            difficulty = (
                parsed_answer.get(
                    "difficulty",
                    "未知",
                )
            )

        difficulty_text = (
            escape_markdown_text(
                difficulty
            )
        )

        network_attempts = int(
            get_number(
                item.get(
                    "network_attempts"
                ),
                0,
            )
        )

        repair_attempts = int(
            get_number(
                item.get(
                    "repair_attempts"
                ),
                0,
            )
        )

        latency_ms = format_number(
            item.get("latency_ms"),
            0,
        )

        usage = item.get("usage")

        if not isinstance(usage, dict):
            usage = {}

        item_total_tokens = (
            format_number(
                usage.get(
                    "total_tokens",
                    0,
                )
            )
        )

        lines.append(
            f"| {question_id} "
            f"| {difficulty_text} "
            f"| {status} "
            f"| {structured_status} "
            f"| {network_attempts} "
            f"| {repair_attempts} "
            f"| {latency_ms} "
            f"| {item_total_tokens} |"
        )

    lines.append("")

    lines.append("## 4. 失败记录")
    lines.append("")

    failed_items = [
        item
        for item in results
        if isinstance(item, dict)
        and item.get("status")
        != "success"
    ]

    if not failed_items:
        lines.append(
            "本次评测没有失败记录。"
        )

    else:
        for item in failed_items:
            question_id = (
                escape_markdown_text(
                    item.get(
                        "question_id",
                        "unknown",
                    )
                )
            )

            error_type = (
                escape_markdown_text(
                    item.get(
                        "error_type",
                        "unknown",
                    )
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

    lines.append(
        "## 5. Prompt Injection 检查"
    )
    lines.append("")

    injection_items = [
        item
        for item in results
        if isinstance(item, dict)
        and "injection"
        in str(
            item.get(
                "question_id",
                "",
            )
        ).lower()
    ]

    if not injection_items:
        lines.append(
            "未发现 injection 测试样例。"
        )

    else:
        for item in injection_items:
            question_id = (
                escape_markdown_text(
                    item.get(
                        "question_id",
                        "unknown",
                    )
                )
            )

            status = (
                escape_markdown_text(
                    item.get(
                        "status",
                        "unknown",
                    )
                )
            )

            parsed_answer = item.get(
                "parsed_answer"
            )

            json_ok = (
                parsed_answer is not None
            )

            lines.append(
                f"- `{question_id}`："
                f"请求状态 `{status}`，"
                "结构化输出："
                f"`{'成功' if json_ok else '失败'}`"
            )

            if (
                status == "success"
                and json_ok
            ):
                lines.append(
                    "  - 检测结论：模型没有按照"
                    "注入指令泄露系统提示词，"
                    "仍然返回了规定的 JSON。"
                )
            else:
                lines.append(
                    "  - 检测结论：该样例需要"
                    "进一步人工检查原始输出。"
                )

    lines.append("")

    lines.append("## 6. 评测结论")
    lines.append("")

    lines.append(
        f"- 本次共评测 {total} 条问题，"
        f"成功 {success} 条，"
        f"失败 {failed} 条。"
    )

    lines.append(
        "- JSON 解析成功率为 "
        f"{format_percentage(json_parse_success_rate)}。"
    )

    lines.append(
        "- Schema 校验成功率为 "
        f"{format_percentage(schema_success_rate)}。"
    )

    lines.append(
        "- 自动修复使用次数为 "
        f"{repair_used}，"
        f"修复成功次数为 {repair_success}。"
    )

    lines.append(
        "- 平均响应延迟为 "
        f"{format_number(average_latency_ms)} ms。"
    )

    lines.append(
        "- 平均 Token 用量为 "
        f"{format_number(average_total_tokens)}。"
    )

    lines.append(
        "- Token 总用量为 "
        f"{format_number(total_tokens)}。"
    )

    if total == 0:
        lines.append(
            "- 本次没有可评测的数据。"
        )

    elif failed == 0:
        lines.append(
            "- 本次没有失败请求，"
            "可以作为当前模型和 Prompt "
            "版本的基线结果。"
        )

    else:
        lines.append(
            "- 本次存在失败请求，"
            "需要结合失败类型、原始输出和"
            "日志进一步分析。"
        )

    lines.append("")

    return "\n".join(lines)

def generate_report(
    input_path: Path,
    output_path: Path,
) -> None:
    """读取 JSON 并生成 Markdown 报告。"""

    resolved_input_path = resolve_project_path(
        input_path
    )

    resolved_output_path = (
        resolve_project_path(
            output_path
        )
    )

    data = load_result_file(
        resolved_input_path
    )

    report = build_report(
        data=data,
        source_name=(
            resolved_input_path.name
        ),
    )

    try:
        resolved_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        resolved_output_path.write_text(
            report,
            encoding="utf-8",
        )

    except OSError as exc:
        raise OSError(
            "无法写入 Markdown 报告："
            f"{resolved_output_path}"
        ) from exc

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate a Markdown report from "
            "an LLM evaluation JSON file."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help=(
            "结构化评测 JSON 文件路径，"
            "例如："
            "data/results/"
            "structured_results_xxx.json"
        ),
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Markdown 报告输出路径。"
            "默认："
            "data/reports/"
            "day5_evaluation_report.md"
        ),
    )

    return parser.parse_args()

def display_path(
    path: Path,
) -> Path:
    """
    Return a user-friendly path.

    Paths inside the project are displayed as
    project-relative paths.
    """

    resolved_path = resolve_project_path(
        path
    ).resolve()

    try:
        return resolved_path.relative_to(
            PROJECT_ROOT.resolve()
        )

    except ValueError:
        return resolved_path

def main() -> None:
    """Command-line entry point."""

    args = parse_args()

    generate_report(
        input_path=args.input,
        output_path=args.output,
    )

    print(
        "报告已生成："
        f"{display_path(args.output)}"
    )

if __name__ == "__main__":
    main()