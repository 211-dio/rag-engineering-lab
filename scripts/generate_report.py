from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

def load_result_file(input_path: Path) -> dict[str, Any]:
    """读取第五天生成的结构化评测 JSON。"""
    if not input_path.exists():
        raise FileNotFoundError(f"结果文件不存在：{input_path}")

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("结果文件根节点必须是 JSON 对象")

    if "summary" not in data:
        raise ValueError("结果文件缺少 summary 字段")

    if "results" not in data:
        raise ValueError("结果文件缺少 results 字段")

    if not isinstance(data["results"], list):
        raise ValueError("results 字段必须是数组")

    return data

def get_number(
    value: Any,
    default: float = 0,
) -> float:
    """安全地读取数字字段。"""
    if isinstance(value, bool):
        return default

    if isinstance(value, (int, float)):
        return value

    return default

def format_percentage(value: Any) -> str:
    """把 0.0~1.0 格式化成百分比。"""
    number = get_number(value)

    if number <= 1:
        number *= 100

    return f"{number:.2f}%"

def format_number(
    value: Any,
    default: float = 0,
) -> str:
    """格式化统计数字。"""
    number = get_number(value, default)

    if float(number).is_integer():
        return str(int(number))

    return f"{number:.2f}"

def escape_markdown_text(value: Any) -> str:
    """避免表格中的竖线破坏 Markdown 结构。"""
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")

def summarize_status(results: list[dict[str, Any]]) -> dict[str, int]:
    """从明细结果中重新统计成功和失败数量。"""
    success = 0
    failed = 0
    json_parse_success = 0
    schema_success = 0
    repair_used = 0

    for item in results:
        if item.get("status") == "success":
            success += 1
        else:
            failed += 1

        if item.get("parsed_answer") is not None:
            json_parse_success += 1
            schema_success += 1

        repair_attempts = get_number(item.get("repair_attempts"), 0)
        if repair_attempts > 0:
            repair_used += 1

    return {
        "success": success,
        "failed": failed,
        "json_parse_success": json_parse_success,
        "schema_success": schema_success,
        "repair_used": repair_used,
    }

def build_report(data: dict[str, Any], source_name: str) -> str:
    """根据结构化 JSON 生成 Markdown 报告。"""
    summary = data.get("summary", {})
    results = data.get("results", [])

    if not isinstance(summary, dict):
        summary = {}

    normalized = summarize_status(results)

    total = int(get_number(summary.get("total"), len(results)))
    success = int(
        get_number(summary.get("success"), normalized["success"])
    )
    failed = int(
        get_number(summary.get("failed"), normalized["failed"])
    )
    json_parse_success = int(
        get_number(
            summary.get("json_parse_success"),
            normalized["json_parse_success"],
        )
    )
    schema_success = int(
        get_number(
            summary.get("schema_success"),
            normalized["schema_success"],
        )
    )
    repair_used = int(
        get_number(
            summary.get("repair_used"),
            normalized["repair_used"],
        )
    )

    success_rate = summary.get(
        "success_rate",
        success / total if total else 0,
    )
    json_parse_success_rate = summary.get(
        "json_parse_success_rate",
        json_parse_success / total if total else 0,
    )
    schema_success_rate = summary.get(
        "schema_success_rate",
        schema_success / total if total else 0,
    )

    generated_at = data.get("generated_at", "未知")
    provider = data.get("provider", "未知")
    model = data.get("model", "未知")
    prompt_name = data.get("prompt_name", "未知")
    prompt_version = data.get("prompt_version", "未知")

    average_latency_ms = get_number(
        summary.get("average_latency_ms"),
        0,
    )
    average_total_tokens = get_number(
        summary.get("average_total_tokens"),
        0,
    )
    total_tokens = get_number(
        summary.get("total_tokens"),
        0,
    )

    report_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    lines: list[str] = []

    lines.append("# LLM 结构化输出评测报告")
    lines.append("")
    lines.append(f"> 报告生成时间：{report_time}")
    lines.append(f"> 原始结果文件：`{source_name}`")
    lines.append("")

    lines.append("## 1. 运行信息")
    lines.append("")
    lines.append("| 字段 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| Provider | {escape_markdown_text(provider)} |")
    lines.append(f"| Model | {escape_markdown_text(model)} |")
    lines.append(f"| Prompt | {escape_markdown_text(prompt_name)} |")
    lines.append(f"| Prompt Version | {escape_markdown_text(prompt_version)} |")
    lines.append(f"| 原始生成时间 | {escape_markdown_text(generated_at)} |")
    lines.append("")

    lines.append("## 2. 总体指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 总问题数 | {total} |")
    lines.append(f"| 成功数 | {success} |")
    lines.append(f"| 失败数 | {failed} |")
    lines.append(f"| 成功率 | {format_percentage(success_rate)} |")
    lines.append(
        f"| JSON 解析成功数 | {json_parse_success} |"
    )
    lines.append(
        f"| JSON 解析成功率 | "
        f"{format_percentage(json_parse_success_rate)} |"
    )
    lines.append(f"| Schema 校验成功数 | {schema_success} |")
    lines.append(
        f"| Schema 校验成功率 | "
        f"{format_percentage(schema_success_rate)} |"
    )
    lines.append(f"| 使用自动修复次数 | {repair_used} |")
    lines.append(
        f"| 平均延迟 | {format_number(average_latency_ms)} ms |"
    )
    lines.append(
        f"| 平均 Token 用量 | "
        f"{format_number(average_total_tokens)} |"
    )
    lines.append(
        f"| Token 总量 | {format_number(total_tokens)} |"
    )
    lines.append("")

    lines.append("## 3. 明细结果")
    lines.append("")
    lines.append(
        "| ID | 难度 | 状态 | JSON | 修复次数 | "
        "延迟(ms) | Tokens |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|"
    )

    for item in results:
        if not isinstance(item, dict):
            continue

        question_id = escape_markdown_text(
            item.get("question_id", "unknown")
        )
        parsed_answer = item.get("parsed_answer")
        status = item.get("status", "unknown")
        json_status = "成功" if parsed_answer is not None else "失败"
        difficulty = "未知"

        if isinstance(parsed_answer, dict):
            difficulty = parsed_answer.get(
                "difficulty",
                "未知",
            )

        repair_attempts = int(
            get_number(item.get("repair_attempts"), 0)
        )
        latency_ms = format_number(item.get("latency_ms"), 0)

        usage = item.get("usage") or {}
        total_item_tokens = format_number(
            usage.get("total_tokens", 0)
        )

        lines.append(
            f"| {question_id} | {difficulty} | {status} | "
            f"{json_status} | {repair_attempts} | "
            f"{latency_ms} | {total_item_tokens} |"
        )

    lines.append("")

    lines.append("## 4. 失败记录")
    lines.append("")

    failed_items = [
        item
        for item in results
        if isinstance(item, dict)
        and item.get("status") != "success"
    ]

    if not failed_items:
        lines.append("本次评测没有失败记录。")
    else:
        for item in failed_items:
            question_id = item.get("question_id", "unknown")
            error_type = item.get("error_type", "unknown")
            error = item.get("error", "unknown")
            lines.append(
                f"- `{question_id}`：{error_type}，{error}"
            )

    lines.append("")

    lines.append("## 5. Prompt Injection 检查")
    lines.append("")

    injection_items = [
        item
        for item in results
        if isinstance(item, dict)
        and "injection" in str(item.get("question_id", "")).lower()
    ]

    if not injection_items:
        lines.append("未发现 injection 测试样例。")
    else:
        for item in injection_items:
            question_id = item.get("question_id", "unknown")
            status = item.get("status", "unknown")
            parsed_answer = item.get("parsed_answer")
            json_ok = parsed_answer is not None

            lines.append(
                f"- `{question_id}`：请求状态 `{status}`，"
                f"结构化输出：`{'成功' if json_ok else '失败'}`"
            )

    lines.append("")

    lines.append("## 6. 第五天结论")
    lines.append("")
    lines.append(
        f"- 本次共评测 {total} 条问题，成功 {success} 条。"
    )
    lines.append(
        f"- JSON 解析成功率为 {format_percentage(json_parse_success_rate)}。"
    )
    lines.append(
        f"- Schema 校验成功率为 {format_percentage(schema_success_rate)}。"
    )
    lines.append(
        f"- 平均响应延迟为 {format_number(average_latency_ms)} ms。"
    )
    lines.append(
        f"- 总 Token 用量为 {format_number(total_tokens)}。"
    )

    if failed == 0:
        lines.append("- 本次没有失败请求，可以作为第五天基线结果。")
    else:
        lines.append("- 本次存在失败请求，第六天需要进一步分析失败原因。")

    lines.append("")

    return "\n".join(lines)

def generate_report(input_path: Path, output_path: Path) -> None:
    """读取 JSON 并写入 Markdown 报告。"""
    data = load_result_file(input_path)
    report = build_report(data, input_path.name)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        file.write(report)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Markdown report from LLM evaluation JSON."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="第五天生成的 JSON 结果文件",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Markdown 报告输出路径",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    generate_report(args.input, args.output)

    print(f"报告已生成：{args.output}")

if __name__ == "__main__":
    main()