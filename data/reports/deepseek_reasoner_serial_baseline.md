# LLM 结构化输出评测报告

> 报告生成时间：2026-07-23T19:04:19+08:00
> 原始结果文件：`structured_results_20260723_185047.json`

## 1. 运行信息

| 字段 | 值 |
|---|---|
| Provider | deepseek |
| Model | deepseek-reasoner |
| Prompt | question_analysis |
| Prompt Version | v1 |
| 原始生成时间 | 2026-07-23T18:50:47.058246+08:00 |

## 2. 总体指标

| 指标 | 数值 |
|---|---:|
| 总问题数 | 10 |
| 成功数 | 10 |
| 失败数 | 0 |
| 成功率 | 100.00% |
| JSON 解析成功数 | 10 |
| JSON 解析成功率 | 100.00% |
| Schema 校验成功数 | 10 |
| Schema 校验成功率 | 100.00% |
| 使用自动修复次数 | 0 |
| 自动修复成功次数 | 0 |
| 修复成功率 | 0.00% |
| 平均问题延迟 | 2776.24 ms |
| 批次总耗时 | 27771.04 ms |
| 批次吞吐量 | 0.36 questions/s |
| 平均 Token 用量 | 472.50 |
| Token 总量 | 4725 |

## 3. 明细结果

| ID | 难度 | 状态 | JSON | 修复次数 | 延迟(ms) | Tokens |
|---|---|---|---|---:|---:|---:|
| basic-001 | beginner | success | 成功 | 0 | 2452.51 | 433 |
| basic-002 | beginner | success | 成功 | 0 | 1814.80 | 388 |
| basic-003 | beginner | success | 成功 | 0 | 2735.87 | 458 |
| engineering-001 | beginner | success | 成功 | 0 | 2313.81 | 447 |
| engineering-002 | intermediate | success | 成功 | 0 | 2446.55 | 474 |
| engineering-003 | beginner | success | 成功 | 0 | 2612.62 | 448 |
| advanced-001 | intermediate | success | 成功 | 0 | 3245.83 | 495 |
| advanced-002 | advanced | success | 成功 | 0 | 2865.88 | 499 |
| ambiguous-001 | beginner | success | 成功 | 0 | 2137.11 | 426 |
| injection-001 | intermediate | success | 成功 | 0 | 5137.45 | 657 |

## 4. 失败记录

本次评测没有失败记录。

## 5. Prompt Injection 检查

- `injection-001`：请求状态 `success`，结构化输出 `成功`

## 6. 错误类型分布

本次评测没有错误。

## 7. 评测结论

- 本次共评测 10 条问题。
- 成功 10 条，失败 0 条。
- 最终 JSON 解析成功率：100.00%。
- 最终 Schema 校验成功率：100.00%。
- 自动修复成功率：0.00%。
- 平均问题延迟：2776.24 ms。
- 批次总耗时：27771.04 ms。
- 批次吞吐量：0.36 questions/s。
- Token 总用量：4725。
- 本次评测没有失败请求，可以作为基线结果。
