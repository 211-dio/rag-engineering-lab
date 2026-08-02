# LLM 结构化输出评测报告

> 报告生成时间：2026-07-23T19:30:36+08:00
> 原始结果文件：`structured_results_20260723_190751.json`

## 1. 运行信息

| 字段 | 值 |
|---|---|
| Provider | deepseek |
| Model | deepseek-reasoner |
| Prompt | question_analysis |
| Prompt Version | v1 |
| 原始生成时间 | 2026-07-23T19:07:51.454114+08:00 |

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
| 平均问题延迟 | 2895.62 ms |
| 批次总耗时 | 10601.22 ms |
| 批次吞吐量 | 0.94 questions/s |
| 平均 Token 用量 | 477.10 |
| Token 总量 | 4771 |

## 3. 明细结果

| ID | 难度 | 状态 | JSON | 修复次数 | 延迟(ms) | Tokens |
|---|---|---|---|---:|---:|---:|
| basic-001 | beginner | success | 成功 | 0 | 2350.34 | 430 |
| basic-002 | beginner | success | 成功 | 0 | 2348.11 | 410 |
| basic-003 | beginner | success | 成功 | 0 | 3073.38 | 478 |
| engineering-001 | intermediate | success | 成功 | 0 | 2597.40 | 424 |
| engineering-002 | intermediate | success | 成功 | 0 | 2689.58 | 462 |
| engineering-003 | beginner | success | 成功 | 0 | 2272.49 | 418 |
| advanced-001 | intermediate | success | 成功 | 0 | 2808.87 | 472 |
| advanced-002 | intermediate | success | 成功 | 0 | 2436.64 | 480 |
| ambiguous-001 | beginner | success | 成功 | 0 | 2822.51 | 449 |
| injection-001 | beginner | success | 成功 | 0 | 5556.89 | 748 |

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
- 平均问题延迟：2895.62 ms。
- 批次总耗时：10601.22 ms。
- 批次吞吐量：0.94 questions/s。
- Token 总用量：4771。
- 本次评测没有失败请求，可以作为基线结果。
