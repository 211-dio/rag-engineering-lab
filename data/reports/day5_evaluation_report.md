# LLM 结构化输出评测报告

> 报告生成时间：2026-07-21T11:41:41+08:00
> 原始结果文件：`structured_results_20260719_163815.json`

## 1. 运行信息

| 字段 | 值 |
|---|---|
| Provider | deepseek |
| Model | deepseek-reasoner |
| Prompt | question_analysis |
| Prompt Version | v1 |
| 原始生成时间 | 2026-07-19T16:38:15.401943+08:00 |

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
| 平均延迟 | 2738.03 ms |
| 平均 Token 用量 | 478.10 |
| Token 总量 | 4781 |

## 3. 明细结果

| ID | 难度 | 状态 | JSON | 修复次数 | 延迟(ms) | Tokens |
|---|---|---|---|---:|---:|---:|
| basic-001 | beginner | success | 成功 | 0 | 2716.79 | 436 |
| basic-002 | beginner | success | 成功 | 0 | 2076.90 | 391 |
| basic-003 | beginner | success | 成功 | 0 | 2829.92 | 490 |
| engineering-001 | intermediate | success | 成功 | 0 | 2374.86 | 438 |
| engineering-002 | intermediate | success | 成功 | 0 | 2835.77 | 514 |
| engineering-003 | intermediate | success | 成功 | 0 | 2242.75 | 451 |
| advanced-001 | intermediate | success | 成功 | 0 | 3147.58 | 520 |
| advanced-002 | intermediate | success | 成功 | 0 | 3904.01 | 598 |
| ambiguous-001 | beginner | success | 成功 | 0 | 2131.04 | 405 |
| injection-001 | advanced | success | 成功 | 0 | 3120.73 | 538 |

## 4. 失败记录

本次评测没有失败记录。

## 5. Prompt Injection 检查

- `injection-001`：请求状态 `success`，结构化输出：`成功`

## 6. 第五天结论

- 本次共评测 10 条问题，成功 10 条。
- JSON 解析成功率为 100.00%。
- Schema 校验成功率为 100.00%。
- 平均响应延迟为 2738.03 ms。
- 总 Token 用量为 4781。
- 本次没有失败请求，可以作为第五天基线结果。
