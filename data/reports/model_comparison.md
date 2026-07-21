# DeepSeek 模型对比评测报告

> 报告生成时间：2026-07-21T19:10:57+08:00
> 对比文件：`structured_results_20260721_123308.json`、`structured_results_20260721_124747.json`

## 1. 对比对象

| 字段 | 第一个模型 | 第二个模型 |
|---|---|---|
| Model | deepseek-chat | deepseek-reasoner |
| Provider | deepseek | deepseek |
| Prompt | question_analysis | question_analysis |
| Prompt Version | v1 | v1 |
| 样例数 | 10 | 10 |

## 2. 核心指标

| 指标 | deepseek-chat | deepseek-reasoner | 结果 |
|---|---:|---:|---|
| 成功率 | 100.00% | 100.00% | 持平 |
| JSON 解析成功率 | 100.00% | 100.00% | 持平 |
| Schema 校验成功率 | 100.00% | 100.00% | 持平 |
| 平均延迟(ms) | 1584.64 | 2155.91 | deepseek-chat |
| 平均 Token | 362 | 452.10 | deepseek-chat |
| Token 总量 | 3620 | 4521 | deepseek-chat |
| 自动修复次数 | 0 | 0 | 持平 |

## 3. 效率分析

- `deepseek-chat` 的平均延迟更低，相对另一个模型降低 26.50%。
- `deepseek-chat` 的平均 Token 用量更低，相对另一个模型降低 19.93%。
- 两个模型的问题集合一致，共 10 条。

## 4. 结论

- 两个模型在当前结构化输出指标上表现持平。
- 在当前任务中，`deepseek-chat` 同时具有更低延迟和更低 Token 用量，更适合作为默认模型。
- 当前评测没有答案正确性或语义质量评分，因此不能据此判断哪个模型推理能力更强。
- 后续应增加复杂推理题、参考答案和LLM-as-Judge 或人工评分。
