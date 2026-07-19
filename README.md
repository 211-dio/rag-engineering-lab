# Week 1 LLM Playground

一个使用 DeepSeek API 实现的工程化大模型调用项目。

## 功能

- DeepSeek与Mock客户端切换
- Pydantic配置校验
- 请求超时
- 有限重试
- 指数退避与Jitter
- Prompt模板和版本管理
- JSON结构化输出
- Pydantic Schema校验
- 最多一次格式修复
- Token、延迟和尝试次数统计
- 批量结果评测
- JSON结果保存
- 单元测试

## Day 4：结构化输出与真实 API 评测

### 今日完成

- 完成 DeepSeek 真实 API 接入
- 支持 deepseek-chat 和 deepseek-reasoner
- 增加 base_url、temperature、max_tokens 配置
- 实现 JSON 结构化输出
- 使用 Pydantic 完成结果校验
- 增加结构化输出失败后的自动修复
- 区分网络重试次数与格式修复次数
- 记录模型响应延迟和 Token 用量
- 实现批量评测与汇总指标
- 增加 JSON 解析成功率和 Schema 成功率
- 增加修复使用率与修复成功率
- 更新 DeepSeek 客户端单元测试
- 完成真实 DeepSeek API 冒烟验证
- 准备 10 条分层评测问题
- 增加 Prompt Injection 测试样例

### 验证结果

- Provider：DeepSeek
- Model：deepseek-reasoner
- 真实 API 调用成功
- JSON 解析成功
- Schema 校验成功
- 网络请求次数：1
- 修复次数：0
- 响应延迟：约 2.39 秒
- Token 用量：399

### 工程收获

- 单元测试与真实 API 集成测试应分离
- API Key 必须通过环境变量管理
- LLM 输出不能直接使用，必须经过解析与 Schema 校验
- 网络失败重试与内容格式修复是两种不同机制
- 评测结果需要同时记录质量、延迟和成本指标
