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

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt