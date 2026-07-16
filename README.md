# LLM Playground

一个用于学习大模型应用开发工程化基础的Python项目。

当前版本使用Mock LLM Client模拟模型调用，后续将接入云端API和Ollama本地模型。

## 当前功能

- 从JSON文件读取测试问题
- 使用统一的LLM客户端处理问题
- 记录模型名称和调用耗时
- 将结果保存为JSON
- 记录控制台与文件日志
- 对非法输入进行异常处理
- 使用pytest完成基础单元测试

## 环境要求

- Python 3.10+
- Git

## 安装

```bash
python -m venv .venv
```

激活虚拟环境后：

pip install -r requirements.txt

复制配置文件：

cp .env.example .env

Windows PowerShell：

Copy-Item .env.example .env

## 运行
```bash
python -m app.main
```

运行结果保存在：
data/results.json

日志保存在：
logs/app.log

## 测试

```bash
pytest -v
```

## 项目结构

```
app/        核心代码
data/       输入和输出数据
logs/       运行日志
tests/      单元测试
```

## 后续计划

- 接入OpenAI兼容API
- 接入Ollama本地模型
- 支持流式输出
- 支持多轮对话
- 使用FastAPI提供REST接口


