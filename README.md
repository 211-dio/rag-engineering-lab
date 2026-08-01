# RAG Engineering Lab

一个基于 Python 构建的可评测 RAG 知识库问答系统，覆盖文档加载与分块、本地 Embedding、持久化向量索引、语义检索、检索评测、结构化输出、失败重试和结果分析。

## 核心能力

### RAG 检索

- Markdown、TXT 文档加载与分块
- 基于 BGE 的中文文本向量化
- 基于 NumPy 的持久化向量索引
- 余弦相似度与 Top-K 检索
- 相似度阈值过滤
- 元数据精确过滤
- 检索结果来源去重
- 索引构建、保存与重新加载

### 检索评测

- 支持有答案与无答案测试集
- 统计 Hit@K 和 MRR
- 统计无答案问题拒答准确率
- 支持不同 Top-K 和相似度阈值对比
- 保存结构化评测结果

### LLM 调用

- DeepSeek 与 Mock 客户端切换
- 支持 `deepseek-chat` 和 `deepseek-reasoner`
- 请求超时与有限重试
- 指数退避与 Jitter
- Prompt 模板和版本管理
- JSON Mode 与 Pydantic Schema 校验
- 结构化输出失败后最多修复一次
- 记录延迟、Token 和请求次数

### 工程能力

- Pydantic Settings 配置管理
- 环境变量管理 API Key
- 统一异常体系
- 控制台与文件日志
- JSON 批量评测结果
- Markdown 评测报告
- pytest 单元测试
- Mock 客户端隔离真实 API

## 系统流程

### 索引构建

```text
知识文档
    -> 文档加载
    -> 文本分块
    -> BGE Embedding
    -> NumPy 向量索引
    -> 索引持久化