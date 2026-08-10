from __future__ import annotations

from pathlib import Path

from app.exceptions import ResultWriteError
from app.rag.dataset import load_eval_cases
from app.rag.eval_models import (
    RetrievalEvaluationOutput,
    RetrievedDocument,
)
from app.rag.eval_runner import (
    run_retrieval_evaluation,
)
from app.rag.retrievers import MockRetriever

def build_demo_retriever() -> MockRetriever:
    """构建用于离线冒烟评测的确定性检索器。"""

    return MockRetriever(
        responses_by_query={
            "什么是检索增强生成？": [
                RetrievedDocument(
                    document_id="doc-rag-intro",
                    content=(
                        "检索增强生成（RAG）会先从"
                        "外部知识库检索相关内容，再将"
                        "检索结果作为上下文交给大模型。"
                    ),
                    score=0.98,
                    rank=1,
                ),
                RetrievedDocument(
                    document_id="doc-agent-intro",
                    content=(
                        "Agent 通过规划、记忆和工具调用"
                        "完成复杂任务。"
                    ),
                    score=0.70,
                    rank=2,
                ),
            ],
            "RAG 为什么需要向量检索？": [
                RetrievedDocument(
                    document_id="doc-keyword-search",
                    content=(
                        "关键词检索根据词项匹配程度"
                        "召回相关文档。"
                    ),
                    score=0.93,
                    rank=1,
                ),
                RetrievedDocument(
                    document_id="doc-vector-search",
                    content=(
                        "向量检索将问题和文档映射到"
                        "向量空间，以语义相似度进行检索。"
                    ),
                    score=0.90,
                    rank=2,
                ),
            ],
            "知识库中不存在的测试问题": [],
        }
    )

def save_retrieval_evaluation(
    output: RetrievalEvaluationOutput,
    output_path: Path,
) -> None:
    """将检索评测结果保存为 UTF-8 JSON。"""

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            output.model_dump_json(
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ResultWriteError(
            (
                "Unable to write RAG evaluation "
                f"result: {output_path}"
            )
        ) from exc

def run_offline_retrieval_evaluation(
    input_path: Path,
    output_path: Path,
    k: int,
) -> RetrievalEvaluationOutput:
    """从数据文件执行一次离线检索评测。"""

    if k < 1:
        raise ValueError(
            "k must be greater than zero"
        )

    cases = load_eval_cases(input_path)

    retriever = build_demo_retriever()

    output = run_retrieval_evaluation(
        cases=cases,
        retriever=retriever,
        k=k,
    )

    save_retrieval_evaluation(
        output=output,
        output_path=output_path,
    )

    return output