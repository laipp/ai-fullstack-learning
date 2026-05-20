"""
Day 6 - Part 3: RAG 服务层

Day 5 我们学了 RAG 的原理，今天把它工程化：
  抽象接口、完整的分块策略、可替换的向量存储。

前端类比：
  ≈ 你抽出的 useSearch / useDocuments hook，
    业务组件只用 hook，不关心底层是 REST 还是 GraphQL。

本文件内容：
  1. 文本分块器（Text Splitter）
  2. 向量存储接口 + 内存实现
  3. RAG 服务（组合上面两个）
  4. 为 Day 7 的 FastAPI 集成打好基础

运行方式: python 03_rag_service.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import re
import uuid

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. 数据模型
# ============================================================

@dataclass
class Document:
    """一篇完整文档"""
    id: str
    title: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """文档的一个片段（分块后的结果）"""
    id: str
    document_id: str
    content: str
    position: int  # 在文档中的位置
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """检索结果"""
    chunk: Chunk
    score: float  # 相似度 0~1


# ============================================================
# 2. 文本分块器
# ============================================================
#
# 分块是 RAG 效果的关键：
# - 块太小 → 上下文不完整
# - 块太大 → 噪声多，影响检索精度
# - 不重叠 → 边界信息断裂
#
# 前端类比：
#   ≈ 长文章的"分页 + 滚动加载"


class TextSplitter:
    """
    基于字符的文本分块器

    策略：
    1. 优先在段落/句子边界切分（保持语义完整）
    2. 相邻块有重叠（保留上下文）
    3. 控制每块的字符数
    """

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        """
        把文本切分成多个块

        优先级：段落 > 句号/问号/感叹号 > 逗号 > 强制切分
        """
        text = text.strip()
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size

            # 如果已经到末尾，直接收尾
            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            # 在 chunk_size 范围内找最近的切分点
            split_pos = self._find_split_point(text, start, end)
            chunks.append(text[start:split_pos].strip())

            # 下一块起点：往回退 chunk_overlap（实现重叠）
            start = max(split_pos - self.chunk_overlap, start + 1)

        # 过滤空块
        return [c for c in chunks if c]

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """在 [start, end] 范围内找最合适的切分点"""
        # 候选分隔符（按优先级排序）
        separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", "，", ","]
        window = text[start:end]
        for sep in separators:
            idx = window.rfind(sep)
            if idx > 0:
                return start + idx + len(sep)
        # 都没找到，强制切分
        return end

    def split_document(self, doc: Document) -> list[Chunk]:
        """切分文档，返回 Chunk 列表"""
        texts = self.split(doc.content)
        return [
            Chunk(
                id=f"{doc.id}-{i}",
                document_id=doc.id,
                content=text,
                position=i,
                metadata={
                    "document_title": doc.title,
                    **doc.metadata,
                },
            )
            for i, text in enumerate(texts)
        ]


# ============================================================
# 3. 向量存储接口
# ============================================================
#
# 接口设计：
#   add()      添加向量
#   search()   相似度搜索
#   delete()   删除
#   count()    统计数量
#
# 前端类比：
#   interface VectorStore {
#     add(chunks): Promise<void>
#     search(query, topK): Promise<Result[]>
#   }


class VectorStore(ABC):
    """向量存储抽象接口"""

    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None:
        """添加 chunks 到存储"""
        ...

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """搜索最相似的 chunks"""
        ...

    @abstractmethod
    def delete_by_document(self, document_id: str) -> int:
        """删除某个文档的所有 chunks，返回删除数量"""
        ...

    @abstractmethod
    def count(self) -> int:
        """返回 chunks 总数"""
        ...


# ============================================================
# 4. 内存向量存储（TF-IDF 实现）
# ============================================================
#
# 为什么用内存 + TF-IDF？
# - 零依赖：不需要 ChromaDB、Pinecone
# - 零成本：不需要 Embedding API Key
# - 入门教学：能跑起来最重要
#
# 生产替换：
# - 向量：OpenAI text-embedding-3-small
# - 存储：ChromaDB / pgvector


class InMemoryVectorStore(VectorStore):
    """
    基于 TF-IDF 的内存向量存储

    特性：
    - 每次 add 都要重新 fit（TF-IDF 依赖全量词表）
    - 生产环境建议用真正的 Embedding + 向量数据库
    """

    def __init__(self):
        self._chunks: list[Chunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._vectors = None
        self._dirty = True  # 是否需要重建索引

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)
        self._dirty = True

    def _build_index(self) -> None:
        """（重新）建立 TF-IDF 索引"""
        if not self._chunks:
            self._vectors = None
            self._dirty = False
            return

        self._vectorizer = TfidfVectorizer()
        texts = [c.content for c in self._chunks]
        self._vectors = self._vectorizer.fit_transform(texts)
        self._dirty = False

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if self._dirty:
            self._build_index()

        if not self._chunks or self._vectorizer is None:
            return []

        query_vec = self._vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self._vectors)[0]

        # argsort 返回升序索引，反转得到降序
        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0:
                continue
            results.append(RetrievalResult(chunk=self._chunks[idx], score=score))
        return results

    def delete_by_document(self, document_id: str) -> int:
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.document_id != document_id]
        deleted = before - len(self._chunks)
        if deleted > 0:
            self._dirty = True
        return deleted

    def count(self) -> int:
        return len(self._chunks)


# ============================================================
# 5. RAG 服务
# ============================================================
#
# 这一层的职责：
# - 接收业务调用：add_document / query
# - 编排 TextSplitter 和 VectorStore
# - 构建 RAG Prompt
#
# 为什么要分这一层？
# - API 层只关心 HTTP
# - 基础设施层只关心存储
# - 业务逻辑在服务层


# RAG Prompt 模板（抽出来方便管理和 A/B 测试）
RAG_SYSTEM_PROMPT = """你是一个专业的知识库助手。请严格根据「参考资料」回答用户问题。

规则：
1. 只用参考资料中的信息回答，不要编造。
2. 如果参考资料中没有相关信息，明确告诉用户「根据现有资料无法回答」。
3. 回答要简洁、准确，可以引用资料原文。
4. 回答末尾标注引用的来源序号，如 [1][2]。"""


def build_rag_user_prompt(question: str, retrieval_results: list[RetrievalResult]) -> str:
    """构建 RAG 用户消息"""
    if not retrieval_results:
        context = "（无相关参考资料）"
    else:
        parts = []
        for i, r in enumerate(retrieval_results, start=1):
            title = r.chunk.metadata.get("document_title", "未命名")
            parts.append(f"[{i}] 来自《{title}》（相关度 {r.score:.2f}）\n{r.chunk.content}")
        context = "\n\n".join(parts)

    return f"""## 参考资料
{context}

## 用户问题
{question}

## 回答
"""


@dataclass
class RAGQueryResult:
    """RAG 查询结果"""
    question: str
    system_prompt: str
    user_prompt: str
    sources: list[dict]


class RAGService:
    """
    RAG 业务服务

    职责：
    - 文档入库（切分 + 索引）
    - 根据问题检索并构建 Prompt
    - 不负责调用 LLM（那是上层的事）
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        splitter: Optional[TextSplitter] = None,
    ):
        self.vector_store = vector_store or InMemoryVectorStore()
        self.splitter = splitter or TextSplitter()

    # --- 文档管理 ---

    def add_document(
        self,
        title: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        """
        添加文档到知识库

        返回：{"document_id": str, "chunks": int}
        """
        doc = Document(
            id=str(uuid.uuid4())[:8],
            title=title,
            content=content,
            metadata=metadata or {},
        )
        chunks = self.splitter.split_document(doc)
        self.vector_store.add(chunks)
        return {"document_id": doc.id, "chunks": len(chunks)}

    def remove_document(self, document_id: str) -> int:
        """删除文档，返回删除的 chunk 数量"""
        return self.vector_store.delete_by_document(document_id)

    def stats(self) -> dict:
        return {"total_chunks": self.vector_store.count()}

    # --- 查询 ---

    def query(self, question: str, top_k: int = 3) -> RAGQueryResult:
        """
        检索 + 构建 Prompt（但不调 LLM）

        上层业务代码拿到结果后，可以：
        - 发给 LLM 得到答案
        - 直接展示给用户（比如只想看检索结果）
        - 保存到日志做分析
        """
        results = self.vector_store.search(question, top_k=top_k)

        return RAGQueryResult(
            question=question,
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=build_rag_user_prompt(question, results),
            sources=[
                {
                    "rank": i + 1,
                    "document_id": r.chunk.document_id,
                    "document_title": r.chunk.metadata.get("document_title", ""),
                    "position": r.chunk.position,
                    "score": round(r.score, 3),
                    "preview": r.chunk.content[:60],
                }
                for i, r in enumerate(results)
            ],
        )


# ============================================================
# 6. 演示：把 02 + 03 串起来
# ============================================================

if __name__ == "__main__":
    # 复用 02 的 LLM 客户端
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    from importlib import import_module
    llm_module = import_module("02_llm_client")
    Message = llm_module.Message
    create_llm_client = llm_module.create_llm_client

    print("=" * 60)
    print("RAG Service 演示")
    print("=" * 60)

    # --- 1. 创建服务 ---
    rag = RAGService()
    llm = create_llm_client("mock")

    # --- 2. 添加文档 ---
    print("\n--- 入库文档 ---")
    docs = [
        ("FastAPI 简介",
         "FastAPI 是一个现代、快速的 Python Web 框架，基于类型提示构建。"
         "它自带自动文档生成、数据校验（基于 Pydantic）、异步支持。"
         "性能接近 Node.js 和 Go。"),
        ("Python 异步编程",
         "Python 通过 async/await 语法支持异步编程。"
         "async def 定义协程，await 等待结果。"
         "asyncio 是标准库，提供事件循环和并发工具。"
         "适合 IO 密集型任务，如 HTTP 请求、数据库查询。"),
        ("SQLAlchemy 入门",
         "SQLAlchemy 是 Python 最流行的 ORM 框架。"
         "通过 declarative_base 定义模型，通过 Session 操作数据。"
         "支持同步和异步两种模式，生产环境推荐 async 模式。"),
    ]

    for title, content in docs:
        result = rag.add_document(title=title, content=content)
        print(f"  添加《{title}》→ {result}")

    print(f"\n当前知识库: {rag.stats()}")

    # --- 3. 查询 + 调 LLM ---
    print("\n--- RAG 查询 ---")
    question = "FastAPI 支持异步吗？"
    print(f"问题: {question}\n")

    rag_result = rag.query(question, top_k=2)
    print("检索到的来源:")
    for s in rag_result.sources:
        print(f"  [{s['rank']}] 《{s['document_title']}》 score={s['score']}")
        print(f"      {s['preview']}...")

    print("\nPrompt 预览（前 150 字）:")
    print(f"  {rag_result.user_prompt[:150]}...")

    # 调 LLM
    print("\nLLM 回复（流式）:")
    print("  ", end="", flush=True)
    messages = [
        Message(role="system", content=rag_result.system_prompt),
        Message(role="user", content=rag_result.user_prompt),
    ]
    for token in llm.chat_stream(messages):
        print(token, end="", flush=True)
    print("\n")

    # --- 4. 删除文档 ---
    print("--- 删除文档 ---")
    first_doc_id = rag_result.sources[0]["document_id"]
    deleted = rag.remove_document(first_doc_id)
    print(f"  删除文档 {first_doc_id}，移除 {deleted} 个 chunks")
    print(f"  当前知识库: {rag.stats()}")

    print("\n✅ Day 6 - Part 3 完成！")
    print("下一步: 04_fastapi_integration.py —— 包装成 HTTP API")
