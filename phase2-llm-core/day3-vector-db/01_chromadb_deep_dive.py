"""
Phase 2 - Day 3: ChromaDB 深入 —— 最适合开发和小规模生产的向量数据库

Phase 1 你用 sklearn 的 TF-IDF 做向量检索，数据存在内存里。
实际项目需要：持久化、过滤、批量操作、并发访问。

ChromaDB 是最简单的向量数据库：
  - 零配置，pip install 就能用
  - 支持持久化（SQLite + 文件）
  - 内置 Embedding（不需要自己调 API）
  - 支持 metadata 过滤
  - 适合：开发、原型、小规模生产（<100万向量）

本文件内容：
  1. ChromaDB 基础操作
  2. Collection 管理
  3. Embedding 函数配置
  4. Metadata 过滤
  5. 持久化与部署
  6. 性能优化

运行方式: python 01_chromadb_deep_dive.py
依赖: pip install chromadb
"""

import chromadb
from chromadb.config import Settings

# ============================================================
# 1. ChromaDB 基础
# ============================================================

print("=" * 60)
print("1. ChromaDB 基础操作")
print("=" * 60)

print("""
ChromaDB 的核心概念：
  - Client: 数据库连接
  - Collection: 类似数据库的"表"，存储一组向量
  - Document: 文本内容
  - Embedding: 向量表示
  - Metadata: 附加信息（用于过滤）
  - ID: 文档唯一标识
""")

# --- 创建客户端 ---
# 内存模式（开发用）
client = chromadb.Client()

# 持久化模式（生产用）
# client = chromadb.PersistentClient(path="./chroma_data")

# 客户端-服务器模式（多进程/多机器）
# client = chromadb.HttpClient(host="localhost", port=8000)

# --- 创建 Collection ---
collection = client.create_collection(
    name="knowledge_base",
    metadata={"description": "学习笔记知识库"},
)

print(f"创建 Collection: {collection.name}")
print(f"当前文档数: {collection.count()}")

# --- 添加文档 ---
collection.add(
    documents=[
        "Python 是一门高级编程语言，由 Guido van Rossum 创建",
        "FastAPI 是基于 Starlette 的高性能 Web 框架",
        "LangChain 是构建 LLM 应用的开源框架",
        "Docker 是容器化平台，简化应用部署",
        "RAG 是检索增强生成技术，结合检索和生成",
        "pip 是 Python 官方的包管理工具",
        "Poetry 是现代的 Python 依赖管理工具",
        "ChromaDB 是开源的向量数据库",
    ],
    metadatas=[
        {"category": "language", "level": "beginner", "year": 2024},
        {"category": "web", "level": "intermediate", "year": 2024},
        {"category": "ai", "level": "intermediate", "year": 2024},
        {"category": "devops", "level": "beginner", "year": 2024},
        {"category": "ai", "level": "intermediate", "year": 2024},
        {"category": "tools", "level": "beginner", "year": 2024},
        {"category": "tools", "level": "intermediate", "year": 2024},
        {"category": "ai", "level": "beginner", "year": 2024},
    ],
    ids=[f"doc_{i}" for i in range(8)],
)

print(f"添加后文档数: {collection.count()}")


# ============================================================
# 2. 查询操作
# ============================================================

print("\n" + "=" * 60)
print("2. 查询操作")
print("=" * 60)

# --- 基本查询 ---
print("--- 基本语义查询 ---")
results = collection.query(
    query_texts=["Python 包管理"],
    n_results=3,
)

print(f"查询: 'Python 包管理'")
for i, (doc, meta, dist) in enumerate(zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
)):
    print(f"  {i+1}. [{dist:.4f}] {doc[:50]}...")
    print(f"     metadata: {meta}")

# --- 带 metadata 过滤的查询 ---
print("\n--- 带过滤的查询 ---")
results = collection.query(
    query_texts=["开发工具"],
    n_results=5,
    where={"category": "tools"},  # 只搜索 tools 类别
)

print(f"查询: '开发工具' (category=tools)")
for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"  {doc[:50]}... | {meta}")

# --- 复合过滤 ---
print("\n--- 复合过滤 ---")
results = collection.query(
    query_texts=["框架"],
    n_results=5,
    where={
        "$and": [
            {"level": "intermediate"},
            {"category": {"$in": ["ai", "web"]}},
        ]
    },
)

print(f"查询: '框架' (level=intermediate AND category in [ai, web])")
for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"  {doc[:50]}... | {meta}")


# ============================================================
# 3. CRUD 操作
# ============================================================

print("\n" + "=" * 60)
print("3. CRUD 操作")
print("=" * 60)

# --- 更新文档 ---
print("--- 更新文档 ---")
collection.update(
    ids=["doc_0"],
    documents=["Python 是最流行的编程语言之一，特别适合 AI 和数据科学"],
    metadatas=[{"category": "language", "level": "beginner", "year": 2025}],
)

# 验证更新
result = collection.get(ids=["doc_0"])
print(f"更新后: {result['documents'][0][:50]}...")

# --- Upsert（存在则更新，不存在则插入）---
print("\n--- Upsert ---")
collection.upsert(
    ids=["doc_8", "doc_0"],  # doc_8 是新的，doc_0 已存在
    documents=[
        "Kubernetes 是容器编排平台",
        "Python 是世界上最流行的编程语言",
    ],
    metadatas=[
        {"category": "devops", "level": "advanced", "year": 2024},
        {"category": "language", "level": "beginner", "year": 2025},
    ],
)
print(f"Upsert 后文档数: {collection.count()}")

# --- 删除 ---
print("\n--- 删除 ---")
collection.delete(ids=["doc_8"])
print(f"删除后文档数: {collection.count()}")

# 按条件删除
# collection.delete(where={"category": "devops"})

# --- 获取所有文档 ---
print("\n--- 获取所有文档 ---")
all_docs = collection.get()
print(f"总文档数: {len(all_docs['ids'])}")


# ============================================================
# 4. Embedding 函数配置
# ============================================================

print("\n" + "=" * 60)
print("4. Embedding 函数")
print("=" * 60)

print("""
ChromaDB 默认使用 all-MiniLM-L6-v2（本地模型，384 维）。
可以换成其他 Embedding：

  内置选项：
    - default: all-MiniLM-L6-v2（本地，免费）
    - OpenAIEmbeddingFunction: text-embedding-3-small
    - CohereEmbeddingFunction: embed-multilingual-v3.0
    - HuggingFaceEmbeddingFunction: 任意 HF 模型

  自定义：实现 EmbeddingFunction 接口
""")

# 使用 OpenAI Embedding（需要 API Key）
openai_example = """
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

embedding_fn = OpenAIEmbeddingFunction(
    api_key="sk-xxx",
    model_name="text-embedding-3-small",
)

collection = client.create_collection(
    name="openai_collection",
    embedding_function=embedding_fn,
)
"""
print("OpenAI Embedding 示例:")
print(openai_example)

# 自定义 Embedding 函数
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
import numpy as np


class SimpleEmbeddingFunction(EmbeddingFunction):
    """
    自定义 Embedding 函数示例
    实际项目中可以接入任何 Embedding 服务
    """
    
    def __call__(self, input: Documents) -> Embeddings:
        """把文本转成向量"""
        # 这里用随机向量模拟（实际用真正的 Embedding 模型）
        embeddings = []
        for text in input:
            # 用文本长度和字符 hash 生成伪向量
            np.random.seed(hash(text) % 2**32)
            vec = np.random.randn(384).tolist()
            embeddings.append(vec)
        return embeddings


# 使用自定义 Embedding
custom_collection = client.create_collection(
    name="custom_embedding",
    embedding_function=SimpleEmbeddingFunction(),
)
print("自定义 Embedding 函数创建成功")


# ============================================================
# 5. 高级过滤
# ============================================================

print("\n" + "=" * 60)
print("5. 高级过滤语法")
print("=" * 60)

print("""
ChromaDB 支持丰富的过滤条件：

  基本比较：
    {"field": "value"}              # 等于
    {"field": {"$ne": "value"}}     # 不等于
    {"field": {"$gt": 10}}          # 大于
    {"field": {"$gte": 10}}         # 大于等于
    {"field": {"$lt": 10}}          # 小于
    {"field": {"$lte": 10}}         # 小于等于
    {"field": {"$in": [1, 2, 3]}}   # 在列表中
    {"field": {"$nin": [1, 2, 3]}}  # 不在列表中

  逻辑组合：
    {"$and": [条件1, 条件2]}         # 且
    {"$or": [条件1, 条件2]}          # 或

  文档内容过滤（where_document）：
    {"$contains": "关键词"}          # 包含
    {"$not_contains": "关键词"}      # 不包含
""")

# 示例
print("--- 过滤示例 ---")

# 年份 >= 2025
results = collection.query(
    query_texts=["编程语言"],
    n_results=5,
    where={"year": {"$gte": 2025}},
)
print(f"year >= 2025: {len(results['documents'][0])} 个结果")

# 文档内容包含 "Python"
results = collection.query(
    query_texts=["工具"],
    n_results=5,
    where_document={"$contains": "Python"},
)
print(f"内容包含 'Python': {len(results['documents'][0])} 个结果")
for doc in results["documents"][0]:
    print(f"  {doc[:50]}...")


# ============================================================
# 6. 持久化与部署
# ============================================================

print("\n" + "=" * 60)
print("6. 持久化与部署模式")
print("=" * 60)

print("""
三种部署模式：

  1. 内存模式（开发）
     client = chromadb.Client()
     - 重启丢失
     - 最快
     - 适合：单元测试、快速原型

  2. 持久化模式（单机生产）
     client = chromadb.PersistentClient(path="./chroma_data")
     - 数据存磁盘（SQLite + parquet）
     - 重启不丢失
     - 适合：单机部署、中小规模

  3. 客户端-服务器模式（多机生产）
     # 启动服务器
     chroma run --host 0.0.0.0 --port 8000 --path ./chroma_data
     
     # 客户端连接
     client = chromadb.HttpClient(host="localhost", port=8000)
     - 支持多客户端并发
     - 可以独立扩展
     - 适合：多服务共享、团队协作

Docker 部署：
  docker run -p 8000:8000 chromadb/chroma

容量参考：
  - 100K 向量（384维）：约 150MB 内存
  - 1M 向量（384维）：约 1.5GB 内存
  - 超过 1M 建议用 Milvus 或 pgvector
""")


# ============================================================
# 7. 实战：构建知识库服务
# ============================================================

print("=" * 60)
print("7. 实战：知识库服务封装")
print("=" * 60)

from typing import Optional
from dataclasses import dataclass


@dataclass
class SearchResult:
    content: str
    metadata: dict
    score: float
    doc_id: str


class KnowledgeBase:
    """
    基于 ChromaDB 的知识库服务
    
    封装常用操作，提供简洁的 API
    """
    
    def __init__(
        self,
        collection_name: str = "knowledge",
        persist_path: Optional[str] = None,
    ):
        if persist_path:
            self.client = chromadb.PersistentClient(path=persist_path)
        else:
            self.client = chromadb.Client()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )
    
    def add_documents(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> int:
        """批量添加文档"""
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4())[:8] for _ in texts]
        
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        self.collection.upsert(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )
        return len(texts)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[dict] = None,
        where_document: Optional[dict] = None,
    ) -> list[SearchResult]:
        """语义搜索"""
        kwargs = {
            "query_texts": [query],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document
        
        results = self.collection.query(**kwargs)
        
        search_results = []
        for i in range(len(results["documents"][0])):
            # ChromaDB 返回的是距离（越小越相似），转成相似度分数
            distance = results["distances"][0][i]
            score = 1 - distance  # 余弦距离转相似度
            
            search_results.append(SearchResult(
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
                score=score,
                doc_id=results["ids"][0][i],
            ))
        
        return search_results
    
    def delete_by_ids(self, ids: list[str]):
        """按 ID 删除"""
        self.collection.delete(ids=ids)
    
    def delete_by_filter(self, where: dict):
        """按条件删除"""
        self.collection.delete(where=where)
    
    def count(self) -> int:
        """文档总数"""
        return self.collection.count()
    
    def clear(self):
        """清空所有文档"""
        # ChromaDB 没有 truncate，需要删除重建
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )


# 使用
kb = KnowledgeBase(collection_name="demo_kb")

# 添加文档
kb.add_documents(
    texts=[
        "Python 是最流行的编程语言之一",
        "FastAPI 支持异步和自动文档生成",
        "Docker 让应用部署变得简单可重复",
    ],
    metadatas=[
        {"topic": "python"},
        {"topic": "web"},
        {"topic": "devops"},
    ],
)

# 搜索
results = kb.search("Web 开发框架", top_k=2)
print(f"\n搜索 'Web 开发框架':")
for r in results:
    print(f"  [{r.score:.3f}] {r.content} | {r.metadata}")

print(f"\n知识库文档数: {kb.count()}")


print("\n\n✅ Day 3 - Part 1 完成！")
print("下一步: 02_pgvector.py —— pgvector: SQL + 向量的完美结合")
