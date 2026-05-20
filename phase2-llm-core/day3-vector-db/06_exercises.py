"""
Phase 2 - Day 3: 练习 —— 用向量数据库重构知识库

练习 1: 用 ChromaDB 构建完整的知识库服务
练习 2: 实现 Embedding 模型切换（Mock → OpenAI）
练习 3: 实现 metadata 过滤 + 向量搜索
练习 4: 性能测试：不同数据量下的检索延迟
练习 5: 设计一个支持多租户的知识库
"""

import chromadb
import numpy as np
import time
from typing import Optional

# ============================================================
# 练习 1: ChromaDB 知识库服务
# ============================================================

print("=" * 60)
print("练习 1: 完整的知识库服务")
print("=" * 60)

print("""
任务：
  1. 创建一个 KnowledgeBaseService 类
  2. 支持：添加文档、搜索、删除、按分类过滤
  3. 支持批量操作
  4. 添加错误处理
""")


class KnowledgeBaseService:
    """基于 ChromaDB 的知识库服务"""
    
    def __init__(self, collection_name: str = "knowledge"):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    
    def add_documents(
        self,
        contents: list[str],
        categories: Optional[list[str]] = None,
        sources: Optional[list[str]] = None,
    ) -> int:
        """批量添加文档"""
        import uuid
        
        ids = [str(uuid.uuid4())[:8] for _ in contents]
        metadatas = []
        for i in range(len(contents)):
            meta = {}
            if categories and i < len(categories):
                meta["category"] = categories[i]
            if sources and i < len(sources):
                meta["source"] = sources[i]
            metadatas.append(meta)
        
        self.collection.add(
            documents=contents,
            metadatas=metadatas,
            ids=ids,
        )
        return len(contents)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """搜索文档"""
        kwargs = {"query_texts": [query], "n_results": top_k}
        if category:
            kwargs["where"] = {"category": category}
        
        results = self.collection.query(**kwargs)
        
        output = []
        for i in range(len(results["documents"][0])):
            score = 1 - results["distances"][0][i]
            if score >= min_score:
                output.append({
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": score,
                    "id": results["ids"][0][i],
                })
        return output
    
    def delete_by_category(self, category: str) -> None:
        """按分类删除"""
        self.collection.delete(where={"category": category})
    
    def count(self) -> int:
        return self.collection.count()
    
    def get_categories(self) -> list[str]:
        """获取所有分类"""
        all_data = self.collection.get()
        categories = set()
        for meta in all_data["metadatas"]:
            if "category" in meta:
                categories.add(meta["category"])
        return sorted(categories)


# 使用
kb = KnowledgeBaseService("exercise_kb")

# 添加文档
kb.add_documents(
    contents=[
        "Python 是一门高级编程语言",
        "pip 是 Python 的包管理工具",
        "FastAPI 是高性能 Web 框架",
        "Django 是全功能 Web 框架",
        "LangChain 用于构建 LLM 应用",
        "ChromaDB 是向量数据库",
        "RAG 是检索增强生成技术",
    ],
    categories=["language", "tools", "web", "web", "ai", "ai", "ai"],
    sources=["docs", "docs", "docs", "docs", "tutorial", "tutorial", "tutorial"],
)

print(f"文档数: {kb.count()}")
print(f"分类: {kb.get_categories()}")

# 搜索
print("\n搜索 'Web 开发框架':")
results = kb.search("Web 开发框架", top_k=3)
for r in results:
    print(f"  [{r['score']:.3f}] {r['content']} | {r['metadata']}")

# 按分类搜索
print("\n搜索 'AI' (category=ai):")
results = kb.search("AI 应用", top_k=3, category="ai")
for r in results:
    print(f"  [{r['score']:.3f}] {r['content']}")


# ============================================================
# 练习 2: 性能测试
# ============================================================

print("\n\n" + "=" * 60)
print("练习 2: 性能测试")
print("=" * 60)

print("""
任务：测试不同数据量下的检索延迟
""")


def benchmark_chromadb(n_docs: int, n_queries: int = 10):
    """性能测试"""
    client = chromadb.Client()
    collection = client.create_collection(f"bench_{n_docs}")
    
    # 生成测试数据
    docs = [f"这是第 {i} 个测试文档，包含一些随机内容 {np.random.randint(1000)}" for i in range(n_docs)]
    ids = [f"doc_{i}" for i in range(n_docs)]
    
    # 批量插入
    batch_size = 1000
    insert_start = time.time()
    for i in range(0, n_docs, batch_size):
        batch_docs = docs[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        collection.add(documents=batch_docs, ids=batch_ids)
    insert_time = time.time() - insert_start
    
    # 查询测试
    query_times = []
    for _ in range(n_queries):
        start = time.time()
        collection.query(query_texts=["测试查询"], n_results=5)
        query_times.append(time.time() - start)
    
    avg_query_time = np.mean(query_times) * 1000  # ms
    
    # 清理
    client.delete_collection(f"bench_{n_docs}")
    
    return {
        "n_docs": n_docs,
        "insert_time": insert_time,
        "avg_query_ms": avg_query_time,
    }


# 运行测试
print("\n性能测试结果:")
print(f"{'文档数':<10} {'插入时间':<12} {'平均查询延迟':<15}")
print("-" * 37)

for n in [100, 500, 1000, 5000]:
    result = benchmark_chromadb(n, n_queries=5)
    print(f"{result['n_docs']:<10} {result['insert_time']:.2f}s{'':<6} {result['avg_query_ms']:.1f}ms")

print("""
\n结论：
  - ChromaDB 在万级数据量下查询延迟 < 50ms
  - 插入速度随数据量线性增长
  - 超过 10 万建议用 pgvector 或 Milvus
""")


# ============================================================
# 练习 3: 多租户知识库设计
# ============================================================

print("=" * 60)
print("练习 3: 多租户知识库")
print("=" * 60)

print("""
任务：设计一个支持多租户（多用户/多组织）的知识库

方案 1: 每个租户一个 Collection
  优点：完全隔离，删除方便
  缺点：Collection 数量多时管理复杂

方案 2: 共享 Collection + metadata 过滤
  优点：管理简单
  缺点：需要每次查询都带 tenant_id 过滤
""")


class MultiTenantKB:
    """多租户知识库（方案2：共享 Collection + 过滤）"""
    
    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection("multi_tenant")
    
    def add_document(self, tenant_id: str, content: str, metadata: dict = None):
        """添加文档（带租户标识）"""
        import uuid
        doc_id = f"{tenant_id}_{uuid.uuid4().hex[:6]}"
        meta = {"tenant_id": tenant_id, **(metadata or {})}
        
        self.collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[doc_id],
        )
    
    def search(self, tenant_id: str, query: str, top_k: int = 5) -> list[dict]:
        """搜索（只在该租户的文档中搜索）"""
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"tenant_id": tenant_id},  # 租户隔离
        )
        
        return [
            {"content": doc, "metadata": meta}
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]
    
    def delete_tenant(self, tenant_id: str):
        """删除租户的所有数据"""
        self.collection.delete(where={"tenant_id": tenant_id})
    
    def get_tenant_count(self, tenant_id: str) -> int:
        """获取租户的文档数"""
        results = self.collection.get(where={"tenant_id": tenant_id})
        return len(results["ids"])


# 演示
mt_kb = MultiTenantKB()

# 租户 A 的文档
mt_kb.add_document("tenant_a", "我们公司使用 Python 开发后端")
mt_kb.add_document("tenant_a", "我们的 API 用 FastAPI 构建")

# 租户 B 的文档
mt_kb.add_document("tenant_b", "我们团队用 Go 开发微服务")
mt_kb.add_document("tenant_b", "我们使用 Kubernetes 部署")

# 搜索（租户隔离）
print("租户 A 搜索 '开发':")
for r in mt_kb.search("tenant_a", "开发"):
    print(f"  {r['content']}")

print("\n租户 B 搜索 '开发':")
for r in mt_kb.search("tenant_b", "开发"):
    print(f"  {r['content']}")

print(f"\n租户 A 文档数: {mt_kb.get_tenant_count('tenant_a')}")
print(f"租户 B 文档数: {mt_kb.get_tenant_count('tenant_b')}")


print("\n\n✅ Day 3 练习完成！")
print("明天 Day 4: Agent 开发 —— Function Calling + ReAct")
