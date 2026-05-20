"""
Phase 2 - Day 2: 练习 —— 实现一个完整的高级 RAG 系统

把今天学的所有技术组合起来：
  - 高级分块（Parent-Child）
  - 混合检索（向量 + BM25 + RRF）
  - 查询改写（Multi-Query）
  - 上下文压缩
  - Reranker

练习 1: 实现混合检索 + Reranker
练习 2: 实现 Multi-Query + 结果合并
练习 3: 构建完整的高级 RAG Pipeline
练习 4: 评估对比（基础 RAG vs 高级 RAG）
"""

# ============================================================
# 练习 1: 混合检索 + Reranker
# ============================================================

print("=" * 60)
print("练习 1: 混合检索 + Reranker")
print("=" * 60)

print("""
任务：
  1. 准备一组测试文档（至少 10 个）
  2. 实现 BM25 检索
  3. 实现向量检索（TF-IDF 模拟）
  4. 用 RRF 融合两种结果
  5. 实现简单的 Reranker
  6. 对比：纯向量 vs 纯 BM25 vs 混合 vs 混合+Rerank
""")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import jieba

# 测试文档
documents = [
    "pip 是 Python 官方的包管理工具，用于安装和管理第三方库",
    "Poetry 是现代的 Python 依赖管理工具，支持锁文件和虚拟环境",
    "uv 是用 Rust 编写的超快 Python 包管理器，兼容 pip",
    "conda 是 Anaconda 提供的包管理器，特别适合数据科学",
    "FastAPI 是高性能的 Python Web 框架，基于 Starlette",
    "Django 是全功能的 Python Web 框架，自带 ORM 和管理后台",
    "Flask 是轻量级的 Python Web 框架，灵活可扩展",
    "LangChain 是构建 LLM 应用的开源框架",
    "LlamaIndex 专注于数据索引和检索，适合 RAG 应用",
    "ChromaDB 是开源的向量数据库，适合本地开发",
    "Docker 是容器化平台，让应用部署更简单",
    "Kubernetes 是容器编排平台，管理大规模容器集群",
]

# --- 实现 ---

# BM25
tokenized_docs = [list(jieba.cut(doc)) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# 向量检索
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)


def bm25_search(query: str, top_k: int = 5) -> list[tuple[int, float]]:
    """BM25 检索，返回 (index, score) 列表"""
    tokens = list(jieba.cut(query))
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


def vector_search(query: str, top_k: int = 5) -> list[tuple[int, float]]:
    """向量检索，返回 (index, score) 列表"""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, doc_vectors)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


def rrf_fusion(
    results_list: list[list[tuple[int, float]]],
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """RRF 融合多个检索结果"""
    rrf_scores: dict[int, float] = {}
    
    for results in results_list:
        for rank, (idx, _) in enumerate(results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank + 1)
    
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results[:top_k]


def simple_rerank(query: str, candidates: list[tuple[int, float]], top_k: int = 3) -> list[tuple[int, float]]:
    """简单 Reranker：用 query-doc 拼接后的相似度重排"""
    query_words = set(jieba.cut(query))
    scored = []
    for idx, _ in candidates:
        doc_words = set(jieba.cut(documents[idx]))
        # Jaccard 相似度
        intersection = len(query_words & doc_words)
        union = len(query_words | doc_words)
        score = intersection / union if union > 0 else 0
        scored.append((idx, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# 测试
query = "Python 包管理工具"
print(f"\n查询: {query}\n")

# 纯向量
v_results = vector_search(query, top_k=5)
print("向量检索 Top 3:")
for idx, score in v_results[:3]:
    print(f"  [{score:.3f}] {documents[idx][:40]}...")

# 纯 BM25
b_results = bm25_search(query, top_k=5)
print("\nBM25 检索 Top 3:")
for idx, score in b_results[:3]:
    print(f"  [{score:.3f}] {documents[idx][:40]}...")

# 混合 (RRF)
hybrid_results = rrf_fusion([v_results, b_results], top_k=5)
print("\n混合检索 (RRF) Top 3:")
for idx, score in hybrid_results[:3]:
    print(f"  [{score:.4f}] {documents[idx][:40]}...")

# 混合 + Rerank
reranked = simple_rerank(query, hybrid_results, top_k=3)
print("\n混合 + Rerank Top 3:")
for idx, score in reranked:
    print(f"  [{score:.3f}] {documents[idx][:40]}...")


# ============================================================
# 练习 2: Multi-Query + 结果合并
# ============================================================

print("\n\n" + "=" * 60)
print("练习 2: Multi-Query 扩展检索")
print("=" * 60)

print("""
任务：
  1. 对用户查询生成 3 个变体
  2. 每个变体分别检索
  3. 合并结果（RRF）
  4. 对比单查询 vs 多查询的召回率
""")


def generate_query_variants(query: str) -> list[str]:
    """生成查询变体（模拟 LLM）"""
    variants = [query]
    
    # 简单规则生成变体
    if "包管理" in query:
        variants.extend([
            "Python 依赖管理工具 pip poetry",
            "如何安装 Python 第三方库",
            "Python 项目依赖管理最佳实践",
        ])
    elif "Web 框架" in query:
        variants.extend([
            "Python Web 开发框架对比",
            "FastAPI Django Flask 区别",
            "Python 后端框架选择",
        ])
    else:
        variants.extend([
            f"{query} 详细介绍",
            f"{query} 使用方法",
        ])
    
    return variants


def multi_query_search(query: str, top_k: int = 5) -> list[tuple[int, float]]:
    """Multi-Query 检索"""
    variants = generate_query_variants(query)
    
    all_results = []
    for variant in variants:
        results = vector_search(variant, top_k=top_k)
        all_results.append(results)
    
    # RRF 融合所有变体的结果
    return rrf_fusion(all_results, top_k=top_k)


# 对比
query = "Python 包管理"
print(f"\n查询: {query}")

single_results = vector_search(query, top_k=5)
multi_results = multi_query_search(query, top_k=5)

print(f"\n单查询结果 ({len(single_results)} 个):")
for idx, score in single_results[:5]:
    print(f"  {documents[idx][:50]}...")

print(f"\n多查询结果 ({len(multi_results)} 个):")
for idx, score in multi_results[:5]:
    print(f"  {documents[idx][:50]}...")

# 看多查询是否召回了更多相关文档
single_ids = set(idx for idx, _ in single_results)
multi_ids = set(idx for idx, _ in multi_results)
new_docs = multi_ids - single_ids
print(f"\n多查询额外召回了 {len(new_docs)} 个文档")


# ============================================================
# 练习 3: 完整的高级 RAG Pipeline
# ============================================================

print("\n\n" + "=" * 60)
print("练习 3: 完整的高级 RAG Pipeline")
print("=" * 60)

print("""
任务：把所有组件串起来，构建完整的高级 RAG：
  查询改写 → 混合检索 → Reranker → 上下文压缩 → LLM 生成
""")

import re


class AdvancedRAGPipeline:
    """完整的高级 RAG Pipeline"""
    
    def __init__(self, documents: list[str]):
        self.documents = documents
        # 初始化检索组件
        self.tokenized_docs = [list(jieba.cut(doc)) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
        self.vectorizer = TfidfVectorizer()
        self.doc_vectors = self.vectorizer.fit_transform(documents)
    
    def _vector_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_vectors)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]
    
    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]
    
    def _hybrid_search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        v_results = self._vector_search(query, top_k)
        b_results = self._bm25_search(query, top_k)
        return rrf_fusion([v_results, b_results], top_k=top_k)
    
    def _multi_query_search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        variants = generate_query_variants(query)
        all_results = [self._hybrid_search(v, top_k) for v in variants]
        return rrf_fusion(all_results, top_k=top_k)
    
    def _rerank(self, query: str, candidates: list[tuple[int, float]], top_k: int = 5) -> list[tuple[int, float]]:
        query_words = set(jieba.cut(query))
        scored = []
        for idx, _ in candidates:
            doc_words = set(jieba.cut(self.documents[idx]))
            intersection = len(query_words & doc_words)
            union = len(query_words | doc_words)
            score = intersection / union if union > 0 else 0
            scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    
    def _compress_context(self, query: str, doc_indices: list[int]) -> str:
        """简单的上下文压缩：只保留包含查询关键词的句子"""
        query_keywords = set(jieba.cut(query))
        relevant_parts = []
        
        for idx in doc_indices:
            doc = self.documents[idx]
            # 简单压缩：如果文档短就直接用
            if len(doc) < 100:
                relevant_parts.append(doc)
            else:
                # 按句子切分，保留相关的
                sentences = re.split(r'[。.！!？?\n]+', doc)
                for sent in sentences:
                    sent_words = set(jieba.cut(sent))
                    if len(query_keywords & sent_words) > 0:
                        relevant_parts.append(sent.strip())
        
        return "\n".join(relevant_parts) if relevant_parts else "\n".join(
            self.documents[idx] for idx in doc_indices
        )
    
    def answer(self, query: str, top_k: int = 3) -> dict:
        """完整的高级 RAG 流程"""
        # Step 1: Multi-Query + 混合检索
        candidates = self._multi_query_search(query, top_k=10)
        
        # Step 2: Reranker
        reranked = self._rerank(query, candidates, top_k=top_k)
        
        # Step 3: 上下文压缩
        doc_indices = [idx for idx, _ in reranked]
        context = self._compress_context(query, doc_indices)
        
        # Step 4: 生成回答（模拟 LLM）
        answer = f"根据检索到的信息：{context[:200]}"
        
        return {
            "query": query,
            "candidates_count": len(candidates),
            "final_docs": [self.documents[idx][:50] for idx, _ in reranked],
            "context_length": len(context),
            "answer": answer,
        }


# 使用
pipeline = AdvancedRAGPipeline(documents)

test_queries = ["Python 包管理工具", "Web 框架选择", "LLM 应用开发"]

print("\n高级 RAG Pipeline 测试:\n")
for query in test_queries:
    result = pipeline.answer(query)
    print(f"查询: {query}")
    print(f"  候选数: {result['candidates_count']}")
    print(f"  最终文档: {result['final_docs']}")
    print(f"  上下文长度: {result['context_length']} 字符")
    print()


# ============================================================
# 练习 4: 基础 vs 高级 RAG 对比
# ============================================================

print("=" * 60)
print("练习 4: 效果对比")
print("=" * 60)

print("""
任务：
  对比基础 RAG 和高级 RAG 的检索质量。
  
  基础 RAG: 纯向量检索 top 3
  高级 RAG: Multi-Query + 混合检索 + Reranker top 3
""")

# 定义"正确答案"（人工标注）
ground_truth = {
    "Python 包管理工具": {0, 1, 2, 3},  # pip, poetry, uv, conda
    "Python Web 框架": {4, 5, 6},        # FastAPI, Django, Flask
    "LLM 开发框架": {7, 8},              # LangChain, LlamaIndex
}


def evaluate_recall(results: list[tuple[int, float]], relevant: set, k: int = 3) -> float:
    """计算 Recall@K"""
    retrieved = set(idx for idx, _ in results[:k])
    if not relevant:
        return 0.0
    return len(retrieved & relevant) / len(relevant)


print("\n对比结果:\n")
print(f"{'查询':<20} {'基础RAG Recall@3':<18} {'高级RAG Recall@3':<18}")
print("-" * 56)

for query, relevant_ids in ground_truth.items():
    # 基础 RAG
    basic_results = vector_search(query, top_k=5)
    basic_recall = evaluate_recall(basic_results, relevant_ids, k=3)
    
    # 高级 RAG
    advanced_results = multi_query_search(query, top_k=10)
    advanced_reranked = simple_rerank(query, advanced_results, top_k=5)
    advanced_recall = evaluate_recall(advanced_reranked, relevant_ids, k=3)
    
    print(f"{query:<20} {basic_recall:<18.2f} {advanced_recall:<18.2f}")

print("""
\n结论：
  高级 RAG 通常能提升 10-30% 的召回率。
  但也增加了延迟和成本（多次检索 + Reranker）。
  
  实际项目中需要权衡：
    - 质量要求高 → 用高级 RAG
    - 延迟敏感 → 用基础 RAG + 好的分块
    - 折中 → 混合检索 + Reranker（性价比最高）
""")


print("\n\n✅ Day 2 练习完成！")
print("明天 Day 3: 向量数据库实战 —— ChromaDB / pgvector / Milvus")
