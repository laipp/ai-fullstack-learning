"""
Phase 2 - Day 2: 混合检索 + 重排序（Reranker）

Phase 1 你用 TF-IDF 做向量检索，效果还行但有明显短板：
  - 同义词匹配差（"汽车" vs "轿车"）
  - 关键词匹配差（精确的术语搜索不如 BM25）

解决方案：混合检索 = 向量检索 + 关键词检索 + 重排序

本文件内容：
  1. 向量检索 vs 关键词检索的互补性
  2. BM25 关键词检索
  3. 混合检索（Hybrid Search）
  4. Reranker 重排序
  5. 完整的检索 Pipeline

运行方式: python 02_retrieval_optimization.py
依赖: pip install scikit-learn numpy rank-bm25
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ============================================================
# 1. 向量检索 vs 关键词检索
# ============================================================

print("=" * 60)
print("1. 两种检索方式的互补性")
print("=" * 60)

print("""
  向量检索（Semantic Search）        关键词检索（BM25）
  ─────────────────────────         ──────────────────
  ✅ 语义理解（同义词、近义词）       ✅ 精确匹配（术语、名称）
  ✅ 跨语言匹配                      ✅ 不需要 Embedding 模型
  ❌ 精确关键词可能匹配不到           ❌ 不理解语义
  ❌ 需要 Embedding 模型（成本）      ❌ 同义词匹配差

  例子：
    查询: "Python 的包管理工具"
    
    向量检索可能匹配到:
      "pip 是 Python 的依赖管理器"  ← 语义相关
      "Poetry 让 Python 项目管理更简单"  ← 语义相关
    
    BM25 可能匹配到:
      "Python 的包管理工具 pip 使用指南"  ← 关键词精确匹配
      "使用 pip install 安装 Python 包"  ← 关键词匹配

  混合检索 = 两者结合，取长补短
""")


# ============================================================
# 2. BM25 关键词检索
# ============================================================

print("=" * 60)
print("2. BM25 —— 经典的关键词检索算法")
print("=" * 60)

print("""
BM25 是 TF-IDF 的改进版，是搜索引擎的标准算法。

核心思想：
  - TF（词频）：一个词在文档中出现越多，越相关
  - IDF（逆文档频率）：一个词在所有文档中越少见，越重要
  - BM25 加了长度归一化：长文档不会天然得分高

公式（不用记，理解思想就行）：
  score = Σ IDF(qi) × (tf × (k1+1)) / (tf + k1 × (1-b+b×dl/avgdl))
  
  k1: 控制词频饱和度（默认 1.2-2.0）
  b:  控制长度归一化（默认 0.75）
""")

from rank_bm25 import BM25Okapi
import jieba  # 中文分词


@dataclass
class SearchDocument:
    """检索文档"""
    content: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


class BM25Retriever:
    """
    BM25 关键词检索器
    
    对中文需要先分词（英文按空格分就行）
    """
    
    def __init__(self, documents: list[SearchDocument]):
        self.documents = documents
        # 中文分词
        self.tokenized_docs = [
            list(jieba.cut(doc.content)) for doc in documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_docs)
    
    def search(self, query: str, top_k: int = 5) -> list[SearchDocument]:
        """BM25 检索"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        
        # 按分数排序
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = SearchDocument(
                    content=self.documents[idx].content,
                    metadata=self.documents[idx].metadata,
                    score=float(scores[idx]),
                )
                results.append(doc)
        
        return results


# 测试文档
documents = [
    SearchDocument(content="Python 的包管理工具 pip 可以从 PyPI 安装第三方库", metadata={"id": 1}),
    SearchDocument(content="Poetry 是一个现代的 Python 依赖管理和打包工具", metadata={"id": 2}),
    SearchDocument(content="FastAPI 是基于 Starlette 的高性能 Web 框架", metadata={"id": 3}),
    SearchDocument(content="使用 pip install 命令可以安装 Python 包", metadata={"id": 4}),
    SearchDocument(content="Docker 容器化技术让应用部署更加简单", metadata={"id": 5}),
    SearchDocument(content="uv 是用 Rust 编写的超快 Python 包管理器", metadata={"id": 6}),
    SearchDocument(content="LangChain 是构建 LLM 应用的开源框架", metadata={"id": 7}),
    SearchDocument(content="向量数据库用于存储和检索 Embedding 向量", metadata={"id": 8}),
]

bm25_retriever = BM25Retriever(documents)

print("BM25 检索测试:")
query = "Python 包管理工具"
results = bm25_retriever.search(query, top_k=3)
print(f"  查询: {query}")
for r in results:
    print(f"  [{r.score:.2f}] {r.content}")


# ============================================================
# 3. 向量检索（TF-IDF 模拟）
# ============================================================

print("\n" + "=" * 60)
print("3. 向量检索")
print("=" * 60)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorRetriever:
    """
    向量检索器（用 TF-IDF 模拟 Embedding）
    
    实际生产中用 OpenAI Embedding / BGE / Cohere
    """
    
    def __init__(self, documents: list[SearchDocument]):
        self.documents = documents
        texts = [doc.content for doc in documents]
        self.vectorizer = TfidfVectorizer()
        self.vectors = self.vectorizer.fit_transform(texts)
    
    def search(self, query: str, top_k: int = 5) -> list[SearchDocument]:
        """向量检索"""
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.vectors)[0]
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = SearchDocument(
                    content=self.documents[idx].content,
                    metadata=self.documents[idx].metadata,
                    score=float(scores[idx]),
                )
                results.append(doc)
        
        return results


vector_retriever = VectorRetriever(documents)

print("向量检索测试:")
query = "Python 依赖管理"
results = vector_retriever.search(query, top_k=3)
print(f"  查询: {query}")
for r in results:
    print(f"  [{r.score:.2f}] {r.content}")


# ============================================================
# 4. 混合检索（Hybrid Search）
# ============================================================

print("\n" + "=" * 60)
print("4. 混合检索 —— 两种方式的融合")
print("=" * 60)

print("""
混合检索的关键问题：如何合并两种检索的结果？

方法 1: 加权分数融合（Weighted Score Fusion）
  final_score = α × vector_score + (1-α) × bm25_score
  需要先归一化分数到 [0, 1]

方法 2: 倒数排名融合（Reciprocal Rank Fusion, RRF）
  RRF_score = Σ 1 / (k + rank_i)
  不需要归一化，更鲁棒（推荐）

方法 3: 取并集 + Reranker
  合并两种结果的并集，用 Reranker 重新排序
""")


class HybridRetriever:
    """
    混合检索器
    
    结合向量检索和 BM25，用 RRF 融合结果
    """
    
    def __init__(
        self,
        documents: list[SearchDocument],
        vector_weight: float = 0.5,
        rrf_k: int = 60,
    ):
        self.documents = documents
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k
        
        self.vector_retriever = VectorRetriever(documents)
        self.bm25_retriever = BM25Retriever(documents)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        method: str = "rrf",  # "rrf" 或 "weighted"
    ) -> list[SearchDocument]:
        """混合检索"""
        # 两种方式各取 top_k * 2 的结果
        vector_results = self.vector_retriever.search(query, top_k=top_k * 2)
        bm25_results = self.bm25_retriever.search(query, top_k=top_k * 2)
        
        if method == "rrf":
            return self._rrf_fusion(vector_results, bm25_results, top_k)
        else:
            return self._weighted_fusion(vector_results, bm25_results, top_k)
    
    def _rrf_fusion(
        self,
        vector_results: list[SearchDocument],
        bm25_results: list[SearchDocument],
        top_k: int,
    ) -> list[SearchDocument]:
        """
        Reciprocal Rank Fusion (RRF)
        
        RRF_score(d) = Σ 1 / (k + rank(d))
        k 是常数（通常 60），防止排名靠前的文档权重过大
        """
        # 用 content 作为文档 ID（简化）
        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, SearchDocument] = {}
        
        # 向量检索的 RRF 分数
        for rank, doc in enumerate(vector_results):
            key = doc.content
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (self.rrf_k + rank + 1)
            doc_map[key] = doc
        
        # BM25 的 RRF 分数
        for rank, doc in enumerate(bm25_results):
            key = doc.content
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (self.rrf_k + rank + 1)
            doc_map[key] = doc
        
        # 按 RRF 分数排序
        sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        
        results = []
        for key in sorted_keys[:top_k]:
            doc = doc_map[key]
            doc.score = rrf_scores[key]
            results.append(doc)
        
        return results
    
    def _weighted_fusion(
        self,
        vector_results: list[SearchDocument],
        bm25_results: list[SearchDocument],
        top_k: int,
    ) -> list[SearchDocument]:
        """加权分数融合"""
        # 归一化分数到 [0, 1]
        def normalize(results):
            if not results:
                return results
            max_score = max(r.score for r in results)
            min_score = min(r.score for r in results)
            range_score = max_score - min_score if max_score != min_score else 1
            for r in results:
                r.score = (r.score - min_score) / range_score
            return results
        
        vector_results = normalize(vector_results)
        bm25_results = normalize(bm25_results)
        
        # 合并分数
        scores: dict[str, float] = {}
        doc_map: dict[str, SearchDocument] = {}
        
        for doc in vector_results:
            scores[doc.content] = self.vector_weight * doc.score
            doc_map[doc.content] = doc
        
        for doc in bm25_results:
            scores[doc.content] = scores.get(doc.content, 0) + (1 - self.vector_weight) * doc.score
            doc_map[doc.content] = doc
        
        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        
        results = []
        for key in sorted_keys[:top_k]:
            doc = doc_map[key]
            doc.score = scores[key]
            results.append(doc)
        
        return results


# 测试混合检索
hybrid = HybridRetriever(documents)

print("--- 对比三种检索方式 ---\n")
test_queries = [
    "Python 包管理",
    "如何安装依赖",
    "LLM 应用开发框架",
]

for query in test_queries:
    print(f"查询: {query}")
    
    # 向量检索
    v_results = vector_retriever.search(query, top_k=2)
    print(f"  向量: {[r.content[:30] for r in v_results]}")
    
    # BM25
    b_results = bm25_retriever.search(query, top_k=2)
    print(f"  BM25: {[r.content[:30] for r in b_results]}")
    
    # 混合
    h_results = hybrid.search(query, top_k=2, method="rrf")
    print(f"  混合: {[r.content[:30] for r in h_results]}")
    print()


# ============================================================
# 5. Reranker 重排序
# ============================================================

print("=" * 60)
print("5. Reranker —— 精排提升质量")
print("=" * 60)

print("""
检索分两阶段：
  1. 召回（Recall）：快速找到候选文档（向量/BM25，毫秒级）
  2. 精排（Rerank）：对候选文档精确打分（Cross-Encoder，较慢）

为什么需要 Reranker？
  - 向量检索是"双塔模型"：query 和 doc 分别编码，再算相似度
  - Reranker 是"交叉编码"：query 和 doc 一起输入模型，交互更充分
  - 精度更高，但速度慢（所以只对 top_k 结果做 rerank）

  ┌─────────────────────────────────────────────┐
  │  全部文档（10000+）                          │
  │      ↓ 向量检索 + BM25（快，粗排）           │
  │  候选文档（20-50 个）                        │
  │      ↓ Reranker（慢，精排）                  │
  │  最终结果（3-5 个）                          │
  └─────────────────────────────────────────────┘

常用 Reranker：
  - Cohere Rerank API（最方便）
  - BGE-Reranker（开源，可本地部署）
  - Cross-Encoder from sentence-transformers
  - LLM-based Reranker（用 GPT 打分）
""")


class SimpleReranker:
    """
    简单的 Reranker（模拟）
    
    实际生产中用：
      - Cohere: cohere.Client().rerank(query, documents)
      - BGE: from FlagEmbedding import FlagReranker
      - LLM: 让 GPT 对每个文档打相关性分数
    """
    
    def __init__(self):
        # 用 TF-IDF 模拟 Cross-Encoder（实际应该用专门的模型）
        pass
    
    def rerank(
        self,
        query: str,
        documents: list[SearchDocument],
        top_k: int = 3,
    ) -> list[SearchDocument]:
        """
        重排序
        
        模拟 Cross-Encoder：把 query 和每个 doc 拼接后计算相关性
        """
        if not documents:
            return []
        
        # 模拟：用 query 和 doc 的词重叠度作为相关性分数
        scored_docs = []
        query_words = set(jieba.cut(query))
        
        for doc in documents:
            doc_words = set(jieba.cut(doc.content))
            # 计算 Jaccard 相似度作为模拟分数
            intersection = len(query_words & doc_words)
            union = len(query_words | doc_words)
            score = intersection / union if union > 0 else 0
            
            scored_docs.append(SearchDocument(
                content=doc.content,
                metadata={**doc.metadata, "original_score": doc.score},
                score=score,
            ))
        
        # 按新分数排序
        scored_docs.sort(key=lambda x: x.score, reverse=True)
        return scored_docs[:top_k]


# 演示 Reranker
reranker = SimpleReranker()

print("\n--- Reranker 演示 ---")
query = "Python 包管理工具"

# Step 1: 混合检索召回
candidates = hybrid.search(query, top_k=5)
print(f"召回 {len(candidates)} 个候选:")
for i, doc in enumerate(candidates):
    print(f"  {i+1}. [{doc.score:.4f}] {doc.content[:40]}...")

# Step 2: Reranker 精排
reranked = reranker.rerank(query, candidates, top_k=3)
print(f"\nRerank 后 top 3:")
for i, doc in enumerate(reranked):
    print(f"  {i+1}. [{doc.score:.4f}] {doc.content[:40]}...")


# ============================================================
# 6. 完整的检索 Pipeline
# ============================================================

print("\n" + "=" * 60)
print("6. 完整的检索 Pipeline")
print("=" * 60)


class RetrievalPipeline:
    """
    完整的检索管道：
      查询预处理 → 混合检索 → 重排序 → 后处理
    """
    
    def __init__(
        self,
        documents: list[SearchDocument],
        recall_top_k: int = 10,
        rerank_top_k: int = 3,
        score_threshold: float = 0.01,
    ):
        self.hybrid_retriever = HybridRetriever(documents)
        self.reranker = SimpleReranker()
        self.recall_top_k = recall_top_k
        self.rerank_top_k = rerank_top_k
        self.score_threshold = score_threshold
    
    def retrieve(self, query: str) -> list[SearchDocument]:
        """完整检索流程"""
        # Step 1: 查询预处理
        processed_query = self._preprocess_query(query)
        
        # Step 2: 混合检索（召回）
        candidates = self.hybrid_retriever.search(
            processed_query, top_k=self.recall_top_k
        )
        
        if not candidates:
            return []
        
        # Step 3: Reranker（精排）
        reranked = self.reranker.rerank(
            processed_query, candidates, top_k=self.rerank_top_k
        )
        
        # Step 4: 后处理（过滤低分、去重）
        results = self._postprocess(reranked)
        
        return results
    
    def _preprocess_query(self, query: str) -> str:
        """查询预处理"""
        # 去除多余空格
        query = " ".join(query.split())
        # 可以加：拼写纠错、同义词扩展、查询改写等
        return query
    
    def _postprocess(self, results: list[SearchDocument]) -> list[SearchDocument]:
        """后处理"""
        # 过滤低分结果
        filtered = [r for r in results if r.score >= self.score_threshold]
        
        # 去重（基于内容）
        seen = set()
        unique = []
        for r in filtered:
            if r.content not in seen:
                seen.add(r.content)
                unique.append(r)
        
        return unique


# 使用
pipeline = RetrievalPipeline(documents, recall_top_k=6, rerank_top_k=3)

print("完整 Pipeline 测试:\n")
test_queries = ["Python 包管理", "Web 框架", "AI 应用"]

for query in test_queries:
    results = pipeline.retrieve(query)
    print(f"查询: {query}")
    for i, r in enumerate(results):
        print(f"  {i+1}. [{r.score:.4f}] {r.content[:50]}...")
    print()


# ============================================================
# 7. 生产环境建议
# ============================================================

print("=" * 60)
print("7. 生产环境检索优化建议")
print("=" * 60)

print("""
1. 检索架构
   ┌──────────────────────────────────────────┐
   │  用户查询                                 │
   │    ↓                                     │
   │  查询改写（Day 2 Part 3 会讲）            │
   │    ↓                                     │
   │  ┌─── 并行 ───┐                          │
   │  │ 向量检索    │  BM25 检索               │
   │  │ (ChromaDB)  │  (Elasticsearch)         │
   │  └─────────────┘                          │
   │    ↓ RRF 融合                             │
   │  候选文档（20个）                          │
   │    ↓ Reranker                             │
   │  最终结果（3-5个）                         │
   │    ↓                                     │
   │  送入 LLM 生成回答                        │
   └──────────────────────────────────────────┘

2. 参数调优
   - recall_top_k: 20-50（召回要多，宁可多不可少）
   - rerank_top_k: 3-5（精排后取少量高质量结果）
   - RRF k: 60（标准值，一般不用改）
   - vector_weight: 0.5-0.7（语义为主的场景调高）

3. 评估指标
   - Recall@K: 前 K 个结果中包含正确答案的比例
   - MRR: 正确答案的平均倒数排名
   - NDCG: 考虑排名位置的评分

4. 常见坑
   ❌ 只用向量检索 → 精确关键词搜不到
   ❌ 只用 BM25 → 语义相关但用词不同的搜不到
   ❌ Reranker 对所有文档做 → 太慢
   ❌ 不设分数阈值 → 返回不相关的结果
""")


print("\n\n✅ Day 2 - Part 2 完成！")
print("下一步: 03_query_transformation.py —— 查询改写")
