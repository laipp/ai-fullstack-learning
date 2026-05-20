"""
Day 5: Embedding 和向量数据库 —— 让机器理解"语义"

前端类比：
  你在做搜索功能时，用过 string.includes() 做关键词匹配。
  但 "好吃" 和 "美味" 意思一样，关键词匹配却搜不到。
  
  Embedding 就是解决这个问题的：
  把文本变成向量（一组数字），语义相近的文本，向量也相近。

本文件内容：
  1. 什么是 Embedding（用前端类比）
  2. 向量相似度计算
  3. 用 scikit-learn 体验文本向量化
  4. 向量数据库概念
  5. 构建一个简单的语义搜索引擎

运行方式: python 02_embeddings_and_vectors.py
依赖: uv add scikit-learn numpy
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# 1. 什么是 Embedding？
# ============================================================

print("=" * 60)
print("1. 什么是 Embedding？")
print("=" * 60)

print("""
Embedding = 把文本/图片/任何东西变成一组数字（向量）

前端类比：
  CSS 颜色表示：
    "红色" → rgb(255, 0, 0)   → [255, 0, 0]
    "橙色" → rgb(255, 165, 0) → [255, 165, 0]
    "蓝色" → rgb(0, 0, 255)   → [0, 0, 255]
    
  红色和橙色的 RGB 值很接近 → 它们在色谱上也很接近
  红色和蓝色的 RGB 值差很远 → 它们在色谱上也很远

  文本 Embedding 也是一样：
    "我喜欢吃苹果" → [0.2, 0.8, -0.1, 0.5, ...]  (几百到几千维)
    "我爱吃水果"   → [0.3, 0.7, -0.2, 0.4, ...]  (很接近！)
    "今天天气真好" → [-0.5, 0.1, 0.9, -0.3, ...]  (很远)

关键特性：
  - 语义相近的文本 → 向量距离近
  - 语义不同的文本 → 向量距离远
  - 可以用数学方法计算"相似度"
""")


# ============================================================
# 2. 向量相似度 —— 余弦相似度
# ============================================================

print("=" * 60)
print("2. 向量相似度计算")
print("=" * 60)

print("""
余弦相似度 (Cosine Similarity)：
  衡量两个向量方向的相似程度
  
  值域: [-1, 1]
    1  = 完全相同方向（语义一致）
    0  = 正交（无关）
    -1 = 完全相反方向（语义相反）

前端类比：
  ≈ 两个 CSS 渐变方向的夹角
  方向一样 → 相似度高
  方向垂直 → 不相关
  方向相反 → 相反
""")

# 手动计算余弦相似度
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    余弦相似度 = (A·B) / (|A| × |B|)
    ≈ 两个向量的"方向相似程度"
    """
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


# 用简单的例子演示
vec_apple = np.array([0.9, 0.1, 0.8, 0.2])    # "苹果"的向量
vec_banana = np.array([0.8, 0.2, 0.7, 0.3])    # "香蕉"的向量（和苹果接近）
vec_car = np.array([0.1, 0.9, 0.2, 0.8])       # "汽车"的向量（和水果很远）

print(f"苹果 vs 香蕉: {cosine_sim(vec_apple, vec_banana):.3f}  (都是水果，很相似)")
print(f"苹果 vs 汽车: {cosine_sim(vec_apple, vec_car):.3f}  (不同类别，不太相似)")
print(f"香蕉 vs 汽车: {cosine_sim(vec_banana, vec_car):.3f}  (不同类别，不太相似)")


# ============================================================
# 3. TF-IDF —— 最简单的文本向量化方法
# ============================================================
#
# 在有 LLM Embedding API 之前，TF-IDF 是最常用的文本向量化方法
# 虽然不如 LLM Embedding 强大，但能帮你理解核心概念

print("\n" + "=" * 60)
print("3. TF-IDF 文本向量化")
print("=" * 60)

print("""
TF-IDF = Term Frequency × Inverse Document Frequency
  TF  = 词在当前文档中出现的频率（出现越多越重要）
  IDF = 词在所有文档中的稀有程度（越稀有越重要）

前端类比：
  TF  ≈ 一个 CSS class 在当前页面用了多少次
  IDF ≈ 这个 class 在整个项目中有多"独特"
  TF-IDF ≈ 这个 class 对当前页面的"重要程度"
""")

# 示例文档
documents = [
    "Python 是一门优雅的编程语言",
    "Python 适合做数据分析和机器学习",
    "JavaScript 是前端开发的主要语言",
    "React 是流行的前端框架",
    "FastAPI 是 Python 的 Web 框架",
    "机器学习需要大量的数据",
    "深度学习是机器学习的一个分支",
    "前端工程师也可以学习 Python",
]

# TF-IDF 向量化
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

print(f"文档数量: {len(documents)}")
print(f"词汇表大小: {len(vectorizer.get_feature_names_out())}")
print(f"向量维度: {tfidf_matrix.shape}")
print(f"词汇表（部分）: {list(vectorizer.get_feature_names_out()[:10])}")

# 计算文档间的相似度
similarities = cosine_similarity(tfidf_matrix)

print("\n文档相似度矩阵（部分）:")
print(f"{'':>4}", end="")
for i in range(min(5, len(documents))):
    print(f"  doc{i}", end="")
print()

for i in range(min(5, len(documents))):
    print(f"doc{i}", end="")
    for j in range(min(5, len(documents))):
        print(f"  {similarities[i][j]:.2f}", end="")
    print(f"  ← {documents[i][:15]}...")


# ============================================================
# 4. 构建简单的语义搜索引擎
# ============================================================

print("\n\n" + "=" * 60)
print("4. 语义搜索引擎")
print("=" * 60)

print("""
传统搜索（关键词匹配）：
  搜索 "前端" → 只能找到包含"前端"这个词的文档
  
语义搜索（Embedding）：
  搜索 "前端" → 能找到包含"React"、"JavaScript"等相关文档
  因为它们的向量在语义空间中很接近
""")


class SimpleSearchEngine:
    """
    简单的语义搜索引擎
    
    前端类比：
      ≈ 一个带模糊搜索的 Autocomplete 组件
      但不是匹配字符串，而是匹配"语义"
    """
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.documents: list[str] = []
        self.doc_vectors = None
    
    def index(self, documents: list[str]):
        """
        索引文档 ≈ 建立搜索索引
        把所有文档转成向量存起来
        """
        self.documents = documents
        self.doc_vectors = self.vectorizer.fit_transform(documents)
        print(f"已索引 {len(documents)} 个文档")
    
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        搜索 ≈ 前端的 filter + sort
        1. 把查询转成向量
        2. 计算和所有文档的相似度
        3. 返回最相似的 top_k 个
        """
        # 把查询转成向量
        query_vector = self.vectorizer.transform([query])
        
        # 计算相似度
        similarities = cosine_similarity(query_vector, self.doc_vectors)[0]
        
        # 排序，取 top_k
        top_indices = similarities.argsort()[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "document": self.documents[idx],
                "score": float(similarities[idx]),
                "index": int(idx),
            })
        
        return results


# 使用搜索引擎
engine = SimpleSearchEngine()
engine.index(documents)

# 测试搜索
queries = ["Python 编程", "前端开发", "AI 学习", "Web 开发"]

for query in queries:
    print(f"\n🔍 搜索: \"{query}\"")
    results = engine.search(query, top_k=3)
    for i, r in enumerate(results):
        score_bar = "█" * int(r["score"] * 20)
        print(f"  {i+1}. [{r['score']:.3f}] {score_bar} {r['document']}")


# ============================================================
# 5. 向量数据库概念
# ============================================================

print("\n" + "=" * 60)
print("5. 向量数据库")
print("=" * 60)

print("""
向量数据库 = 专门存储和搜索向量的数据库

前端类比：
  普通数据库 ≈ localStorage（存 key-value）
  向量数据库 ≈ 一个支持"相似度搜索"的 localStorage

为什么需要向量数据库？
  - 普通数据库：WHERE name = "Alice"（精确匹配）
  - 向量数据库：找到和 [0.2, 0.8, ...] 最相似的 10 个向量（近似搜索）

主流向量数据库：

  ┌──────────────┬──────────────────────┬──────────────────┐
  │  名称         │  特点                │  适用场景         │
  ├──────────────┼──────────────────────┼──────────────────┤
  │  ChromaDB    │  轻量、Python 原生    │  原型开发、学习    │
  │  Pinecone    │  全托管、开箱即用     │  生产环境          │
  │  Weaviate    │  开源、功能丰富       │  中大型项目        │
  │  Milvus      │  高性能、可扩展       │  大规模生产        │
  │  pgvector    │  PostgreSQL 插件      │  已有 PG 的项目    │
  │  FAISS       │  Facebook 出品、纯库  │  嵌入到应用中      │
  └──────────────┴──────────────────────┴──────────────────┘

对于入门，推荐 ChromaDB（最简单）或 pgvector（如果你已经用 PostgreSQL）。
""")


# ============================================================
# 6. 模拟向量数据库的核心操作
# ============================================================

print("=" * 60)
print("6. 模拟向量数据库")
print("=" * 60)


class SimpleVectorDB:
    """
    模拟向量数据库的核心功能
    
    真实的向量数据库（如 ChromaDB）API 也是类似的：
      collection.add(documents, embeddings, metadatas, ids)
      collection.query(query_embeddings, n_results)
    """
    
    def __init__(self):
        self.ids: list[str] = []
        self.vectors: list[np.ndarray] = []
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
    
    def add(self, id: str, vector: np.ndarray, document: str, metadata: dict = None):
        """添加一条记录 ≈ INSERT INTO vectors ..."""
        self.ids.append(id)
        self.vectors.append(vector)
        self.documents.append(document)
        self.metadatas.append(metadata or {})
    
    def query(self, query_vector: np.ndarray, top_k: int = 3) -> list[dict]:
        """
        相似度搜索 ≈ SELECT * FROM vectors ORDER BY similarity DESC LIMIT k
        """
        if not self.vectors:
            return []
        
        # 计算查询向量和所有存储向量的相似度
        similarities = []
        for i, vec in enumerate(self.vectors):
            sim = cosine_sim(query_vector, vec)
            similarities.append((i, sim))
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 返回 top_k
        results = []
        for idx, sim in similarities[:top_k]:
            results.append({
                "id": self.ids[idx],
                "document": self.documents[idx],
                "metadata": self.metadatas[idx],
                "similarity": sim,
            })
        
        return results
    
    def count(self) -> int:
        return len(self.ids)


# 使用模拟向量数据库
db = SimpleVectorDB()

# 添加一些"文档"（用 TF-IDF 向量代替真实 Embedding）
for i, doc in enumerate(documents):
    vector = tfidf_matrix[i].toarray()[0]
    db.add(
        id=f"doc_{i}",
        vector=vector,
        document=doc,
        metadata={"source": "tutorial", "index": i},
    )

print(f"向量数据库中有 {db.count()} 条记录")

# 查询
query = "Python Web 开发"
query_vec = vectorizer.transform([query]).toarray()[0]
results = db.query(query_vec, top_k=3)

print(f"\n查询: \"{query}\"")
print("结果:")
for r in results:
    print(f"  [{r['similarity']:.3f}] {r['document']}")


# ============================================================
# 7. LLM Embedding vs TF-IDF
# ============================================================

print("\n" + "=" * 60)
print("7. LLM Embedding vs TF-IDF")
print("=" * 60)

print("""
我们今天用的 TF-IDF 是最基础的文本向量化方法。
实际项目中，会用 LLM 的 Embedding API：

  TF-IDF:
    ✅ 不需要 API，本地计算
    ✅ 速度快
    ❌ 只看词频，不理解语义
    ❌ "好吃" 和 "美味" 被当作完全不同的词
    
  LLM Embedding (OpenAI / Cohere / 本地模型):
    ✅ 真正理解语义
    ✅ "好吃" 和 "美味" 的向量很接近
    ✅ 支持跨语言（中英文语义对齐）
    ❌ 需要 API 调用（有成本）
    ❌ 速度较慢

实际项目中的调用方式：

  # OpenAI Embedding API
  from openai import OpenAI
  client = OpenAI()
  
  response = client.embeddings.create(
      model="text-embedding-3-small",
      input="你好世界",
  )
  vector = response.data[0].embedding  # [0.02, -0.01, 0.03, ...]
  # 维度: 1536 (text-embedding-3-small)

  # 然后存入向量数据库
  collection.add(
      documents=["你好世界"],
      embeddings=[vector],
      ids=["doc_1"],
  )
""")


print("\n✅ Day 5 - Part 2 完成！")
print("下一步: 03_rag_fundamentals.py —— RAG 检索增强生成")
