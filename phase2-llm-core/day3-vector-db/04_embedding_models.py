"""
Phase 2 - Day 3: Embedding 模型对比与选型

Embedding 模型决定了向量检索的质量上限。
选错模型，后面的索引、检索、Reranker 都救不回来。

本文件内容：
  1. Embedding 模型工作原理
  2. 主流模型对比
  3. 中文 Embedding 选型
  4. 使用示例
  5. 评估与选型建议

运行方式: python 04_embedding_models.py
依赖: pip install openai sentence-transformers
"""

# ============================================================
# 1. Embedding 模型原理
# ============================================================

print("=" * 60)
print("1. Embedding 模型工作原理")
print("=" * 60)

print("""
Embedding 模型把文本映射到高维向量空间：
  - 语义相似的文本 → 向量距离近
  - 语义不同的文本 → 向量距离远

  "Python 是编程语言"  →  [0.12, -0.34, 0.56, ...]  ─┐
  "Java 是编程语言"    →  [0.11, -0.32, 0.55, ...]  ─┤ 距离近
                                                      │
  "今天天气很好"       →  [-0.45, 0.78, -0.12, ...] ─┘ 距离远

两种架构：
  1. Bi-Encoder（双塔）：query 和 doc 分别编码，速度快
     用于：向量检索（先编码存储，查询时只编码 query）
  
  2. Cross-Encoder（交叉）：query 和 doc 一起输入，精度高
     用于：Reranker（只对少量候选做精排）

关键指标：
  - 维度：越高信息越多，但存储和计算成本越高
  - 最大 token 数：能处理的文本长度上限
  - 多语言支持：是否支持中文
  - MTEB 排名：标准评测榜单
""")


# ============================================================
# 2. 主流模型对比
# ============================================================

print("=" * 60)
print("2. 主流 Embedding 模型对比")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────────────────┐
│  模型                    │ 维度  │ 最大token│ 中文 │ 价格        │ 特点   │
├─────────────────────────┼──────┼────────┼─────┼────────────┼───────┤
│  OpenAI text-embedding  │      │        │     │            │       │
│    -3-small             │ 1536 │ 8191   │ ✅  │ $0.02/1M   │ 性价比 │
│    -3-large             │ 3072 │ 8191   │ ✅  │ $0.13/1M   │ 最强   │
│  Cohere embed-v3        │ 1024 │ 512    │ ✅  │ $0.1/1M    │ 多语言 │
│  BGE-M3 (BAAI)          │ 1024 │ 8192   │ ✅  │ 免费(本地) │ 开源最强│
│  BGE-large-zh           │ 1024 │ 512    │ ✅  │ 免费(本地) │ 中文优 │
│  E5-mistral-7b          │ 4096 │ 32768  │ ✅  │ 免费(本地) │ 长文本 │
│  GTE-Qwen2 (阿里)       │ 1024 │ 8192   │ ✅  │ 免费(本地) │ 中文强 │
│  Jina-embeddings-v3     │ 1024 │ 8192   │ ✅  │ 免费(本地) │ 多任务 │
│  all-MiniLM-L6-v2       │ 384  │ 256    │ ❌  │ 免费(本地) │ 轻量快 │
└──────────────────────────────────────────────────────────────────────────┘

2024-2025 推荐：
  - API 方案：OpenAI text-embedding-3-small（便宜好用）
  - 开源方案：BGE-M3（多语言最强）或 GTE-Qwen2（中文最强）
  - 轻量方案：all-MiniLM-L6-v2（快但只支持英文）
""")


# ============================================================
# 3. 使用示例
# ============================================================

print("=" * 60)
print("3. 各模型使用示例")
print("=" * 60)

# --- OpenAI ---
openai_example = """
# OpenAI Embedding
from openai import OpenAI

client = OpenAI(api_key="sk-xxx")

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=["Python 是编程语言", "今天天气很好"],
)

vectors = [item.embedding for item in response.data]
print(f"维度: {len(vectors[0])}")  # 1536
print(f"文档数: {len(vectors)}")

# 支持降维（节省存储）
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Python 是编程语言",
    dimensions=512,  # 从 1536 降到 512
)
"""

# --- BGE (本地) ---
bge_example = """
# BGE Embedding（本地运行，免费）
from sentence_transformers import SentenceTransformer

# 下载模型（首次需要网络，之后本地运行）
model = SentenceTransformer("BAAI/bge-m3")

# 编码
texts = ["Python 是编程语言", "今天天气很好"]
embeddings = model.encode(texts, normalize_embeddings=True)

print(f"维度: {embeddings.shape[1]}")  # 1024
print(f"文档数: {embeddings.shape[0]}")

# BGE 推荐在 query 前加 "Represent this sentence: "
query_embedding = model.encode(
    ["Represent this sentence: Python 包管理工具"],
    normalize_embeddings=True,
)
"""

# --- Cohere ---
cohere_example = """
# Cohere Embedding
import cohere

co = cohere.Client("api-key")

# 注意：Cohere 区分 search_document 和 search_query
doc_embeddings = co.embed(
    texts=["Python 是编程语言"],
    model="embed-multilingual-v3.0",
    input_type="search_document",
).embeddings

query_embedding = co.embed(
    texts=["编程语言"],
    model="embed-multilingual-v3.0",
    input_type="search_query",
).embeddings
"""

print("--- OpenAI ---")
print(openai_example)
print("--- BGE (本地) ---")
print(bge_example)
print("--- Cohere ---")
print(cohere_example)


# ============================================================
# 4. Embedding 封装
# ============================================================

print("=" * 60)
print("4. 统一的 Embedding 接口封装")
print("=" * 60)

from abc import ABC, abstractmethod
import numpy as np


class EmbeddingModel(ABC):
    """Embedding 模型统一接口"""
    
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """编码文档（批量）"""
        ...
    
    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """编码查询（单条）"""
        ...
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度"""
        ...


class MockEmbedding(EmbeddingModel):
    """Mock Embedding（开发测试用）"""
    
    def __init__(self, dim: int = 1536):
        self._dim = dim
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]
    
    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
    
    def _embed(self, text: str) -> list[float]:
        np.random.seed(hash(text) % 2**32)
        vec = np.random.randn(self._dim)
        return (vec / np.linalg.norm(vec)).tolist()
    
    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI Embedding"""
    
    def __init__(self, model: str = "text-embedding-3-small", api_key: str = None):
        self.model = model
        self._dim = 1536 if "small" in model else 3072
        # from openai import OpenAI
        # self.client = OpenAI(api_key=api_key)
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # response = self.client.embeddings.create(model=self.model, input=texts)
        # return [item.embedding for item in response.data]
        return MockEmbedding(self._dim).embed_documents(texts)
    
    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
    
    @property
    def dimension(self) -> int:
        return self._dim


def create_embedding(provider: str = "mock", **kwargs) -> EmbeddingModel:
    """Embedding 工厂函数"""
    if provider == "mock":
        return MockEmbedding(kwargs.get("dim", 1536))
    elif provider == "openai":
        return OpenAIEmbedding(**kwargs)
    else:
        raise ValueError(f"不支持的 provider: {provider}")


# 使用
embedding = create_embedding("mock", dim=1536)
vectors = embedding.embed_documents(["Python 是编程语言", "今天天气很好"])
query_vec = embedding.embed_query("编程语言")

print(f"文档向量: {len(vectors)} 个, 维度 {len(vectors[0])}")
print(f"查询向量: 维度 {len(query_vec)}")

# 计算相似度
from sklearn.metrics.pairwise import cosine_similarity
sims = cosine_similarity([query_vec], vectors)[0]
print(f"相似度: {sims}")


# ============================================================
# 5. 选型建议
# ============================================================

print("\n" + "=" * 60)
print("5. Embedding 选型建议")
print("=" * 60)

print("""
决策流程：

  Q1: 预算如何？
    有预算 → OpenAI text-embedding-3-small（最省心）
    无预算 → 开源模型（BGE-M3 / GTE-Qwen2）

  Q2: 是否需要中文？
    是 → BGE-M3 / GTE-Qwen2 / OpenAI
    否 → all-MiniLM-L6-v2（轻量快速）

  Q3: 文本长度？
    短文本（<512 token）→ 任何模型都行
    长文本（>512 token）→ BGE-M3 / E5-mistral / OpenAI

  Q4: 延迟要求？
    低延迟 → 本地小模型（MiniLM）或 API
    不敏感 → 本地大模型（BGE-M3）

关键原则：
  1. 一旦选定 Embedding 模型，不要轻易换
     （换模型 = 所有向量重新生成 = 重建索引）
  2. 先用 OpenAI 跑通，再考虑换本地模型降成本
  3. 评估时用你自己的数据，不要只看 MTEB 排名
  4. 归一化向量（大多数模型默认做了）
  5. query 和 document 用同一个模型编码

常见坑：
  ❌ 用不同模型编码 query 和 document → 向量空间不一致
  ❌ 中途换模型不重建索引 → 检索结果错乱
  ❌ 文本超过模型最大长度 → 被截断，信息丢失
  ❌ 不做归一化 → 余弦相似度计算不准
""")


print("\n\n✅ Day 3 - Part 4 完成！")
print("下一步: 05_indexing_strategies.py —— 索引策略深入")
