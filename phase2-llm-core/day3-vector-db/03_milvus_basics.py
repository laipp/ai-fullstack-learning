"""
Phase 2 - Day 3: Milvus —— 大规模向量检索

当向量数量超过 500 万，ChromaDB 和 pgvector 都会遇到瓶颈。
Milvus 是专门为大规模向量检索设计的数据库：
  - 支持十亿级向量
  - 分布式架构，水平扩展
  - 多种索引类型
  - GPU 加速

适用场景：
  - 大规模推荐系统
  - 图片/视频搜索
  - 企业级知识库（百万+文档）

本文件内容：
  1. Milvus 架构概览
  2. 安装与连接
  3. Collection 和 Schema 设计
  4. 索引类型选择
  5. 搜索与过滤
  6. 三种向量数据库对比

运行方式: python 03_milvus_basics.py
依赖: pip install pymilvus
注意: 需要 Milvus 服务（可用 Docker 或 Milvus Lite）
"""

# ============================================================
# 1. Milvus 架构
# ============================================================

print("=" * 60)
print("1. Milvus 架构概览")
print("=" * 60)

print("""
Milvus 的分布式架构：

  ┌─────────────────────────────────────────────────┐
  │  Client SDK (pymilvus)                          │
  ├─────────────────────────────────────────────────┤
  │  Proxy Layer（负载均衡、路由）                    │
  ├─────────────────────────────────────────────────┤
  │  Coordinator                                    │
  │  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐          │
  │  │Root  │ │Query │ │Data  │ │Index │          │
  │  │Coord │ │Coord │ │Coord │ │Coord │          │
  │  └──────┘ └──────┘ └──────┘ └──────┘          │
  ├─────────────────────────────────────────────────┤
  │  Worker Nodes                                   │
  │  ┌──────────┐ ┌──────────┐ ┌──────────┐       │
  │  │Query Node│ │Data Node │ │Index Node│       │
  │  └──────────┘ └──────────┘ └──────────┘       │
  ├─────────────────────────────────────────────────┤
  │  Storage: MinIO (对象存储) + etcd (元数据)       │
  └─────────────────────────────────────────────────┘

对于开发和小规模使用，可以用 Milvus Lite（单机版）：
  pip install milvus  # 内嵌版，不需要 Docker
""")


# ============================================================
# 2. 安装与连接
# ============================================================

print("=" * 60)
print("2. 安装与连接")
print("=" * 60)

print("""
方式 1: Milvus Lite（开发用，最简单）
─────────────────────────────────────
  pip install pymilvus milvus
  
  from pymilvus import MilvusClient
  client = MilvusClient("./milvus_demo.db")  # 本地文件

方式 2: Docker（单机生产）
─────────────────────────
  # docker-compose.yml
  services:
    milvus:
      image: milvusdb/milvus:latest
      ports:
        - "19530:19530"
        - "9091:9091"
      volumes:
        - ./milvus_data:/var/lib/milvus

  from pymilvus import connections
  connections.connect(host="localhost", port="19530")

方式 3: Zilliz Cloud（全托管）
─────────────────────────────
  from pymilvus import MilvusClient
  client = MilvusClient(
      uri="https://xxx.zillizcloud.com",
      token="xxx",
  )
""")


# ============================================================
# 3. 基本操作（使用 pymilvus）
# ============================================================

print("=" * 60)
print("3. 基本操作")
print("=" * 60)

# 以下代码展示 Milvus 的完整用法
milvus_example = '''
from pymilvus import MilvusClient, DataType
import numpy as np

# 连接（Milvus Lite）
client = MilvusClient("./milvus_demo.db")

# --- 创建 Collection ---
# 定义 Schema
schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("content", DataType.VARCHAR, max_length=5000)
schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1536)
schema.add_field("category", DataType.VARCHAR, max_length=100)

# 创建索引
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="embedding",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 200},
)

# 创建 Collection
client.create_collection(
    collection_name="knowledge_base",
    schema=schema,
    index_params=index_params,
)

# --- 插入数据 ---
documents = [
    {
        "content": "Python 是一门编程语言",
        "embedding": np.random.randn(1536).tolist(),
        "category": "language",
    },
    {
        "content": "FastAPI 是 Web 框架",
        "embedding": np.random.randn(1536).tolist(),
        "category": "web",
    },
]

client.insert(
    collection_name="knowledge_base",
    data=documents,
)

# --- 搜索 ---
query_vector = np.random.randn(1536).tolist()

results = client.search(
    collection_name="knowledge_base",
    data=[query_vector],
    limit=5,
    output_fields=["content", "category"],
    search_params={"metric_type": "COSINE", "params": {"ef": 100}},
)

for hits in results:
    for hit in hits:
        print(f"  [{hit['distance']:.4f}] {hit['entity']['content']}")

# --- 带过滤的搜索 ---
results = client.search(
    collection_name="knowledge_base",
    data=[query_vector],
    limit=5,
    filter='category == "language"',
    output_fields=["content", "category"],
)

# --- 删除 ---
client.delete(
    collection_name="knowledge_base",
    filter='category == "web"',
)

# --- 统计 ---
stats = client.get_collection_stats("knowledge_base")
print(f"文档数: {stats['row_count']}")
'''

print(milvus_example)


# ============================================================
# 4. 索引类型选择
# ============================================================

print("\n" + "=" * 60)
print("4. Milvus 索引类型")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────────┐
│  索引类型    │ 精度  │ 速度  │ 内存  │ 适用场景                  │
├─────────────┼──────┼──────┼──────┼─────────────────────────┤
│  FLAT       │ 100% │ 慢   │ 高   │ <10万，需要精确结果       │
│  IVF_FLAT   │ 95%  │ 快   │ 中   │ 10万-1000万，平衡型      │
│  IVF_SQ8    │ 90%  │ 很快 │ 低   │ 内存有限，可接受精度损失  │
│  IVF_PQ     │ 85%  │ 最快 │ 最低 │ 超大规模，内存极度有限    │
│  HNSW       │ 99%  │ 很快 │ 高   │ 高精度要求（推荐）        │
│  SCANN      │ 95%  │ 很快 │ 中   │ Google 方案，平衡型      │
└──────────────────────────────────────────────────────────────────┘

推荐选择：
  - 默认用 HNSW（精度高，速度快，就是费内存）
  - 内存紧张用 IVF_SQ8 或 IVF_PQ
  - 数据量小（<10万）用 FLAT

HNSW 参数：
  - M: 每层连接数，越大越准但越费内存（推荐 16-64）
  - efConstruction: 构建时搜索宽度（推荐 100-500）
  - ef: 查询时搜索宽度（推荐 50-200，越大越准越慢）

距离度量：
  - COSINE: 余弦相似度（最常用，文本检索）
  - L2: 欧几里得距离
  - IP: 内积（归一化后等价于余弦）
""")


# ============================================================
# 5. 三种向量数据库对比
# ============================================================

print("=" * 60)
print("5. 向量数据库选型总结")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────────────┐
│  维度          │ ChromaDB        │ pgvector        │ Milvus          │
├───────────────┼────────────────┼────────────────┼────────────────┤
│  定位          │ 轻量级          │ PG 扩展         │ 专业向量数据库   │
│  规模          │ <100万          │ <500万          │ 十亿级          │
│  安装          │ pip install     │ 需要 PG         │ Docker/Cloud    │
│  分布式        │ ❌              │ ❌（PG 主从）    │ ✅ 原生分布式   │
│  SQL 支持      │ ❌              │ ✅ 完整 SQL     │ 类 SQL          │
│  过滤          │ 基本            │ 强（SQL）       │ 强（表达式）    │
│  JOIN          │ ❌              │ ✅              │ ❌              │
│  事务          │ ❌              │ ✅ ACID         │ 最终一致        │
│  GPU 加速      │ ❌              │ ❌              │ ✅              │
│  运维复杂度    │ 低              │ 中              │ 高              │
│  云服务        │ ❌              │ 各种 PG 云      │ Zilliz Cloud    │
│  LangChain     │ ✅ 原生支持     │ ✅              │ ✅              │
├───────────────┼────────────────┼────────────────┼────────────────┤
│  推荐场景      │ 原型/小项目     │ 已有PG/中规模   │ 大规模/高性能   │
└──────────────────────────────────────────────────────────────────────┘

决策树：
  Q: 数据量多大？
    < 100万 → Q: 已有 PostgreSQL？
                是 → pgvector
                否 → ChromaDB
    > 100万 → Q: 需要分布式？
                是 → Milvus / Pinecone
                否 → pgvector + 分区

其他选择：
  - Pinecone: 全托管，最省心，但贵
  - Weaviate: 功能丰富，支持多模态
  - Qdrant: Rust 写的，性能好
  - FAISS: Meta 开源，库不是数据库，需要自己管理持久化
""")


print("\n\n✅ Day 3 - Part 3 完成！")
print("下一步: 04_embedding_models.py —— Embedding 模型对比")
