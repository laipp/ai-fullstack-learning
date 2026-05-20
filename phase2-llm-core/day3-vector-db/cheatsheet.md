# Day 3 向量数据库速查表

## 三大向量数据库对比

| 维度 | ChromaDB | pgvector | Milvus |
|------|----------|----------|--------|
| 定位 | 轻量级 | PG 扩展 | 专业向量DB |
| 规模 | <100万 | <500万 | 十亿级 |
| 安装 | pip install | 需要 PG | Docker |
| SQL | ❌ | ✅ | 类 SQL |
| JOIN | ❌ | ✅ | ❌ |
| 分布式 | ❌ | ❌ | ✅ |
| 推荐场景 | 原型/小项目 | 已有PG | 大规模 |

## ChromaDB 速查

```python
import chromadb

# 内存模式
client = chromadb.Client()

# 持久化
client = chromadb.PersistentClient(path="./data")

# 创建 Collection
collection = client.get_or_create_collection(
    name="my_kb",
    metadata={"hnsw:space": "cosine"},
)

# 添加
collection.add(
    documents=["text1", "text2"],
    metadatas=[{"k": "v"}, {"k": "v"}],
    ids=["id1", "id2"],
)

# 搜索
results = collection.query(
    query_texts=["query"],
    n_results=5,
    where={"category": "ai"},
    where_document={"$contains": "Python"},
)

# 更新
collection.update(ids=["id1"], documents=["new text"])

# 删除
collection.delete(ids=["id1"])
collection.delete(where={"category": "old"})
```

## ChromaDB 过滤语法

```python
# 等于
{"field": "value"}

# 比较
{"field": {"$gt": 10}}    # >, >=, <, <=
{"field": {"$ne": "x"}}   # 不等于
{"field": {"$in": [1,2]}} # 在列表中

# 逻辑组合
{"$and": [{"a": 1}, {"b": 2}]}
{"$or": [{"a": 1}, {"a": 2}]}

# 文档内容
where_document={"$contains": "keyword"}
```

## pgvector 速查

```sql
-- 启用扩展
CREATE EXTENSION IF NOT EXISTS vector;

-- 创建表
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding vector(1536),
    metadata JSONB
);

-- 插入
INSERT INTO documents (content, embedding)
VALUES ('text', '[0.1, 0.2, ...]'::vector);

-- 搜索（余弦距离）
SELECT content, 1 - (embedding <=> $1) AS similarity
FROM documents
ORDER BY embedding <=> $1
LIMIT 5;

-- 创建索引
CREATE INDEX ON documents
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 调整搜索参数
SET hnsw.ef_search = 100;
```

## pgvector 距离运算符

| 运算符 | 含义 | 用途 |
|--------|------|------|
| `<->` | L2 距离 | 欧几里得 |
| `<=>` | 余弦距离 | 文本检索（最常用）|
| `<#>` | 内积距离 | 归一化向量 |

## Milvus 速查

```python
from pymilvus import MilvusClient

# Milvus Lite
client = MilvusClient("./milvus.db")

# 创建 Collection
client.create_collection(
    collection_name="kb",
    dimension=1536,
)

# 插入
client.insert("kb", [
    {"content": "text", "vector": [...]}
])

# 搜索
results = client.search(
    "kb",
    data=[query_vector],
    limit=5,
    filter='category == "ai"',
    output_fields=["content"],
)
```

## Embedding 模型选型

| 模型 | 维度 | 中文 | 价格 | 推荐场景 |
|------|------|------|------|----------|
| OpenAI text-embedding-3-small | 1536 | ✅ | $0.02/1M | 通用首选 |
| BGE-M3 | 1024 | ✅ | 免费 | 开源最强 |
| GTE-Qwen2 | 1024 | ✅ | 免费 | 中文最强 |
| all-MiniLM-L6-v2 | 384 | ❌ | 免费 | 英文轻量 |

## 索引类型选型

| 数据量 | 推荐索引 | 参数 |
|--------|----------|------|
| <10万 | FLAT | 无需索引 |
| 10万-100万 | HNSW | M=16, ef=200 |
| 100万-1000万 | IVF_FLAT / HNSW | nlist=1000 |
| >1000万 | IVF_SQ8 / IVF_PQ | 按内存选 |

## HNSW 参数

| 参数 | 含义 | 推荐值 |
|------|------|--------|
| M | 每层连接数 | 16-64 |
| efConstruction | 构建搜索宽度 | 100-500 |
| ef (ef_search) | 查询搜索宽度 | 50-200 |

ef 越大 → 越准但越慢，生产环境根据延迟要求调整。

## 内存估算

```
FLAT:     n × d × 4 bytes
HNSW:     n × (d × 4 + M × 2 × 8) bytes
IVF_SQ8:  n × d bytes
IVF_PQ:   n × M_pq bytes

示例（100万向量，1536维）：
  FLAT:  ~6 GB
  HNSW:  ~6.5 GB
  SQ8:   ~1.5 GB
  PQ:    ~64 MB
```

## 常见坑

1. **换 Embedding 模型不重建索引** → 向量空间不一致，结果错乱
2. **不设分数阈值** → 返回不相关结果
3. **ChromaDB 用内存模式上生产** → 重启数据丢失
4. **pgvector 不建索引** → 数据量大时查询很慢
5. **HNSW ef 设太小** → 精度下降明显
6. **批量插入不分批** → 内存溢出
7. **不做归一化** → 余弦相似度计算不准
