# Day 2 RAG 进阶速查表

## 分块策略选型

| 策略 | 精度 | 上下文 | 成本 | 适用场景 |
|------|------|--------|------|----------|
| RecursiveCharacter | ⭐⭐⭐ | ⭐⭐⭐ | ⭐ | 通用（默认选） |
| Parent-Child | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | 精确+上下文都要 |
| Semantic | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | 高质量要求 |
| Proposition | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | 事实密集型 |

## Parent-Child 分块

```python
# 大块用于给 LLM 上下文，小块用于检索
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=500)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=100)

# 检索到 child → 返回对应的 parent
```

## 混合检索

```python
# 向量检索（语义匹配）
vector_results = vector_store.similarity_search(query, k=10)

# BM25 检索（关键词匹配）
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi(tokenized_docs)
bm25_scores = bm25.get_scores(tokenized_query)

# RRF 融合
def rrf_score(rank, k=60):
    return 1 / (k + rank + 1)

# 最终分数 = Σ rrf_score(rank_in_each_list)
```

## RRF（Reciprocal Rank Fusion）

```python
def rrf_fusion(results_lists, k=60, top_k=10):
    scores = {}
    for results in results_lists:
        for rank, (doc_id, _) in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
```

## Reranker

```python
# Cohere Reranker（最方便）
import cohere
co = cohere.Client("api-key")
results = co.rerank(
    query="查询",
    documents=["doc1", "doc2"],
    model="rerank-multilingual-v3.0",
    top_n=3,
)

# BGE Reranker（开源本地）
from FlagEmbedding import FlagReranker
reranker = FlagReranker("BAAI/bge-reranker-v2-m3")
scores = reranker.compute_score([["query", "doc1"], ["query", "doc2"]])

# Cross-Encoder
from sentence_transformers import CrossEncoder
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
scores = model.predict([("query", "doc1"), ("query", "doc2")])
```

## 查询改写策略

### HyDE（假设性文档嵌入）

```python
# 让 LLM 生成假设答案，用答案做检索
prompt = f"请回答：{query}"
hypothetical_answer = llm(prompt)
results = vector_search(hypothetical_answer)  # 用答案检索
```

### Multi-Query

```python
# 生成多个查询变体，分别检索后合并
prompt = f"将以下问题改写成3个不同表述：{query}"
variants = llm(prompt).split("\n")
all_results = [search(v) for v in variants]
final = rrf_fusion(all_results)
```

### Step-Back

```python
# 问更通用的问题
prompt = f"将以下具体问题改写成更通用的问题：{query}"
general_query = llm(prompt)
# 用原始查询 + 通用查询 分别检索
```

### Sub-Question

```python
# 拆分复杂问题
prompt = f"将以下复杂问题分解成子问题：{query}"
sub_questions = llm(prompt).split("\n")
# 每个子问题分别检索
```

## 上下文压缩

```python
# 抽取式：保留相关句子
def extract_relevant(query, document):
    sentences = split_sentences(document)
    scores = [similarity(query, s) for s in sentences]
    return [s for s, score in zip(sentences, scores) if score > threshold]

# 生成式：LLM 压缩
prompt = f"从文档中提取与问题相关的信息：\n问题：{query}\n文档：{doc}"
compressed = llm(prompt)
```

## 完整检索 Pipeline

```
用户查询
  ↓ 查询改写（Multi-Query / HyDE）
多个查询变体
  ↓ 并行检索
  ┌─── 向量检索 ───┐  ┌─── BM25 ───┐
  └────────────────┘  └────────────┘
  ↓ RRF 融合
候选文档（20个）
  ↓ Reranker 精排
Top 文档（5个）
  ↓ 上下文压缩
精炼上下文
  ↓ LLM 生成
最终回答
```

## 高级 RAG 模式

### Self-RAG
- LLM 自己判断是否需要检索
- 适用：混合场景（有些问题不需要检索）

### Corrective RAG (CRAG)
- 检索后评估质量，不好就纠正
- 评估：Correct / Ambiguous / Incorrect
- Incorrect → Web 搜索补充

### Adaptive RAG
- 先分类问题类型，再选策略
- 简单 → 直接答 / 知识 → 基础RAG / 复杂 → 高级RAG

## 评估指标

| 指标 | 含义 | 计算 |
|------|------|------|
| Recall@K | 前K个结果中包含正确答案的比例 | 命中数 / 总正确数 |
| Precision@K | 前K个结果中相关的比例 | 相关数 / K |
| MRR | 正确答案的平均倒数排名 | 1/rank |
| NDCG | 考虑位置的评分 | DCG / IDCG |

## 参数经验值

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| recall_top_k | 20-50 | 召回阶段，宁多勿少 |
| rerank_top_k | 3-5 | 精排后取少量高质量 |
| RRF k | 60 | 标准值 |
| vector_weight | 0.5-0.7 | 语义为主调高 |
| chunk_size | 200-500 | 检索用 |
| parent_size | 500-1000 | 上下文用 |
| Multi-Query 数量 | 3-5 | 太多增加延迟 |

## 常见坑

1. **只用向量检索** → 精确关键词搜不到，加 BM25
2. **Reranker 对全量文档** → 太慢，只对 top 20-50 做
3. **不设分数阈值** → 返回不相关结果，设 min_score
4. **Multi-Query 太多** → 延迟高，3-5 个够了
5. **HyDE 的假设答案有幻觉** → 不影响，只是用来做检索
6. **压缩过度** → 关键信息丢失，保留完整句子
7. **不评估** → 不知道优化是否有效，一定要有评估指标
