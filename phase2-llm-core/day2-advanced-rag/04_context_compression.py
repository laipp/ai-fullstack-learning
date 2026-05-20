"""
Phase 2 - Day 2: 上下文压缩 —— 给 LLM 更精炼的信息

检索到的文档往往包含大量无关内容。
直接把整个 chunk 塞给 LLM，会：
  - 浪费 token（成本高）
  - 引入噪声（LLM 可能被无关信息误导）
  - 超出上下文窗口

上下文压缩 = 只保留和问题相关的部分。

本文件内容：
  1. 为什么需要上下文压缩？
  2. 基于 LLM 的压缩（Extractive）
  3. 基于 LLM 的压缩（Abstractive）
  4. 相关性过滤
  5. 组合压缩策略

运行方式: python 04_context_compression.py
"""

# ============================================================
# 1. 问题场景
# ============================================================

print("=" * 60)
print("1. 为什么需要上下文压缩？")
print("=" * 60)

print("""
场景：用户问 "Python 的包管理工具有哪些？"

检索到的 chunk（500 字符）：
  "Python 是一门高级编程语言，由 Guido van Rossum 于 1991 年创建。
   它支持面向对象和函数式编程。Python 的标准库非常丰富。
   【在包管理方面，pip 是官方工具，Poetry 和 uv 是更现代的选择。】
   Python 在 AI 领域非常流行，有 NumPy、Pandas 等库..."

问题：500 字符中只有 1 句话是相关的。

压缩后：
  "在包管理方面，pip 是官方工具，Poetry 和 uv 是更现代的选择。"

好处：
  - 减少 token 消耗（成本降低 80%+）
  - 减少噪声（LLM 不会被无关信息干扰）
  - 可以塞更多文档（同样的 token 预算，检索更多）
""")


# ============================================================
# 2. 抽取式压缩（Extractive Compression）
# ============================================================

print("=" * 60)
print("2. 抽取式压缩 —— 提取相关句子")
print("=" * 60)

print("""
思路：从文档中提取和问题最相关的句子，丢弃其余部分。
不改变原文，只做"选择"。

方法：
  - 基于相似度：计算每句话和 query 的相似度，保留高分句子
  - 基于 LLM：让 LLM 标记哪些句子相关
""")

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ExtractiveCompressor:
    """
    抽取式压缩器
    
    从文档中提取和 query 最相关的句子
    """
    
    def __init__(self, top_k_sentences: int = 3, min_score: float = 0.1):
        self.top_k_sentences = top_k_sentences
        self.min_score = min_score
    
    def _split_sentences(self, text: str) -> list[str]:
        """按句子切分"""
        sentences = re.split(r'(?<=[。！？.!?\n])\s*', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]
    
    def compress(self, query: str, document: str) -> str:
        """提取相关句子"""
        sentences = self._split_sentences(document)
        if not sentences:
            return document
        
        # 计算每句话和 query 的相似度
        vectorizer = TfidfVectorizer()
        try:
            all_texts = [query] + sentences
            vectors = vectorizer.fit_transform(all_texts)
            query_vec = vectors[0:1]
            sent_vecs = vectors[1:]
            
            scores = cosine_similarity(query_vec, sent_vecs)[0]
        except ValueError:
            return document
        
        # 选择 top_k 且分数超过阈值的句子
        scored_sentences = list(zip(sentences, scores))
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        selected = []
        for sent, score in scored_sentences[:self.top_k_sentences]:
            if score >= self.min_score:
                selected.append(sent)
        
        if not selected:
            # 如果没有超过阈值的，返回分数最高的一句
            selected = [scored_sentences[0][0]]
        
        # 按原文顺序排列
        ordered = [s for s in sentences if s in selected]
        return " ".join(ordered)


# 演示
compressor = ExtractiveCompressor(top_k_sentences=2, min_score=0.05)

document = """Python 是一门高级编程语言，由 Guido van Rossum 于 1991 年创建。
它支持面向对象和函数式编程，语法简洁优雅。
Python 的标准库非常丰富，被称为自带电池的语言。
在包管理方面，pip 是 Python 官方的包管理工具，可以从 PyPI 安装第三方库。
Poetry 是一个更现代的依赖管理工具，支持锁文件和虚拟环境管理。
uv 是用 Rust 编写的超快包管理器，兼容 pip 的用法。
Python 在 AI 和数据科学领域非常流行。
NumPy、Pandas、Scikit-learn 是数据科学的基础库。"""

query = "Python 的包管理工具有哪些？"
compressed = compressor.compress(query, document)

print(f"查询: {query}")
print(f"原文: {len(document)} 字符")
print(f"压缩后: {len(compressed)} 字符 (压缩率: {len(compressed)/len(document)*100:.0f}%)")
print(f"内容: {compressed}")


# ============================================================
# 3. 生成式压缩（Abstractive Compression）
# ============================================================

print("\n" + "=" * 60)
print("3. 生成式压缩 —— 用 LLM 重写")
print("=" * 60)

print("""
思路：让 LLM 阅读文档，只输出和问题相关的信息。
可以改写、总结、重组，不限于原文句子。

优点：更灵活，可以合并多个相关片段
缺点：需要调 LLM（成本），可能引入幻觉
""")


class AbstractiveCompressor:
    """
    生成式压缩器（LLM-based）
    """
    
    PROMPT = """请从以下文档中提取与问题相关的信息。
只输出相关内容，去掉无关信息。如果文档与问题完全无关，输出"无相关信息"。

问题：{query}

文档：
{document}

相关信息："""
    
    def __init__(self, llm_fn=None):
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_llm(self, prompt: str) -> str:
        """模拟 LLM 压缩"""
        if "包管理" in prompt:
            return "Python 的包管理工具包括：pip（官方工具，从 PyPI 安装）、Poetry（现代依赖管理，支持锁文件）、uv（Rust 编写，速度极快）。"
        elif "Web 框架" in prompt:
            return "FastAPI 是基于 Starlette 的高性能 Web 框架，支持自动 API 文档生成。"
        else:
            return "无相关信息"
    
    def compress(self, query: str, document: str) -> str:
        """用 LLM 压缩文档"""
        prompt = self.PROMPT.format(query=query, document=document)
        return self.llm_fn(prompt)


# 演示
abs_compressor = AbstractiveCompressor()
compressed = abs_compressor.compress(query, document)

print(f"查询: {query}")
print(f"LLM 压缩结果: {compressed}")
print(f"压缩率: {len(compressed)/len(document)*100:.0f}%")


# ============================================================
# 4. 相关性过滤
# ============================================================

print("\n" + "=" * 60)
print("4. 相关性过滤 —— 丢弃不相关的文档")
print("=" * 60)

print("""
有时候检索返回的文档根本不相关（尤其是 top_k 设得大的时候）。
相关性过滤 = 在送入 LLM 之前，过滤掉不相关的文档。

方法：
  1. 分数阈值：低于某个分数的直接丢弃
  2. LLM 判断：让 LLM 判断文档是否和问题相关
  3. Cross-Encoder：用专门的模型打分
""")


class RelevanceFilter:
    """
    相关性过滤器
    """
    
    def __init__(self, min_score: float = 0.1, use_llm: bool = False):
        self.min_score = min_score
        self.use_llm = use_llm
    
    def filter_by_score(self, documents: list[dict], scores: list[float]) -> list[dict]:
        """基于分数过滤"""
        filtered = []
        for doc, score in zip(documents, scores):
            if score >= self.min_score:
                filtered.append({**doc, "score": score})
        return filtered
    
    def filter_by_relevance(self, query: str, documents: list[str]) -> list[dict]:
        """
        基于相似度过滤
        """
        if not documents:
            return []
        
        vectorizer = TfidfVectorizer()
        try:
            all_texts = [query] + documents
            vectors = vectorizer.fit_transform(all_texts)
            scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
        except ValueError:
            return [{"content": d, "score": 0, "relevant": True} for d in documents]
        
        results = []
        for doc, score in zip(documents, scores):
            results.append({
                "content": doc,
                "score": float(score),
                "relevant": score >= self.min_score,
            })
        
        return [r for r in results if r["relevant"]]


# 演示
filter = RelevanceFilter(min_score=0.05)

test_docs = [
    "pip 是 Python 的包管理工具",
    "今天天气很好，适合出去散步",
    "Poetry 管理 Python 项目依赖",
    "JavaScript 使用 npm 管理包",
    "uv 是新一代 Python 包管理器",
]

query = "Python 包管理"
filtered = filter.filter_by_relevance(query, test_docs)

print(f"查询: {query}")
print(f"原始文档: {len(test_docs)} 个")
print(f"过滤后: {len(filtered)} 个")
for doc in filtered:
    print(f"  [{doc['score']:.3f}] {doc['content']}")


# ============================================================
# 5. 组合压缩 Pipeline
# ============================================================

print("\n" + "=" * 60)
print("5. 组合压缩 Pipeline")
print("=" * 60)

print("""
实际项目中，通常组合多种压缩策略：

  检索结果（10 个文档）
    ↓ 相关性过滤（丢弃不相关的）
  相关文档（5 个）
    ↓ 抽取式压缩（每个文档只保留相关句子）
  压缩后文档（5 个，但更短）
    ↓ 合并 + 去重
  最终上下文（送入 LLM）
""")


class ContextCompressionPipeline:
    """
    上下文压缩 Pipeline
    """
    
    def __init__(
        self,
        relevance_threshold: float = 0.05,
        max_sentences_per_doc: int = 3,
        max_total_chars: int = 2000,
    ):
        self.relevance_filter = RelevanceFilter(min_score=relevance_threshold)
        self.extractor = ExtractiveCompressor(
            top_k_sentences=max_sentences_per_doc,
            min_score=0.01,
        )
        self.max_total_chars = max_total_chars
    
    def compress(self, query: str, documents: list[str]) -> str:
        """
        完整的压缩流程：
          过滤 → 抽取 → 合并 → 截断
        """
        # Step 1: 相关性过滤
        relevant_docs = self.relevance_filter.filter_by_relevance(query, documents)
        
        if not relevant_docs:
            return "未找到相关信息。"
        
        # Step 2: 对每个文档做抽取式压缩
        compressed_parts = []
        for doc_info in relevant_docs:
            compressed = self.extractor.compress(query, doc_info["content"])
            if compressed and compressed != doc_info["content"]:
                compressed_parts.append(compressed)
            else:
                compressed_parts.append(doc_info["content"])
        
        # Step 3: 合并
        combined = "\n\n".join(compressed_parts)
        
        # Step 4: 如果还是太长，截断
        if len(combined) > self.max_total_chars:
            combined = combined[:self.max_total_chars] + "..."
        
        return combined


# 演示
pipeline = ContextCompressionPipeline(
    relevance_threshold=0.03,
    max_sentences_per_doc=2,
    max_total_chars=500,
)

test_documents = [
    "Python 是一门高级编程语言。它支持面向对象编程。pip 是 Python 的包管理工具。Poetry 提供更现代的依赖管理。",
    "JavaScript 是 Web 开发的核心语言。Node.js 让 JS 可以运行在服务端。npm 是 JS 的包管理器。",
    "今天天气晴朗，温度 25 度。适合户外活动。公园里的花开了。",
    "uv 是用 Rust 编写的 Python 包管理器。它比 pip 快 10-100 倍。支持 pip 的所有命令。",
]

query = "Python 包管理工具"
result = pipeline.compress(query, test_documents)

print(f"查询: {query}")
print(f"输入: {len(test_documents)} 个文档, 总 {sum(len(d) for d in test_documents)} 字符")
print(f"输出: {len(result)} 字符")
print(f"压缩后内容:\n{result}")


# ============================================================
# 6. 最佳实践
# ============================================================

print("\n" + "=" * 60)
print("6. 上下文压缩最佳实践")
print("=" * 60)

print("""
1. 什么时候需要压缩？
   - chunk_size 较大（>500 字符）
   - 检索 top_k 较多（>5）
   - 模型上下文窗口有限
   - 需要控制成本

2. 什么时候不需要？
   - chunk_size 已经很小（<200 字符）
   - 只检索 top 3
   - 用的是长上下文模型（128K+）
   - 延迟敏感（压缩本身需要时间）

3. 策略选择
   ┌──────────────────────────────────────────────┐
   │  场景              │ 推荐策略               │
   ├───────────────────┼───────────────────────┤
   │  快速、低成本      │ 相似度过滤 + 抽取式    │
   │  高质量            │ LLM 生成式压缩         │
   │  平衡              │ 过滤 + 抽取 + 截断     │
   │  多文档合并        │ LLM 摘要              │
   └──────────────────────────────────────────────┘

4. 注意事项
   ❌ 压缩不能丢失关键信息
   ❌ 生成式压缩可能引入幻觉
   ❌ 过度压缩导致上下文不够
   ✅ 保留来源信息（哪个文档的哪部分）
   ✅ 压缩后做质量检查
""")


print("\n\n✅ Day 2 - Part 4 完成！")
print("下一步: 05_advanced_rag_patterns.py —— 高级 RAG 模式")
