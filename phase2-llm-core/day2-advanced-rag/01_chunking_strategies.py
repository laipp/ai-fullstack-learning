"""
Phase 2 - Day 2: 高级分块策略

Day 1 你学了 RecursiveCharacterTextSplitter。
今天深入三种更高级的分块策略：

  1. 父子文档（Parent-Child）：小块检索，大块送 LLM
  2. 语义分块（Semantic Chunking）：按语义边界切
  3. 命题分块（Proposition Chunking）：把文档拆成独立命题

这三种策略解决的核心问题：
  - 小块检索精确，但上下文不够
  - 大块上下文够，但检索噪声多
  - 如何两全其美？

运行方式: python 01_chunking_strategies.py
依赖: pip install langchain langchain-text-splitters numpy scikit-learn
"""

# ============================================================
# 1. 问题回顾：分块的两难
# ============================================================

print("=" * 60)
print("1. 分块的两难困境")
print("=" * 60)

print("""
  小块（100-200 字符）          大块（500-1000 字符）
  ─────────────────            ─────────────────────
  ✅ 检索精确                   ❌ 检索噪声多
  ❌ 上下文不够                 ✅ 上下文完整
  ❌ LLM 可能看不懂             ✅ LLM 能理解
  
  解决方案：
  ┌─────────────────────────────────────────────┐
  │  用小块做检索（精确匹配）                      │
  │  用大块送 LLM（完整上下文）                    │
  │                                             │
  │  这就是 Parent-Child 策略的核心思想            │
  └─────────────────────────────────────────────┘
""")


# ============================================================
# 2. Parent-Child 文档策略
# ============================================================

print("=" * 60)
print("2. Parent-Child 文档策略")
print("=" * 60)

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dataclasses import dataclass, field
import uuid


print("""
原理：
  1. 把文档切成大块（Parent，500-1000 字符）
  2. 每个大块再切成小块（Child，100-200 字符）
  3. 用小块做向量检索
  4. 检索到小块后，返回它的 Parent（大块）给 LLM

  ┌─────────────── Parent Chunk ───────────────┐
  │                                            │
  │  ┌─ Child 1 ─┐  ┌─ Child 2 ─┐  ┌─ Child 3 ─┐  │
  │  │  检索用    │  │  检索用    │  │  检索用    │  │
  │  └───────────┘  └───────────┘  └───────────┘  │
  │                                            │
  │  ← 整个 Parent 送给 LLM                     │
  └────────────────────────────────────────────┘
""")


@dataclass
class ParentChildChunk:
    """父子文档块"""
    parent_id: str
    parent_content: str
    children: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class ParentChildSplitter:
    """
    父子文档分块器
    
    用法：
      splitter = ParentChildSplitter(parent_size=500, child_size=100)
      result = splitter.split(documents)
      # result.children 用于检索
      # 检索到 child 后，通过 parent_id 找到完整的 parent
    """
    
    def __init__(
        self,
        parent_size: int = 500,
        parent_overlap: int = 50,
        child_size: int = 100,
        child_overlap: int = 20,
    ):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=parent_overlap,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
        )
    
    def split(self, documents: list[Document]) -> list[ParentChildChunk]:
        """分割文档为父子结构"""
        results = []
        
        for doc in documents:
            # Step 1: 切成 Parent 块
            parent_chunks = self.parent_splitter.split_text(doc.page_content)
            
            for parent_text in parent_chunks:
                parent_id = str(uuid.uuid4())[:8]
                
                # Step 2: 每个 Parent 再切成 Child 块
                child_texts = self.child_splitter.split_text(parent_text)
                children = [
                    {
                        "child_id": f"{parent_id}_c{i}",
                        "content": child_text,
                        "parent_id": parent_id,
                    }
                    for i, child_text in enumerate(child_texts)
                ]
                
                results.append(ParentChildChunk(
                    parent_id=parent_id,
                    parent_content=parent_text,
                    children=children,
                    metadata={**doc.metadata, "parent_id": parent_id},
                ))
        
        return results
    
    def get_all_children(self, chunks: list[ParentChildChunk]) -> list[Document]:
        """获取所有 child 文档（用于建索引）"""
        children = []
        for chunk in chunks:
            for child in chunk.children:
                children.append(Document(
                    page_content=child["content"],
                    metadata={
                        "parent_id": child["parent_id"],
                        "child_id": child["child_id"],
                    },
                ))
        return children
    
    def get_parent_by_id(self, chunks: list[ParentChildChunk], parent_id: str) -> str:
        """根据 parent_id 获取完整的 parent 内容"""
        for chunk in chunks:
            if chunk.parent_id == parent_id:
                return chunk.parent_content
        return ""


# 演示
sample_doc = Document(
    page_content="""Python 是一门高级编程语言，由 Guido van Rossum 于 1991 年创建。它的设计哲学强调代码的可读性和简洁性，使用缩进来定义代码块而不是花括号。

Python 支持多种编程范式，包括面向对象编程、函数式编程和过程式编程。它的标准库非常丰富，涵盖了文件操作、网络编程、数据处理等常见需求，因此被称为"自带电池"的语言。

在 AI 和数据科学领域，Python 是最流行的语言。NumPy、Pandas、Scikit-learn、TensorFlow、PyTorch 等库构成了强大的生态系统。LangChain 和 LlamaIndex 等框架让 Python 成为 LLM 应用开发的首选语言。

Python 的包管理工具 pip 让安装第三方库变得简单。虚拟环境（venv）帮助隔离不同项目的依赖。Poetry 和 uv 是更现代的包管理方案。""",
    metadata={"source": "python_guide.md"},
)

splitter = ParentChildSplitter(parent_size=200, child_size=80)
chunks = splitter.split([sample_doc])

print(f"原文: {len(sample_doc.page_content)} 字符")
print(f"Parent 块: {len(chunks)} 个")
print(f"Child 块: {sum(len(c.children) for c in chunks)} 个\n")

for i, chunk in enumerate(chunks):
    print(f"Parent {i+1} ({len(chunk.parent_content)} 字符): {chunk.parent_content[:50]}...")
    for child in chunk.children:
        print(f"  Child: {child['content'][:40]}...")
    print()

# 模拟检索流程
print("--- 模拟检索流程 ---")
print("1. 用 child 做检索（假设匹配到第一个 parent 的第一个 child）")
matched_child = chunks[0].children[0]
print(f"   匹配的 child: {matched_child['content'][:50]}...")

print("2. 通过 parent_id 获取完整上下文")
parent_content = splitter.get_parent_by_id(chunks, matched_child["parent_id"])
print(f"   返回的 parent: {parent_content[:100]}...")
print(f"   上下文从 {len(matched_child['content'])} 字符扩展到 {len(parent_content)} 字符")


# ============================================================
# 3. 语义分块（Semantic Chunking）
# ============================================================

print("\n" + "=" * 60)
print("3. 语义分块 —— 按意思切，不按字数切")
print("=" * 60)

print("""
原理：
  1. 把文本按句子切分
  2. 计算相邻句子的 Embedding 相似度
  3. 相似度低于阈值的地方 = 话题转换 = 切分点

  相似度: 0.9  0.85  0.3  0.88  0.92  0.25  0.87
  句子:    S1   S2   S3 | S4   S5   S6 | S7   S8
                        ↑              ↑
                    话题转换        话题转换
""")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


class SemanticChunker:
    """
    语义分块器
    
    用 TF-IDF 模拟 Embedding（实际生产用 OpenAI Embedding）
    """
    
    def __init__(self, threshold: float = 0.3, min_chunk_size: int = 50):
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
    
    def _split_sentences(self, text: str) -> list[str]:
        """按句子切分"""
        # 中英文句号、换行
        sentences = re.split(r'(?<=[。！？.!?\n])\s*', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]
    
    def _compute_similarities(self, sentences: list[str]) -> list[float]:
        """计算相邻句子的相似度"""
        if len(sentences) < 2:
            return []
        
        vectorizer = TfidfVectorizer()
        try:
            vectors = vectorizer.fit_transform(sentences)
        except ValueError:
            return [1.0] * (len(sentences) - 1)
        
        similarities = []
        for i in range(len(sentences) - 1):
            sim = cosine_similarity(vectors[i:i+1], vectors[i+1:i+2])[0][0]
            similarities.append(sim)
        
        return similarities
    
    def split_text(self, text: str) -> list[str]:
        """语义分块"""
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [text]
        
        similarities = self._compute_similarities(sentences)
        
        # 找切分点：相似度低于阈值的位置
        chunks = []
        current_chunk = [sentences[0]]
        
        for i, sim in enumerate(similarities):
            if sim < self.threshold and len("".join(current_chunk)) >= self.min_chunk_size:
                chunks.append("".join(current_chunk))
                current_chunk = [sentences[i + 1]]
            else:
                current_chunk.append(sentences[i + 1])
        
        if current_chunk:
            chunks.append("".join(current_chunk))
        
        return chunks


# 演示
semantic_text = """Python 是一门优雅的编程语言。它由 Guido van Rossum 创建。Python 的语法简洁易读，适合初学者。

机器学习是人工智能的一个重要分支。深度学习使用多层神经网络。TensorFlow 和 PyTorch 是主流框架。

FastAPI 是一个高性能的 Web 框架。它基于 Starlette 和 Pydantic。FastAPI 自动生成 API 文档。"""

chunker = SemanticChunker(threshold=0.2, min_chunk_size=30)
semantic_chunks = chunker.split_text(semantic_text)

print(f"语义分块结果 ({len(semantic_chunks)} 块):\n")
for i, chunk in enumerate(semantic_chunks):
    print(f"Chunk {i+1}: {chunk[:80]}...")
    print()


# ============================================================
# 4. 命题分块（Proposition Chunking）
# ============================================================

print("=" * 60)
print("4. 命题分块 —— 把文档拆成独立事实")
print("=" * 60)

print("""
思路：用 LLM 把文档拆成独立的、自包含的命题（proposition）。

原文：
  "Python 由 Guido 创建于 1991 年，是一门动态类型语言，
   支持面向对象和函数式编程。"

拆成命题：
  1. "Python 是一门编程语言"
  2. "Python 由 Guido van Rossum 创建"
  3. "Python 创建于 1991 年"
  4. "Python 是动态类型语言"
  5. "Python 支持面向对象编程"
  6. "Python 支持函数式编程"

每个命题都是独立的、可以单独理解的事实。
检索时匹配更精确，因为每个命题只表达一个意思。

实现方式：
  - 用 LLM 做命题提取（Prompt: "把以下文本拆成独立的事实陈述"）
  - 每个命题作为一个 chunk
  - 同时保留原文引用（用于给 LLM 提供上下文）
""")


class PropositionChunker:
    """
    命题分块器（模拟版）
    
    实际生产中用 LLM 提取命题。
    这里用规则模拟，展示思路。
    """
    
    EXTRACTION_PROMPT = """请将以下文本拆分成独立的事实陈述（命题）。
每个命题应该：
1. 是一个完整的句子
2. 只表达一个事实
3. 脱离上下文也能理解（把代词替换为具体名词）

文本：
{text}

请输出命题列表，每行一个："""
    
    def split_text_simulated(self, text: str) -> list[dict]:
        """
        模拟命题提取（实际用 LLM）
        这里用简单规则：按句号切分，每句作为一个命题
        """
        sentences = re.split(r'[。.！!？?\n]+', text)
        propositions = []
        
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 10:  # 过滤太短的
                propositions.append({
                    "proposition": sent,
                    "source_text": text[:200],  # 保留原文引用
                })
        
        return propositions


# 演示
prop_chunker = PropositionChunker()
props = prop_chunker.split_text_simulated(
    "Python 由 Guido 创建于 1991 年，是一门动态类型语言。"
    "它支持面向对象和函数式编程。标准库非常丰富。"
    "在 AI 领域，Python 是最流行的语言。"
)

print(f"命题提取结果 ({len(props)} 个命题):")
for i, p in enumerate(props):
    print(f"  {i+1}. {p['proposition']}")


# ============================================================
# 5. 分块策略对比
# ============================================================

print("\n" + "=" * 60)
print("5. 分块策略对比 + 选型指南")
print("=" * 60)

print("""
┌────────────────────────────────────────────────────────────────┐
│  策略              │ 精度  │ 上下文 │ 成本  │ 适用场景          │
├───────────────────┼──────┼───────┼──────┼─────────────────┤
│  固定大小          │ ⭐⭐   │ ⭐⭐⭐  │ ⭐    │ 快速原型          │
│  递归字符          │ ⭐⭐⭐  │ ⭐⭐⭐  │ ⭐    │ 通用场景（默认选） │
│  Markdown 标题     │ ⭐⭐⭐  │ ⭐⭐⭐⭐ │ ⭐    │ 结构化文档        │
│  Parent-Child     │ ⭐⭐⭐⭐ │ ⭐⭐⭐⭐ │ ⭐⭐   │ 需要精确+上下文   │
│  语义分块          │ ⭐⭐⭐⭐ │ ⭐⭐⭐  │ ⭐⭐⭐  │ 高质量要求        │
│  命题分块          │ ⭐⭐⭐⭐⭐│ ⭐⭐   │ ⭐⭐⭐⭐ │ 事实密集型文档    │
└────────────────────────────────────────────────────────────────┘

推荐路径：
  1. 先用 RecursiveCharacterTextSplitter（80% 场景够用）
  2. 效果不好 → 试 Parent-Child（精度+上下文都要）
  3. 文档结构清晰 → 用 Markdown/代码分块器
  4. 追求极致 → 语义分块 或 命题分块

实战经验：
  - chunk_size 不是越小越好，200-500 是甜区
  - overlap 设 10-20%，太多浪费，太少断裂
  - 分块后一定要人工抽查几个 chunk 的质量
  - 不同类型的文档可以用不同的分块策略
""")


print("\n\n✅ Day 2 - Part 1 完成！")
print("下一步: 02_retrieval_optimization.py —— 混合检索 + 重排序")
