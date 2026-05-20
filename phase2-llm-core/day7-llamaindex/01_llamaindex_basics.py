"""
Phase 2 - Day 7: LlamaIndex 框架入门

Day 1 你学了 LangChain，今天学另一个主流框架 LlamaIndex。
两者定位不同：
  - LangChain: 通用 LLM 应用框架（Chain 编排）
  - LlamaIndex: 专注数据索引和检索（RAG 专家）

本文件内容：
  1. LlamaIndex vs LangChain
  2. 核心概念：Document, Node, Index
  3. 数据连接器（Data Connectors）
  4. Index 类型详解
  5. Query Engine —— 查询引擎
  6. 实战：构建一个知识库问答系统

运行方式: python 01_llamaindex_basics.py
依赖安装: pip install llama-index
"""

import json
from typing import Optional

# ============================================================
# 1. LlamaIndex vs LangChain
# ============================================================

print("=" * 60)
print("1. LlamaIndex vs LangChain")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────┐
  │        LlamaIndex vs LangChain 对比                  │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  维度          │ LlamaIndex        │ LangChain      │
  │  ─────────────┼──────────────────┼───────────────  │
  │  定位          │ 数据框架          │ 通用框架        │
  │  核心能力      │ 索引 + 检索       │ Chain 编排      │
  │  RAG 支持      │ ⭐⭐⭐⭐⭐          │ ⭐⭐⭐⭐         │
  │  Agent 支持    │ ⭐⭐⭐             │ ⭐⭐⭐⭐⭐        │
  │  数据连接器    │ 160+ (LlamaHub)  │ 100+           │
  │  学习曲线      │ 中等              │ 较陡           │
  │  抽象程度      │ 高（开箱即用）    │ 中（灵活组合）  │
  │  适合场景      │ 知识库/文档问答   │ 复杂 AI 应用   │
  │                                                     │
  ├─────────────────────────────────────────────────────┤
  │  选择建议：                                          │
  │    • 纯 RAG/文档问答 → LlamaIndex                   │
  │    • 复杂 Agent/多步骤 → LangChain                  │
  │    • 两者可以混合使用！                              │
  │                                                     │
  └─────────────────────────────────────────────────────┘

LlamaIndex 的哲学：
  "让你的数据和 LLM 对话"
  
  数据 → Document → Node → Index → Query Engine → 回答
""")


# ============================================================
# 2. 核心概念：Document, Node, Index
# ============================================================

print("\n" + "=" * 60)
print("2. 核心概念：Document, Node, Index")
print("=" * 60)

print("""
LlamaIndex 的三层数据抽象：

  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │  Document（文档）                                    │
  │    │  原始数据的容器（一个文件 = 一个 Document）      │
  │    │  包含 text + metadata                          │
  │    ▼                                                │
  │  Node（节点）                                        │
  │    │  Document 分块后的单元                          │
  │    │  保留父文档引用和前后关系                       │
  │    ▼                                                │
  │  Index（索引）                                       │
  │    │  Node 的组织结构                               │
  │    │  支持不同的索引策略                             │
  │    ▼                                                │
  │  Query Engine（查询引擎）                            │
  │       接收问题，从 Index 检索，生成回答              │
  │                                                     │
  └─────────────────────────────────────────────────────┘

对比 Phase 1 手写版：
  Document = 你读取的原始文件
  Node = 你分块后的 chunk
  Index = 你的向量数据库
  Query Engine = 你的 RAG pipeline
""")

# --- 模拟 LlamaIndex 核心类 ---

class Document:
    """模拟 LlamaIndex Document"""
    def __init__(self, text: str, metadata: dict = None):
        self.text = text
        self.metadata = metadata or {}
        self.doc_id = f"doc_{id(self) % 10000}"
    
    def __repr__(self):
        return f"Document(id={self.doc_id}, text='{self.text[:30]}...', metadata={self.metadata})"


class Node:
    """模拟 LlamaIndex Node（TextNode）"""
    def __init__(self, text: str, doc_id: str, metadata: dict = None):
        self.text = text
        self.doc_id = doc_id  # 父文档 ID
        self.node_id = f"node_{id(self) % 10000}"
        self.metadata = metadata or {}
        self.embedding: Optional[list[float]] = None
    
    def __repr__(self):
        return f"Node(id={self.node_id}, doc={self.doc_id}, text='{self.text[:30]}...')"


# 创建示例
print("--- Document 和 Node ---")

doc = Document(
    text="Python 是一种解释型编程语言。它由 Guido van Rossum 在 1991 年创建。Python 强调代码可读性。",
    metadata={"source": "python_intro.md", "author": "教程"}
)
print(f"Document: {doc}")

# 分块为 Node
nodes = [
    Node("Python 是一种解释型编程语言。", doc.doc_id, {"chunk_index": 0}),
    Node("它由 Guido van Rossum 在 1991 年创建。", doc.doc_id, {"chunk_index": 1}),
    Node("Python 强调代码可读性。", doc.doc_id, {"chunk_index": 2}),
]

print(f"Nodes ({len(nodes)} 个):")
for node in nodes:
    print(f"  {node}")


# ============================================================
# 3. 数据连接器（Data Connectors）
# ============================================================

print("\n" + "=" * 60)
print("3. 数据连接器 —— 从各种来源加载数据")
print("=" * 60)

print("""
LlamaIndex 通过 LlamaHub 提供 160+ 数据连接器：

  ┌─────────────────────────────────────────────────────┐
  │  数据源              │ 连接器                        │
  │  ───────────────────┼────────────────────────────── │
  │  本地文件            │ SimpleDirectoryReader         │
  │  PDF                │ PDFReader                     │
  │  网页               │ SimpleWebPageReader           │
  │  数据库             │ DatabaseReader                │
  │  Notion             │ NotionPageReader              │
  │  Slack              │ SlackReader                   │
  │  GitHub             │ GithubRepositoryReader        │
  │  Google Docs        │ GoogleDocsReader              │
  │  Confluence         │ ConfluenceReader              │
  │  S3                 │ S3Reader                      │
  └─────────────────────────────────────────────────────┘
""")

# --- 模拟 SimpleDirectoryReader ---
print("--- 模拟 SimpleDirectoryReader ---")


class SimpleDirectoryReader:
    """模拟 LlamaIndex 的目录读取器"""
    
    def __init__(self, input_dir: str = None, input_files: list = None):
        self.input_dir = input_dir
        self.input_files = input_files or []
    
    def load_data(self) -> list[Document]:
        """加载数据为 Document 列表"""
        # 模拟加载
        mock_files = {
            "python_basics.md": "Python 是解释型语言，支持面向对象编程。",
            "fastapi_intro.md": "FastAPI 是高性能的 Python Web 框架，基于 Starlette。",
            "rag_guide.md": "RAG 通过检索外部知识来增强 LLM 的回答能力。",
        }
        
        documents = []
        for filename, content in mock_files.items():
            doc = Document(
                text=content,
                metadata={"filename": filename, "source_dir": self.input_dir}
            )
            documents.append(doc)
        
        return documents


reader = SimpleDirectoryReader(input_dir="./docs")
documents = reader.load_data()
print(f"加载了 {len(documents)} 个文档:")
for doc in documents:
    print(f"  - {doc.metadata.get('filename')}: {doc.text[:40]}...")

# --- 实际用法（注释）---
print("""
实际使用:
```python
from llama_index.core import SimpleDirectoryReader

# 加载目录下所有支持的文件
documents = SimpleDirectoryReader("./data").load_data()

# 指定文件
documents = SimpleDirectoryReader(
    input_files=["./doc1.pdf", "./doc2.md"]
).load_data()

# 从 LlamaHub 安装连接器
# pip install llama-index-readers-web
from llama_index.readers.web import SimpleWebPageReader
docs = SimpleWebPageReader().load_data(["https://example.com"])
```
""")


# ============================================================
# 4. Index 类型详解
# ============================================================

print("\n" + "=" * 60)
print("4. Index 类型 —— 不同的数据组织方式")
print("=" * 60)

print("""
LlamaIndex 提供多种 Index 类型，适合不同场景：

  ┌─────────────────────────────────────────────────────┐
  │  Index 类型          │ 原理           │ 适用场景     │
  │  ───────────────────┼───────────────┼────────────  │
  │  VectorStoreIndex   │ 向量相似度检索  │ 通用 RAG     │
  │  SummaryIndex       │ 遍历所有节点    │ 总结任务     │
  │  TreeIndex          │ 树形层次结构    │ 层次化文档   │
  │  KeywordTableIndex  │ 关键词匹配      │ 精确查找     │
  │  KnowledgeGraphIndex│ 知识图谱        │ 关系推理     │
  │                                                     │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  最常用: VectorStoreIndex（90% 的场景）              │
  │                                                     │
  │  VectorStoreIndex 流程:                             │
  │    Documents → Nodes → Embedding → Vector Store     │
  │                                                     │
  │  查询时:                                            │
  │    Question → Embedding → 相似度搜索 → Top-K Nodes  │
  │    → 拼接 Prompt → LLM → 回答                      │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")

# --- 模拟 VectorStoreIndex ---
import math


class MockEmbedding:
    """模拟 Embedding 模型"""
    
    def get_embedding(self, text: str) -> list[float]:
        """简单的模拟 embedding（基于字符特征）"""
        # 实际中用 OpenAI/HuggingFace embedding
        features = [0.0] * 8
        keywords = ["python", "web", "api", "数据", "框架", "学习", "检索", "模型"]
        for i, kw in enumerate(keywords):
            if kw in text.lower():
                features[i] = 1.0
        # 归一化
        norm = math.sqrt(sum(f*f for f in features)) or 1.0
        return [f/norm for f in features]


class VectorStoreIndex:
    """模拟 LlamaIndex VectorStoreIndex"""
    
    def __init__(self, nodes: list[Node], embed_model=None):
        self.nodes = nodes
        self.embed_model = embed_model or MockEmbedding()
        
        # 构建索引：为每个 node 生成 embedding
        print(f"  构建索引: 为 {len(nodes)} 个节点生成 embedding...")
        for node in self.nodes:
            node.embedding = self.embed_model.get_embedding(node.text)
    
    def as_query_engine(self, similarity_top_k: int = 2):
        """创建查询引擎"""
        return QueryEngine(self, similarity_top_k=similarity_top_k)
    
    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[Node, float]]:
        """检索最相关的节点"""
        query_embedding = self.embed_model.get_embedding(query)
        
        # 计算相似度
        scored_nodes = []
        for node in self.nodes:
            score = self._cosine_similarity(query_embedding, node.embedding)
            scored_nodes.append((node, score))
        
        # 排序返回 top_k
        scored_nodes.sort(key=lambda x: x[1], reverse=True)
        return scored_nodes[:top_k]
    
    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x*y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x*x for x in a))
        norm_b = math.sqrt(sum(x*x for x in b))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# 构建索引
print("--- 构建 VectorStoreIndex ---")

knowledge_nodes = [
    Node("Python 是一种解释型编程语言，支持面向对象编程", "doc1", {"topic": "python"}),
    Node("FastAPI 是高性能的 Python Web 框架，基于 Starlette 和 Pydantic", "doc2", {"topic": "web"}),
    Node("RAG 通过检索外部知识来增强 LLM 的回答能力", "doc3", {"topic": "rag"}),
    Node("向量数据库用于存储和检索 embedding 向量", "doc4", {"topic": "vector"}),
    Node("LangChain 是一个通用的 LLM 应用开发框架", "doc5", {"topic": "framework"}),
]

index = VectorStoreIndex(knowledge_nodes)


# ============================================================
# 5. Query Engine —— 查询引擎
# ============================================================

print("\n" + "=" * 60)
print("5. Query Engine —— 查询引擎")
print("=" * 60)

print("""
Query Engine 是 LlamaIndex 的核心接口：
  接收问题 → 检索相关节点 → 生成回答

  ┌─────────────────────────────────────────────────────┐
  │           Query Engine 内部流程                      │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  query("Python 是什么？")                            │
  │    │                                                │
  │    ▼                                                │
  │  Retriever（检索器）                                 │
  │    → 从 Index 中找到相关 Nodes                      │
  │    │                                                │
  │    ▼                                                │
  │  Response Synthesizer（响应合成器）                   │
  │    → 把 Nodes + Question 拼成 Prompt                │
  │    → 调用 LLM 生成回答                              │
  │    │                                                │
  │    ▼                                                │
  │  Response（响应）                                    │
  │    → 包含回答文本 + 来源节点                         │
  │                                                     │
  └─────────────────────────────────────────────────────┘

对比 LangChain:
  LlamaIndex: index.as_query_engine().query("问题")
  LangChain:  (retriever | prompt | llm | parser).invoke({"question": "问题"})
  
  LlamaIndex 更简洁，LangChain 更灵活。
""")


class QueryEngine:
    """模拟 LlamaIndex Query Engine"""
    
    def __init__(self, index: VectorStoreIndex, similarity_top_k: int = 2):
        self.index = index
        self.similarity_top_k = similarity_top_k
    
    def query(self, question: str) -> dict:
        """执行查询"""
        # Step 1: 检索
        retrieved = self.index.retrieve(question, top_k=self.similarity_top_k)
        
        # Step 2: 构建上下文
        context_parts = []
        source_nodes = []
        for node, score in retrieved:
            context_parts.append(node.text)
            source_nodes.append({"text": node.text[:50], "score": round(score, 3)})
        
        context = "\n".join(context_parts)
        
        # Step 3: 生成回答（模拟 LLM）
        answer = f"根据检索到的信息：{context_parts[0]}"
        
        return {
            "answer": answer,
            "source_nodes": source_nodes,
            "context": context,
        }


# 使用 Query Engine
print("--- 使用 Query Engine ---")

query_engine = index.as_query_engine(similarity_top_k=2)

questions = [
    "Python 是什么？",
    "什么是 RAG？",
    "Web 开发用什么框架？",
]

for q in questions:
    result = query_engine.query(q)
    print(f"\n  问题: {q}")
    print(f"  回答: {result['answer']}")
    print(f"  来源: {result['source_nodes']}")


# ============================================================
# 6. 实战：构建知识库问答系统
# ============================================================

print("\n" + "=" * 60)
print("6. 实战：构建知识库问答系统")
print("=" * 60)

print("""
用 LlamaIndex 构建一个完整的知识库问答系统。
展示从数据加载到查询的完整流程。
""")


class KnowledgeBase:
    """基于 LlamaIndex 思想的知识库系统"""
    
    def __init__(self):
        self.documents = []
        self.nodes = []
        self.index = None
    
    def add_documents(self, docs: list[dict]):
        """添加文档"""
        for doc_data in docs:
            doc = Document(
                text=doc_data["content"],
                metadata=doc_data.get("metadata", {})
            )
            self.documents.append(doc)
            
            # 简单分块（按句号分割）
            sentences = doc.text.split("。")
            for i, sent in enumerate(sentences):
                if sent.strip():
                    node = Node(
                        text=sent.strip() + "。",
                        doc_id=doc.doc_id,
                        metadata={**doc.metadata, "chunk_index": i}
                    )
                    self.nodes.append(node)
    
    def build_index(self):
        """构建索引"""
        print(f"  文档数: {len(self.documents)}")
        print(f"  节点数: {len(self.nodes)}")
        self.index = VectorStoreIndex(self.nodes)
    
    def query(self, question: str, top_k: int = 3) -> dict:
        """查询"""
        if not self.index:
            raise ValueError("请先调用 build_index()")
        
        engine = self.index.as_query_engine(similarity_top_k=top_k)
        return engine.query(question)


# 构建知识库
print("--- 构建知识库 ---")

kb = KnowledgeBase()
kb.add_documents([
    {
        "content": "Python 是一种高级编程语言。它支持多种编程范式。Python 的设计哲学强调代码可读性。",
        "metadata": {"source": "python_guide.md", "category": "language"}
    },
    {
        "content": "FastAPI 是现代的 Python Web 框架。它基于 Starlette 提供高性能。FastAPI 自动生成 API 文档。",
        "metadata": {"source": "fastapi_guide.md", "category": "web"}
    },
    {
        "content": "RAG 是检索增强生成技术。它结合了信息检索和文本生成。RAG 可以减少 LLM 的幻觉问题。",
        "metadata": {"source": "rag_guide.md", "category": "ai"}
    },
])

kb.build_index()

# 查询
print("\n--- 查询知识库 ---")
result = kb.query("什么是 RAG 技术？")
print(f"  问题: 什么是 RAG 技术？")
print(f"  回答: {result['answer']}")

# --- 实际 LlamaIndex 代码（注释）---
print("""
实际 LlamaIndex 代码（5 行搞定 RAG）:

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

# 1. 加载文档
documents = SimpleDirectoryReader("./data").load_data()

# 2. 构建索引（自动分块 + embedding + 存储）
index = VectorStoreIndex.from_documents(documents)

# 3. 查询
query_engine = index.as_query_engine()
response = query_engine.query("什么是 RAG？")
print(response)
```

对比 LangChain 实现同样功能需要 20+ 行代码。
这就是 LlamaIndex 在 RAG 场景的优势：开箱即用。
""")


# ============================================================
# 7. 总结
# ============================================================

print("\n" + "=" * 60)
print("7. 总结")
print("=" * 60)

print("""
今天学了 LlamaIndex 的核心概念：

  概念              │ 作用                │ 对应 LangChain
  ─────────────────┼────────────────────┼──────────────────
  Document         │ 原始数据容器        │ Document
  Node             │ 分块后的单元        │ Document (chunk)
  Index            │ 数据组织结构        │ VectorStore
  Query Engine     │ 检索 + 生成         │ Chain (RAG)
  Data Connector   │ 数据加载            │ DocumentLoader

选择建议：
  ┌─────────────────────────────────────────────────────┐
  │  场景                    │ 推荐                      │
  │  ───────────────────────┼────────────────────────── │
  │  快速搭建文档问答        │ LlamaIndex ✅             │
  │  复杂 Agent 系统         │ LangChain ✅              │
  │  需要精细控制检索        │ LlamaIndex ✅             │
  │  需要复杂 Chain 编排     │ LangChain ✅              │
  │  两者都需要              │ 混合使用 ✅               │
  └─────────────────────────────────────────────────────┘

关键理解：
  1. LlamaIndex 5 行代码就能搭建 RAG
  2. 核心是 Index 抽象 —— 不同索引适合不同场景
  3. Query Engine 封装了检索 + 生成的完整流程
  4. 和 LangChain 不是竞争关系，是互补

Phase 1 回顾：
  - Day 5 RAG 基础 → 今天用框架实现
  - Day 6 向量检索 → 今天的 VectorStoreIndex

下一个文件: Day 8 多 Agent 协作模式
""")
