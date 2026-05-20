# Day 7 LlamaIndex 速查表

## 安装

```bash
# 核心
pip install llama-index

# LLM Provider
pip install llama-index-llms-openai
pip install llama-index-llms-ollama

# Embedding
pip install llama-index-embeddings-openai
pip install llama-index-embeddings-huggingface

# Vector Store
pip install llama-index-vector-stores-chroma
pip install llama-index-vector-stores-pgvector
```

## 5 行代码搭建 RAG

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()
response = query_engine.query("你的问题")
print(response)
```

## 核心概念

```
Document → Node → Index → Query Engine → Response
(原始数据)  (分块)  (索引)   (查询引擎)    (回答)
```

## 数据加载

```python
from llama_index.core import SimpleDirectoryReader

# 加载目录
docs = SimpleDirectoryReader("./data").load_data()

# 指定文件
docs = SimpleDirectoryReader(input_files=["a.pdf", "b.md"]).load_data()

# 递归加载
docs = SimpleDirectoryReader("./data", recursive=True).load_data()

# 过滤文件类型
docs = SimpleDirectoryReader(
    "./data", 
    required_exts=[".md", ".txt"]
).load_data()
```

## LLM 配置

```python
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# 全局设置
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.chunk_size = 512
Settings.chunk_overlap = 50
```

## Index 类型

| Index 类型 | 原理 | 适用场景 |
|-----------|------|---------|
| VectorStoreIndex | 向量相似度 | 通用 RAG（最常用）|
| SummaryIndex | 遍历所有节点 | 文档总结 |
| TreeIndex | 树形层次 | 层次化文档 |
| KeywordTableIndex | 关键词匹配 | 精确查找 |
| KnowledgeGraphIndex | 知识图谱 | 关系推理 |

```python
from llama_index.core import (
    VectorStoreIndex,
    SummaryIndex,
    TreeIndex,
    KeywordTableIndex,
)

# 向量索引（最常用）
index = VectorStoreIndex.from_documents(documents)

# 摘要索引
index = SummaryIndex.from_documents(documents)

# 关键词索引
index = KeywordTableIndex.from_documents(documents)
```

## Query Engine

```python
# 基本查询
query_engine = index.as_query_engine()
response = query_engine.query("问题")

# 自定义参数
query_engine = index.as_query_engine(
    similarity_top_k=5,          # 检索数量
    response_mode="compact",     # 响应模式
    streaming=True,              # 流式输出
)

# 响应模式
# "refine"   - 逐个节点精炼答案（质量高，慢）
# "compact"  - 合并节点后一次生成（平衡）
# "tree_summarize" - 树形总结（适合长文档）
# "simple_summarize" - 简单拼接总结
# "no_text"  - 只返回检索节点，不生成
```

## Retriever（检索器）

```python
# 从 Index 获取 Retriever
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve("查询")

# 自定义 Retriever
from llama_index.core.retrievers import VectorIndexRetriever

retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=10,
)
```

## 持久化存储

```python
# 保存到磁盘
index.storage_context.persist(persist_dir="./storage")

# 从磁盘加载
from llama_index.core import StorageContext, load_index_from_storage

storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)
```

## 使用外部向量数据库

```python
# ChromaDB
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("my_collection")
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
    documents, storage_context=storage_context
)
```

## 自定义 Prompt

```python
from llama_index.core import PromptTemplate

# 自定义 QA Prompt
qa_prompt = PromptTemplate(
    "根据以下信息回答问题。\n"
    "信息: {context_str}\n"
    "问题: {query_str}\n"
    "回答: "
)

query_engine = index.as_query_engine(
    text_qa_template=qa_prompt
)
```

## Chat Engine（对话引擎）

```python
# 带记忆的对话
chat_engine = index.as_chat_engine(
    chat_mode="condense_question",  # 压缩历史为独立问题
    verbose=True,
)

response = chat_engine.chat("Python 是什么？")
response = chat_engine.chat("它有什么特点？")  # 能理解"它"指 Python
chat_engine.reset()  # 重置对话
```

## LlamaIndex vs LangChain 对照

| 功能 | LlamaIndex | LangChain |
|------|-----------|-----------|
| 文档加载 | `SimpleDirectoryReader` | `DocumentLoader` |
| 分块 | 自动（Settings.chunk_size）| `TextSplitter` |
| 索引 | `VectorStoreIndex` | `VectorStore` |
| 检索 | `index.as_retriever()` | `vectorstore.as_retriever()` |
| RAG | `index.as_query_engine()` | `Chain (prompt\|llm\|parser)` |
| 对话 | `index.as_chat_engine()` | `RunnableWithMessageHistory` |
| Agent | `ReActAgent` | `create_react_agent` |

## 选择建议

```
纯 RAG / 文档问答 → LlamaIndex（更简洁）
复杂 Agent 系统   → LangChain（更灵活）
需要精细控制检索  → LlamaIndex（抽象更好）
需要复杂编排     → LangChain（LCEL 更强）
快速原型         → LlamaIndex（代码更少）
生产部署         → 都可以，看团队熟悉度
```
