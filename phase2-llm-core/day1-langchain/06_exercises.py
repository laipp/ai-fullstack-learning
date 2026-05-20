"""
Phase 2 - Day 1: 练习 —— 用 LangChain 重写 Phase 1 的 RAG

目标：把 Phase 1 Day 6 的知识库问答系统用 LangChain 重写。
通过对比，体会框架的价值和代价。

练习 1: 用 LangChain 的 Document + TextSplitter 替换手写分块
练习 2: 用 LCEL 构建 RAG Chain
练习 3: 添加会话记忆
练习 4: 实现多模型切换
练习 5: 构建一个带路由的问答系统

每道题都有提示和参考答案框架，自己先试，卡住了再看。
"""

# ============================================================
# 练习 1: 文档加载 + 分块
# ============================================================

print("=" * 60)
print("练习 1: 用 LangChain 重写文档处理")
print("=" * 60)

print("""
任务：
  1. 创建几个测试文档（Document 对象）
  2. 用 RecursiveCharacterTextSplitter 分块
  3. 给每个 chunk 添加元数据（来源、索引）
  4. 打印分块结果

对比 Phase 1 你手写的 TextSplitter，看看有什么不同。
""")

# --- 你的代码 ---
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 测试文档
test_docs = [
    Document(
        page_content="""Python 是一门高级编程语言，由 Guido van Rossum 创建。
它的设计哲学强调代码可读性，使用缩进来定义代码块。
Python 支持多种编程范式：面向对象、函数式、过程式。
标准库非常丰富，被称为"自带电池"的语言。""",
        metadata={"source": "python_intro.md", "topic": "python"},
    ),
    Document(
        page_content="""FastAPI 是一个现代的 Python Web 框架。
它基于 Starlette（异步）和 Pydantic（数据验证）。
特点：自动生成 API 文档、类型提示、高性能。
适合构建 RESTful API 和微服务。""",
        metadata={"source": "fastapi_intro.md", "topic": "web"},
    ),
]

# TODO: 用 RecursiveCharacterTextSplitter 分块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)

chunks = splitter.split_documents(test_docs)

print(f"原始文档: {len(test_docs)} 个")
print(f"分块后: {len(chunks)} 个 chunks")
print()
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(f"  来源: {chunk.metadata['source']}")
    print(f"  内容: {chunk.page_content[:60]}...")
    print()


# ============================================================
# 练习 2: 用 LCEL 构建 RAG Chain
# ============================================================

print("=" * 60)
print("练习 2: LCEL 版 RAG Chain")
print("=" * 60)

print("""
任务：
  1. 实现一个简单的向量检索函数（用 TF-IDF 模拟）
  2. 用 LCEL 构建: 检索 → Prompt → LLM → 解析
  3. 测试问答效果

提示：
  - 用 RunnablePassthrough.assign() 添加 context
  - 用 RunnableLambda 包装检索函数
""")

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_community.chat_models.fake import FakeListChatModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# --- 简单向量检索 ---
class SimpleRetriever:
    """用 TF-IDF 模拟向量检索"""
    
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.vectorizer = TfidfVectorizer()
        texts = [doc.page_content for doc in documents]
        self.vectors = self.vectorizer.fit_transform(texts)
    
    def search(self, query: str, top_k: int = 2) -> list[Document]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.vectors)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.documents[i] for i in top_indices if scores[i] > 0]


# 初始化检索器
retriever = SimpleRetriever(chunks)

# TODO: 构建 RAG Chain
rag_llm = FakeListChatModel(responses=[
    "根据参考资料，Python 是一门高级编程语言，由 Guido van Rossum 创建。它强调代码可读性，支持面向对象、函数式等多种编程范式。",
    "FastAPI 是一个现代的 Python Web 框架，基于 Starlette 和 Pydantic，特点是自动生成 API 文档和高性能。",
])


def retrieve(input_dict: dict) -> str:
    """检索并格式化上下文"""
    docs = retriever.search(input_dict["question"], top_k=3)
    return "\n---\n".join([
        f"[{d.metadata['source']}] {d.page_content}" 
        for d in docs
    ])


rag_chain = (
    RunnablePassthrough.assign(context=RunnableLambda(retrieve))
    | ChatPromptTemplate.from_messages([
        ("system", 
         "根据以下参考资料回答问题。如果资料中没有答案，说'我不确定'。\n\n"
         "参考资料：\n{context}"),
        ("human", "{question}"),
    ])
    | rag_llm
    | StrOutputParser()
)

# 测试
print("问题: Python 是什么？")
answer = rag_chain.invoke({"question": "Python 是什么？"})
print(f"回答: {answer}\n")

print("问题: FastAPI 有什么特点？")
answer = rag_chain.invoke({"question": "FastAPI 有什么特点？"})
print(f"回答: {answer}\n")


# ============================================================
# 练习 3: 添加会话记忆
# ============================================================

print("=" * 60)
print("练习 3: 给 RAG Chain 添加会话记忆")
print("=" * 60)

print("""
任务：
  1. 用 RunnableWithMessageHistory 包装 RAG Chain
  2. 实现多轮对话（记住之前的问题和回答）
  3. 用 session_id 隔离不同用户

提示：
  - 在 Prompt 里加 MessagesPlaceholder("history")
  - 定义 get_session_history 函数
""")

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import MessagesPlaceholder

# 会话存储
store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# 带历史的 Prompt
history_prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "你是知识库问答助手。根据参考资料和对话历史回答问题。\n\n"
     "参考资料：\n{context}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

# 带历史的 LLM
history_llm = FakeListChatModel(responses=[
    "Python 是一门高级编程语言。",
    "你之前问了关于 Python 的问题，它是由 Guido van Rossum 创建的。",
])

# 基础 chain（不含历史管理）
base_chain = (
    RunnablePassthrough.assign(context=RunnableLambda(retrieve))
    | history_prompt
    | history_llm
)

# 包装成带历史的 chain
chain_with_memory = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)

# 测试多轮对话
config = {"configurable": {"session_id": "test_user"}}

print("第1轮:")
r1 = chain_with_memory.invoke({"question": "Python 是什么？"}, config=config)
print(f"  回答: {r1.content}")

print("\n第2轮:")
r2 = chain_with_memory.invoke({"question": "它是谁创建的？"}, config=config)
print(f"  回答: {r2.content}")

print(f"\n历史消息数: {len(store['test_user'].messages)}")


# ============================================================
# 练习 4: 多模型切换
# ============================================================

print("\n" + "=" * 60)
print("练习 4: 实现多模型切换")
print("=" * 60)

print("""
任务：
  实现一个工厂函数，根据配置创建不同的 LLM Chain。
  
  支持：
    - mock: 用 FakeListChatModel（开发测试）
    - openai: 用 ChatOpenAI
    - deepseek: 用 ChatOpenAI + DeepSeek base_url
    - ollama: 用 ChatOllama

提示：
  - 用环境变量或参数控制
  - Chain 的其他部分不变，只换 LLM
""")

import os


def create_llm(provider: str = "mock", **kwargs):
    """
    LLM 工厂函数
    
    用法：
      llm = create_llm("mock")
      llm = create_llm("openai", model="gpt-4o-mini")
      llm = create_llm("deepseek", api_key="sk-xxx")
      llm = create_llm("ollama", model="llama3")
    """
    if provider == "mock":
        return FakeListChatModel(
            responses=kwargs.get("responses", ["这是 Mock 回复。"])
        )
    
    elif provider == "openai":
        # from langchain_openai import ChatOpenAI
        # return ChatOpenAI(
        #     model=kwargs.get("model", "gpt-4o-mini"),
        #     temperature=kwargs.get("temperature", 0.7),
        # )
        print("  [INFO] OpenAI 需要 API Key，使用 mock 替代")
        return FakeListChatModel(responses=["[OpenAI] Mock 回复"])
    
    elif provider == "deepseek":
        # from langchain_openai import ChatOpenAI
        # return ChatOpenAI(
        #     model=kwargs.get("model", "deepseek-chat"),
        #     base_url="https://api.deepseek.com/v1",
        #     api_key=kwargs.get("api_key", os.getenv("DEEPSEEK_API_KEY")),
        # )
        print("  [INFO] DeepSeek 需要 API Key，使用 mock 替代")
        return FakeListChatModel(responses=["[DeepSeek] Mock 回复"])
    
    elif provider == "ollama":
        # from langchain_community.chat_models import ChatOllama
        # return ChatOllama(
        #     model=kwargs.get("model", "llama3"),
        #     base_url=kwargs.get("base_url", "http://localhost:11434"),
        # )
        print("  [INFO] Ollama 需要本地服务，使用 mock 替代")
        return FakeListChatModel(responses=["[Ollama] Mock 回复"])
    
    else:
        raise ValueError(f"不支持的 provider: {provider}")


# 测试
for provider in ["mock", "openai", "deepseek", "ollama"]:
    llm = create_llm(provider)
    # 所有 LLM 都用同一个 Chain
    chain = (
        ChatPromptTemplate.from_messages([("human", "{q}")])
        | llm
        | StrOutputParser()
    )
    result = chain.invoke({"q": "你好"})
    print(f"  {provider}: {result}")


# ============================================================
# 练习 5: 带路由的问答系统
# ============================================================

print("\n" + "=" * 60)
print("练习 5: 意图路由 + 多链处理")
print("=" * 60)

print("""
任务：
  构建一个问答系统，根据问题类型路由到不同的处理链：
  
  - 技术问题 → RAG Chain（检索知识库）
  - 闲聊 → 直接回答（不检索）
  - 代码问题 → 代码生成 Chain（特殊 Prompt）

提示：
  - 用关键词或 LLM 做意图识别
  - 用 RunnableBranch 做路由
""")

from langchain_core.runnables import RunnableBranch


def classify_intent(input_dict: dict) -> str:
    """简单的意图分类（实际项目中可以用 LLM）"""
    question = input_dict["question"].lower()
    
    code_keywords = ["代码", "实现", "写一个", "函数", "class", "def", "code"]
    tech_keywords = ["什么是", "如何", "原理", "区别", "对比", "为什么"]
    
    if any(kw in question for kw in code_keywords):
        return "code"
    elif any(kw in question for kw in tech_keywords):
        return "tech"
    else:
        return "chat"


# 不同意图的处理链
chat_llm = FakeListChatModel(responses=["你好！有什么可以帮你的吗？"])
tech_llm = FakeListChatModel(responses=["根据知识库，这个技术的核心原理是..."])
code_llm = FakeListChatModel(responses=["```python\ndef hello():\n    print('Hello!')\n```"])

chat_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "你是一个友好的助手，轻松地聊天。"),
        ("human", "{question}"),
    ])
    | chat_llm | StrOutputParser()
)

tech_chain = (
    RunnablePassthrough.assign(context=RunnableLambda(retrieve))
    | ChatPromptTemplate.from_messages([
        ("system", "根据参考资料回答技术问题。\n\n参考：{context}"),
        ("human", "{question}"),
    ])
    | tech_llm | StrOutputParser()
)

code_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "你是代码生成专家。用 Python 实现用户的需求，包含类型提示和文档。"),
        ("human", "{question}"),
    ])
    | code_llm | StrOutputParser()
)

# 路由 Chain
router_chain = RunnableBranch(
    (lambda x: classify_intent(x) == "code", code_chain),
    (lambda x: classify_intent(x) == "tech", tech_chain),
    chat_chain,  # 默认
)

# 测试
test_questions = [
    "你好呀",
    "什么是 RAG？",
    "写一个排序函数",
]

for q in test_questions:
    intent = classify_intent({"question": q})
    result = router_chain.invoke({"question": q})
    print(f"  [{intent:>4}] {q}")
    print(f"        → {result[:50]}...")
    print()


# ============================================================
# 总结
# ============================================================

print("=" * 60)
print("Day 1 练习总结")
print("=" * 60)

print("""
对比 Phase 1 手写版 vs Phase 2 LangChain 版：

  功能          │ 手写版（Phase 1）      │ LangChain 版
  ─────────────┼──────────────────────┼─────────────────
  文档分块      │ 自己写循环切          │ TextSplitter
  向量检索      │ sklearn TF-IDF       │ 同（或接 ChromaDB）
  Prompt 管理   │ f-string             │ ChatPromptTemplate
  LLM 调用      │ httpx + 手动解析     │ ChatModel.invoke()
  流程编排      │ 函数调用             │ LCEL (|)
  会话记忆      │ 手动管理 list        │ RunnableWithMessageHistory
  多模型切换    │ if/else + 工厂       │ 换一行初始化
  条件路由      │ if/else              │ RunnableBranch

结论：
  ✅ LangChain 减少了大量样板代码
  ✅ 统一接口让切换组件很容易
  ✅ LCEL 让流程编排更清晰
  ⚠️ 但要理解底层原理（Phase 1 的价值）
  ⚠️ 框架有学习成本，简单场景可能过度设计

明天 Day 2 我们深入 RAG 的高级技巧：
  - 语义分块
  - 混合检索（向量 + BM25）
  - 查询改写
  - Reranker 重排序
""")
