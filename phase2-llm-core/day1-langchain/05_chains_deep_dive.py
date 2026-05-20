"""
Phase 2 - Day 1: LCEL 深入 —— LangChain Expression Language

LCEL 是 LangChain 的核心编排语言。
用 | 管道符把组件串起来，就像 Unix 管道。

为什么要学 LCEL？
  - 它是 LangChain 的标准写法（旧的 LLMChain 已废弃）
  - 自动支持 async、streaming、batch
  - 可以做并行、条件分支、错误处理
  - 和 LangSmith 追踪无缝集成

本文件内容：
  1. Runnable 接口 —— 一切的基础
  2. 管道组合（|）
  3. RunnablePassthrough —— 透传数据
  4. RunnableParallel —— 并行执行
  5. RunnableBranch —— 条件分支
  6. RunnableLambda —— 自定义逻辑
  7. 实战：构建一个完整的 RAG Chain

运行方式: python 05_chains_deep_dive.py
"""

# ============================================================
# 1. Runnable 接口 —— 一切的基础
# ============================================================

print("=" * 60)
print("1. Runnable 接口")
print("=" * 60)

print("""
LangChain 里所有组件都实现 Runnable 接口：

  class Runnable:
      def invoke(input)          # 同步调用
      def ainvoke(input)         # 异步调用
      def stream(input)          # 流式输出
      def astream(input)         # 异步流式
      def batch(inputs)          # 批量调用
      def abatch(inputs)         # 异步批量

这意味着：
  - PromptTemplate 是 Runnable
  - ChatModel 是 Runnable
  - OutputParser 是 Runnable
  - Chain（多个 Runnable 组合）也是 Runnable

Runnable 可以用 | 连接，形成新的 Runnable。
就像乐高积木，任意组合。
""")

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.chat_models.fake import FakeListChatModel


# ============================================================
# 2. 管道组合（|）
# ============================================================

print("=" * 60)
print("2. 管道组合 —— 用 | 串联组件")
print("=" * 60)

print("""
  prompt | llm | parser
  
  等价于：
  def chain(input):
      messages = prompt.invoke(input)
      response = llm.invoke(messages)
      result = parser.invoke(response)
      return result

数据流向：
  input_dict → prompt → messages → llm → AIMessage → parser → str
""")

# 创建组件
llm = FakeListChatModel(responses=[
    "Python 是一门优雅的编程语言，特别适合 AI 开发和数据科学。",
    "LangChain 是构建 LLM 应用的框架，核心是 Chain 和 Agent。",
    '{"topic": "Python", "summary": "优雅的编程语言", "keywords": ["AI", "数据科学"]}',
    "根据文档，RAG 的核心步骤是：检索、增强、生成。",
    "这是一个简单问题的回答。",
    "这是一个复杂问题的详细回答，需要更多上下文。",
])

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个技术专家，用简洁的中文回答。"),
    ("human", "{question}"),
])

parser = StrOutputParser()

# 最简单的 Chain
chain = prompt | llm | parser

result = chain.invoke({"question": "什么是 Python？"})
print(f"基本 Chain 结果: {result}")

# --- batch: 批量调用 ---
print("\n--- batch 批量调用 ---")
results = chain.batch([
    {"question": "什么是 Python？"},
    {"question": "什么是 LangChain？"},
])
for r in results:
    print(f"  {r[:40]}...")


# ============================================================
# 3. RunnablePassthrough —— 透传数据
# ============================================================

print("\n" + "=" * 60)
print("3. RunnablePassthrough —— 透传 + 增强数据")
print("=" * 60)

print("""
RunnablePassthrough 的作用：把输入原样传递到下一步。
常用于：在 Chain 中保留原始输入，同时添加新的字段。

  input: {"question": "xxx"}
    ↓ RunnablePassthrough.assign(context=retrieve_fn)
  output: {"question": "xxx", "context": "检索到的文档"}
""")

# 模拟检索函数
def fake_retrieve(input_dict):
    """模拟从向量数据库检索"""
    question = input_dict["question"] if isinstance(input_dict, dict) else input_dict
    return f"[检索结果] 关于'{question}'的相关文档内容..."


# 使用 assign 添加字段
chain_with_context = (
    RunnablePassthrough.assign(
        context=RunnableLambda(lambda x: fake_retrieve(x["question"]))
    )
)

result = chain_with_context.invoke({"question": "什么是 RAG？"})
print(f"透传 + 增强:")
print(f"  question: {result['question']}")
print(f"  context: {result['context']}")

# --- 完整的 RAG Chain ---
print("\n--- 用 Passthrough 构建 RAG Chain ---")

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "根据以下上下文回答问题。\n\n上下文：{context}"),
    ("human", "{question}"),
])

rag_chain = (
    RunnablePassthrough.assign(
        context=RunnableLambda(lambda x: fake_retrieve(x["question"]))
    )
    | rag_prompt
    | llm
    | parser
)

result = rag_chain.invoke({"question": "RAG 的核心步骤是什么？"})
print(f"RAG Chain 结果: {result}")


# ============================================================
# 4. RunnableParallel —— 并行执行
# ============================================================

print("\n" + "=" * 60)
print("4. RunnableParallel —— 同时做多件事")
print("=" * 60)

print("""
RunnableParallel 让多个 Runnable 并行执行，结果合并成 dict。

  场景：
    - 同时检索多个数据源
    - 同时生成摘要和关键词
    - 同时调用多个 LLM 对比结果
""")

# 模拟多个处理函数
def get_keywords(input_dict):
    return ["Python", "AI", "LangChain"]

def get_summary(input_dict):
    return "这是一个关于 Python 和 AI 的问题"

def get_difficulty(input_dict):
    question = input_dict.get("question", "")
    return "简单" if len(question) < 20 else "复杂"


# 并行执行
parallel_chain = RunnableParallel(
    keywords=RunnableLambda(get_keywords),
    summary=RunnableLambda(get_summary),
    difficulty=RunnableLambda(get_difficulty),
    original=RunnablePassthrough(),  # 保留原始输入
)

result = parallel_chain.invoke({"question": "什么是 Python？"})
print(f"并行执行结果:")
for key, value in result.items():
    print(f"  {key}: {value}")

# --- 实用场景：多源检索 ---
print("\n--- 实用场景：多源检索 ---")

def search_faq(query):
    return [{"q": "什么是 RAG？", "a": "RAG 是检索增强生成..."}]

def search_docs(query):
    return [{"title": "RAG 教程", "content": "RAG 的核心步骤..."}]

def search_history(query):
    return [{"session": "abc", "answer": "之前回答过类似问题..."}]


multi_search = RunnableParallel(
    faq=RunnableLambda(lambda x: search_faq(x["question"])),
    docs=RunnableLambda(lambda x: search_docs(x["question"])),
    history=RunnableLambda(lambda x: search_history(x["question"])),
)

results = multi_search.invoke({"question": "什么是 RAG？"})
print(f"多源检索结果:")
print(f"  FAQ: {len(results['faq'])} 条")
print(f"  文档: {len(results['docs'])} 条")
print(f"  历史: {len(results['history'])} 条")


# ============================================================
# 5. RunnableBranch —— 条件分支
# ============================================================

print("\n" + "=" * 60)
print("5. RunnableBranch —— 条件路由")
print("=" * 60)

print("""
根据输入条件，走不同的处理分支。

  场景：
    - 简单问题直接回答，复杂问题走 RAG
    - 不同语言走不同的翻译链
    - 不同意图走不同的处理逻辑
""")

# 定义不同的处理链
simple_llm = FakeListChatModel(responses=["这是一个简单问题的直接回答。"])
complex_llm = FakeListChatModel(responses=["这是一个复杂问题，需要检索文档后回答..."])

simple_chain = (
    ChatPromptTemplate.from_messages([("human", "{question}")])
    | simple_llm
    | StrOutputParser()
)

complex_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "你需要详细回答这个复杂问题。上下文：{context}"),
        ("human", "{question}"),
    ])
    | complex_llm
    | StrOutputParser()
)


def is_simple_question(input_dict):
    """判断是否是简单问题"""
    question = input_dict.get("question", "")
    # 简单规则：短问题 = 简单问题
    return len(question) < 15


# 条件分支
branch_chain = RunnableBranch(
    # (条件函数, 对应的 chain)
    (is_simple_question, simple_chain),
    # 默认分支（最后一个参数）
    RunnableLambda(lambda x: {**x, "context": fake_retrieve(x["question"])}) | complex_chain,
)

# 测试
print("简单问题:")
result1 = branch_chain.invoke({"question": "你好"})
print(f"  结果: {result1}")

print("\n复杂问题:")
result2 = branch_chain.invoke({"question": "请详细解释 RAG 的工作原理和最佳实践"})
print(f"  结果: {result2}")


# ============================================================
# 6. RunnableLambda —— 自定义逻辑
# ============================================================

print("\n" + "=" * 60)
print("6. RunnableLambda —— 在 Chain 中插入自定义逻辑")
print("=" * 60)

print("""
RunnableLambda 把普通函数变成 Runnable，可以插入 Chain 的任何位置。

  用途：
    - 数据转换
    - 日志记录
    - 输入验证
    - 后处理
""")


# --- 数据转换 ---
def preprocess(input_dict):
    """预处理：清洗输入"""
    question = input_dict["question"].strip()
    # 去除多余空格
    question = " ".join(question.split())
    return {**input_dict, "question": question}


def postprocess(output: str):
    """后处理：格式化输出"""
    # 去除首尾空白，确保以句号结尾
    output = output.strip()
    if not output.endswith(("。", ".", "！", "!", "？", "?")):
        output += "。"
    return output


def log_step(data):
    """日志：记录中间数据"""
    print(f"  [LOG] 数据流经: {type(data).__name__}, 内容预览: {str(data)[:50]}")
    return data


# 带日志的 Chain
logged_chain = (
    RunnableLambda(preprocess)
    | RunnableLambda(log_step)
    | prompt
    | RunnableLambda(log_step)
    | llm
    | parser
    | RunnableLambda(postprocess)
)

print("带日志的 Chain 执行:")
result = logged_chain.invoke({"question": "  什么是   LangChain  "})
print(f"最终结果: {result}")


# --- 错误处理 ---
print("\n--- 带错误处理的 Chain ---")


def safe_parse_json(text: str) -> dict:
    """安全的 JSON 解析"""
    import json
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "解析失败", "raw": text}


# 带 fallback 的 Chain
json_llm = FakeListChatModel(
    responses=['{"topic": "Python", "summary": "优雅的编程语言", "keywords": ["AI"]}']
)

json_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "提取以下文本的主题、摘要和关键词，用 JSON 格式输出。"),
        ("human", "{text}"),
    ])
    | json_llm
    | StrOutputParser()
    | RunnableLambda(safe_parse_json)
)

result = json_chain.invoke({"text": "Python 是一门优雅的编程语言"})
print(f"JSON 解析结果: {result}")


# ============================================================
# 7. 实战：完整的 RAG Chain
# ============================================================

print("\n" + "=" * 60)
print("7. 实战：完整的 RAG Chain（LCEL 版）")
print("=" * 60)

print("""
把所有学到的组合起来，构建一个完整的 RAG Chain：

  用户输入
    ↓
  预处理（清洗、验证）
    ↓
  并行：检索文档 + 分析问题类型
    ↓
  条件：简单问题直接答 / 复杂问题用 RAG
    ↓
  生成回答
    ↓
  后处理（格式化、添加来源）
""")


# 模拟组件
class FakeVectorStore:
    """模拟向量数据库"""
    
    def __init__(self):
        self.docs = [
            {"content": "RAG 是检索增强生成，结合了检索和生成两种能力。", "source": "rag_intro.md"},
            {"content": "LangChain 支持多种向量数据库：ChromaDB、Pinecone、Weaviate。", "source": "langchain_docs.md"},
            {"content": "Embedding 是将文本转换为向量的过程。", "source": "embedding_guide.md"},
        ]
    
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        # 简单模拟：返回所有文档
        return self.docs[:top_k]


vector_store = FakeVectorStore()

# RAG LLM
rag_llm = FakeListChatModel(responses=[
    "根据文档，RAG（检索增强生成）是一种结合了信息检索和文本生成的技术。它先从知识库中检索相关文档，然后将检索到的内容作为上下文，让 LLM 基于这些信息生成回答。"
])


def retrieve_documents(input_dict: dict) -> str:
    """检索相关文档"""
    question = input_dict["question"]
    docs = vector_store.search(question, top_k=3)
    context = "\n\n".join([
        f"[来源: {d['source']}]\n{d['content']}" 
        for d in docs
    ])
    return context


def format_response(response: str) -> dict:
    """格式化最终响应"""
    return {
        "answer": response,
        "model": "fake-gpt",
        "sources": [d["source"] for d in vector_store.docs],
    }


# 构建完整 RAG Chain
full_rag_chain = (
    # Step 1: 保留原始问题 + 检索文档
    RunnablePassthrough.assign(
        context=RunnableLambda(retrieve_documents)
    )
    # Step 2: 构建 Prompt
    | ChatPromptTemplate.from_messages([
        ("system", 
         "你是一个知识库问答助手。根据以下参考资料回答问题。\n"
         "如果资料中没有相关信息，请说'我不确定'。\n\n"
         "参考资料：\n{context}"),
        ("human", "{question}"),
    ])
    # Step 3: 调用 LLM
    | rag_llm
    # Step 4: 解析输出
    | StrOutputParser()
    # Step 5: 格式化响应
    | RunnableLambda(format_response)
)

# 执行
print("执行完整 RAG Chain:")
result = full_rag_chain.invoke({"question": "什么是 RAG？"})
print(f"  回答: {result['answer'][:80]}...")
print(f"  来源: {result['sources']}")
print(f"  模型: {result['model']}")


# ============================================================
# 8. LCEL 最佳实践
# ============================================================

print("\n" + "=" * 60)
print("8. LCEL 最佳实践")
print("=" * 60)

print("""
1. 保持 Chain 简短
   ❌ 一个 Chain 做 10 件事
   ✅ 拆成多个小 Chain，再组合

2. 用 RunnableLambda 做胶水
   在组件之间做数据转换，不要硬塞进 Prompt

3. 错误处理
   用 .with_fallbacks() 或 RunnableLambda 包装 try/except

4. 调试
   用 .with_config({"run_name": "my_step"}) 给步骤命名
   配合 LangSmith 可以看到每步的输入输出

5. 流式输出
   LCEL 自动支持 stream，不需要额外代码：
   for chunk in chain.stream({"question": "..."}):
       print(chunk, end="")

6. 异步
   LCEL 自动支持 async：
   result = await chain.ainvoke({"question": "..."})

7. 类型安全
   用 Pydantic 定义输入输出类型：
   chain = chain.with_types(input_type=MyInput, output_type=MyOutput)

常见坑：
  ❌ 在 RunnableLambda 里做 I/O 密集操作但不用 async
  ❌ Chain 太深导致调试困难
  ❌ 忘记处理 None / 空值
  ❌ Prompt 变量名和 Chain 输入 key 不匹配
""")


print("\n\n✅ Day 1 - Part 5 完成！")
print("下一步: 06_exercises.py —— 练习：用 LangChain 重写 Phase 1 的 RAG")
