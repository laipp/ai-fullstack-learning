"""
Phase 2 - Day 1: LangChain 框架入门

Phase 1 你手写了 RAG 的每个环节：分块、向量化、检索、Prompt 拼接、LLM 调用。
现在用 LangChain 来做同样的事情，体会框架的价值：
  - 减少样板代码
  - 统一接口（换模型只改一行）
  - 丰富的生态（几百个集成）

但也要知道框架的代价：
  - 抽象泄漏（出了 bug 要看源码）
  - 版本变动快（API 经常改）
  - 过度封装（简单场景反而复杂）

本文件内容：
  1. LangChain 核心概念
  2. ChatModel —— LLM 调用的统一接口
  3. PromptTemplate —— 模板系统
  4. OutputParser —— 输出解析
  5. Chain —— 把组件串起来
  6. 实战：用 LangChain 构建一个翻译链

运行方式: python 01_langchain_basics.py
依赖安装: pip install langchain langchain-openai langchain-community
"""

# ============================================================
# 1. LangChain 核心概念
# ============================================================

print("=" * 60)
print("1. LangChain 核心概念")
print("=" * 60)

print("""
LangChain 的核心思想：把 LLM 应用拆成可组合的组件。

  ┌─────────────────────────────────────────────────────┐
  │                  LangChain 架构                      │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  PromptTemplate  →  ChatModel  →  OutputParser      │
  │      (输入)           (处理)         (输出)          │
  │                                                     │
  │  这三个组成一个 Chain（链）                           │
  │  多个 Chain 可以串联、并联、条件分支                   │
  │                                                     │
  ├─────────────────────────────────────────────────────┤
  │  类比 Phase 1 你手写的代码：                          │
  │                                                     │
  │  手写版                    LangChain 版              │
  │  ─────────                 ────────────             │
  │  f-string 拼 prompt   →   PromptTemplate            │
  │  httpx 调 API         →   ChatOpenAI / ChatOllama   │
  │  手动解析 JSON        →   JsonOutputParser          │
  │  函数调用串联         →   Chain (LCEL)              │
  │  if/else 路由         →   RunnableBranch            │
  │                                                     │
  └─────────────────────────────────────────────────────┘

什么时候用 LangChain？
  ✅ 需要快速原型验证
  ✅ 需要集成多种数据源（PDF、网页、数据库）
  ✅ 需要复杂的 Chain 编排
  ✅ 团队协作，统一代码风格

什么时候不用？
  ❌ 逻辑很简单（直接调 API 就行）
  ❌ 需要极致性能控制
  ❌ 不想被框架版本更新折腾
""")


# ============================================================
# 2. ChatModel —— LLM 调用的统一接口
# ============================================================

print("=" * 60)
print("2. ChatModel —— 统一的 LLM 接口")
print("=" * 60)

print("""
LangChain 把所有 LLM 都抽象成统一接口：
  - invoke(messages) → 同步调用
  - ainvoke(messages) → 异步调用
  - stream(messages) → 流式输出
  - batch(messages_list) → 批量调用

换模型只需要换一行初始化代码，业务逻辑不动。
""")

# --- 初始化不同的 ChatModel ---

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# 方式 1: OpenAI
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 方式 2: DeepSeek（兼容 OpenAI 接口）
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(
#     model="deepseek-chat",
#     base_url="https://api.deepseek.com/v1",
#     api_key="sk-xxx",
# )

# 方式 3: Ollama（本地模型）
# from langchain_community.chat_models import ChatOllama
# llm = ChatOllama(model="llama3")

# 方式 4: 用 FakeListChatModel 做演示（不需要 API Key）
from langchain_community.chat_models.fake import FakeListChatModel

# FakeListChatModel 按顺序返回预设的回复
llm = FakeListChatModel(
    responses=[
        "你好！我是 LangChain 驱动的 AI 助手。",
        "Python 是一门优雅的编程语言，特别适合 AI 开发。",
        '{"name": "张三", "age": 25, "skills": ["Python", "FastAPI"]}',
        "翻译结果：Hello, World!",
        "这是一个关于 LangChain 的总结。",
    ]
)

print("--- 基本调用 ---")

# invoke: 最基本的调用方式
messages = [
    SystemMessage(content="你是一个友好的 AI 助手"),
    HumanMessage(content="你好，介绍一下你自己"),
]

response = llm.invoke(messages)
print(f"类型: {type(response).__name__}")
print(f"内容: {response.content}")
print(f"元数据: {response.response_metadata}")

print("\n--- 简化调用（直接传字符串）---")
# 也可以直接传字符串，LangChain 会自动包装成 HumanMessage
response = llm.invoke("Python 有什么优点？")
print(f"回复: {response.content}")


# ============================================================
# 3. PromptTemplate —— 模板系统
# ============================================================

print("\n" + "=" * 60)
print("3. PromptTemplate —— 比 f-string 更强的模板")
print("=" * 60)

print("""
Phase 1 你用 f-string 拼 Prompt：
  prompt = f"请回答：{question}\\n参考：{context}"

LangChain 的 PromptTemplate 多了什么？
  - 变量验证（缺少变量会报错）
  - 支持 partial（预填部分变量）
  - 支持从文件加载
  - 和 Chain 无缝集成
""")

from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)

# --- 基本用法 ---
print("--- 基本 ChatPromptTemplate ---")

# 方式 1: 最简洁的写法
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，用{language}回复。"),
    ("human", "{question}"),
])

# 渲染模板
messages = prompt.invoke({
    "role": "Python 专家",
    "language": "中文",
    "question": "什么是装饰器？",
})
print(f"渲染后的消息: {messages.to_messages()}")

# --- 带历史消息的模板 ---
print("\n--- 带对话历史的模板 ---")

prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "你是一个 AI 助手。"),
    MessagesPlaceholder(variable_name="history"),  # 插入历史消息
    ("human", "{input}"),
])

messages = prompt_with_history.invoke({
    "history": [
        HumanMessage(content="我叫小明"),
        AIMessage(content="你好小明！"),
    ],
    "input": "我叫什么名字？",
})
print(f"消息数量: {len(messages.to_messages())}")
for msg in messages.to_messages():
    print(f"  [{msg.type}]: {msg.content}")

# --- Partial：预填变量 ---
print("\n--- Partial（预填变量）---")

base_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{company}的{role}。"),
    ("human", "{question}"),
])

# 预填 company，后续只需要传 role 和 question
company_prompt = base_prompt.partial(company="OpenAI")
messages = company_prompt.invoke({"role": "工程师", "question": "你好"})
print(f"预填后: {messages.to_messages()[0].content}")


# ============================================================
# 4. OutputParser —— 结构化输出
# ============================================================

print("\n" + "=" * 60)
print("4. OutputParser —— 让 LLM 输出结构化数据")
print("=" * 60)

print("""
LLM 返回的是字符串，但我们通常需要结构化数据。
OutputParser 帮你：
  1. 在 Prompt 里告诉 LLM 输出格式
  2. 解析 LLM 的输出为 Python 对象
""")

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

# --- StrOutputParser: 最简单，提取纯文本 ---
print("--- StrOutputParser ---")
str_parser = StrOutputParser()
result = str_parser.invoke(AIMessage(content="Hello World"))
print(f"类型: {type(result)}, 值: {result}")

# --- JsonOutputParser: 解析 JSON ---
print("\n--- JsonOutputParser ---")


# 定义输出结构（用 Pydantic）
class PersonInfo(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    skills: list[str] = Field(description="技能列表")


json_parser = JsonOutputParser(pydantic_object=PersonInfo)

# 获取格式说明（会自动加到 Prompt 里）
format_instructions = json_parser.get_format_instructions()
print(f"格式说明（会加到 Prompt 里）:\n{format_instructions[:200]}...")

# 模拟解析 LLM 输出
json_str = '{"name": "张三", "age": 25, "skills": ["Python", "FastAPI"]}'
parsed = json_parser.invoke(AIMessage(content=json_str))
print(f"\n解析结果: {parsed}")
print(f"类型: {type(parsed)}")

# --- 自定义 Parser ---
print("\n--- 自定义 OutputParser ---")

from langchain_core.output_parsers import BaseOutputParser


class CommaSeparatedListParser(BaseOutputParser[list[str]]):
    """解析逗号分隔的列表"""
    
    def parse(self, text: str) -> list[str]:
        return [item.strip() for item in text.split(",") if item.strip()]
    
    def get_format_instructions(self) -> str:
        return "请用逗号分隔的格式输出，例如: 项目1, 项目2, 项目3"


list_parser = CommaSeparatedListParser()
result = list_parser.parse("Python, JavaScript, Rust, Go")
print(f"解析结果: {result}")


# ============================================================
# 5. Chain —— 把组件串起来
# ============================================================

print("\n" + "=" * 60)
print("5. Chain —— 组件编排")
print("=" * 60)

print("""
Chain 是 LangChain 的核心：把 Prompt + LLM + Parser 串成流水线。

旧写法（LLMChain，已废弃）：
  chain = LLMChain(llm=llm, prompt=prompt)

新写法（LCEL，LangChain Expression Language）：
  chain = prompt | llm | parser

LCEL 用 | 管道符连接组件，就像 Unix 管道：
  cat file | grep "error" | wc -l
  prompt   | llm          | parser
""")

# --- 最简单的 Chain ---
print("--- 基本 Chain ---")

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个翻译助手，把用户输入翻译成{target_lang}。"),
    ("human", "{text}"),
])

# LCEL: prompt | llm | parser
chain = prompt | llm | StrOutputParser()

# 调用 Chain
result = chain.invoke({
    "target_lang": "英文",
    "text": "你好，世界！",
})
print(f"翻译结果: {result}")

# --- Chain 的中间步骤 ---
print("\n--- 查看 Chain 的结构 ---")
print(f"Chain 类型: {type(chain).__name__}")
print(f"Chain 步骤: {chain}")

# --- 带 JSON 解析的 Chain ---
print("\n--- 带结构化输出的 Chain ---")

# 重新创建一个 FakeListChatModel 用于这个 chain
llm_for_json = FakeListChatModel(
    responses=['{"name": "李四", "age": 30, "skills": ["LangChain", "RAG"]}']
)

structured_prompt = ChatPromptTemplate.from_messages([
    ("system", "提取用户描述中的人物信息，用 JSON 格式输出。"),
    ("human", "{description}"),
])

structured_chain = structured_prompt | llm_for_json | JsonOutputParser()

result = structured_chain.invoke({
    "description": "李四今年30岁，擅长 LangChain 和 RAG 开发"
})
print(f"结构化结果: {result}")
print(f"姓名: {result['name']}, 技能: {result['skills']}")


# ============================================================
# 6. 实战：构建一个多步骤翻译链
# ============================================================

print("\n" + "=" * 60)
print("6. 实战：多步骤翻译链")
print("=" * 60)

print("""
需求：
  1. 翻译文本
  2. 评估翻译质量
  3. 如果质量不好，重新翻译

这展示了 Chain 的组合能力。
""")

from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# 准备多个 LLM 响应
translation_llm = FakeListChatModel(
    responses=[
        "Translation: Hello, World! This is a test of the translation chain.",
        "Quality Score: 8/10. The translation is accurate and natural.",
        "Summary: Successfully translated Chinese text to English with high quality.",
    ]
)

# Step 1: 翻译
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是专业翻译。将以下中文翻译成英文，保持原文风格。"),
    ("human", "{text}"),
])

translate_chain = translate_prompt | translation_llm | StrOutputParser()

# Step 2: 评估
evaluate_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是翻译质量评估专家。评估以下翻译的质量，给出 1-10 分。"),
    ("human", "原文: {original}\n译文: {translation}\n\n请评分并说明理由。"),
])

evaluate_chain = evaluate_prompt | translation_llm | StrOutputParser()

# 组合：翻译 → 评估
def translate_and_evaluate(input_dict):
    """翻译并评估"""
    text = input_dict["text"]
    
    # Step 1: 翻译
    translation = translate_chain.invoke({"text": text})
    print(f"  翻译结果: {translation}")
    
    # Step 2: 评估
    evaluation = evaluate_chain.invoke({
        "original": text,
        "translation": translation,
    })
    print(f"  质量评估: {evaluation}")
    
    return {
        "original": text,
        "translation": translation,
        "evaluation": evaluation,
    }


# 用 RunnableLambda 包装自定义函数
full_chain = RunnableLambda(translate_and_evaluate)

print("执行翻译 + 评估链:")
result = full_chain.invoke({"text": "你好世界，这是翻译链的测试。"})
print(f"\n最终结果: {result['translation']}")


# ============================================================
# 7. 总结
# ============================================================

print("\n" + "=" * 60)
print("7. 总结")
print("=" * 60)

print("""
今天学了 LangChain 的四大核心组件：

  组件              │ 作用           │ Phase 1 对应
  ─────────────────┼───────────────┼──────────────
  ChatModel        │ 调用 LLM      │ httpx + API
  PromptTemplate   │ 构建 Prompt   │ f-string
  OutputParser     │ 解析输出      │ json.loads
  Chain (LCEL)     │ 串联组件      │ 函数调用

关键理解：
  1. LangChain 不是必须的，它是效率工具
  2. LCEL (|) 是新的标准写法，旧的 LLMChain 已废弃
  3. 所有组件都实现 Runnable 接口：invoke / ainvoke / stream / batch
  4. 先理解原理（Phase 1），再用框架（Phase 2）

下一个文件: 02_memory_and_history.py —— 会话记忆管理
""")
