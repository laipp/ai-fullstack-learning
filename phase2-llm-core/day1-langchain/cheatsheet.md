# Day 1 LangChain 速查表

## 安装

```bash
# 核心
pip install langchain langchain-core langchain-community

# LLM Provider
pip install langchain-openai          # OpenAI / DeepSeek / 兼容接口
pip install langchain-anthropic       # Claude

# 文档处理
pip install langchain-text-splitters
pip install pypdf                     # PDF 加载
pip install unstructured              # 多格式加载
```

## ChatModel 初始化

```python
# OpenAI
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# DeepSeek（兼容 OpenAI）
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key="sk-xxx",
)

# Ollama（本地）
from langchain_community.chat_models import ChatOllama
llm = ChatOllama(model="llama3")

# Claude
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-4-20250514")
```

## 消息类型

```python
from langchain_core.messages import (
    SystemMessage,    # 系统设定
    HumanMessage,     # 用户输入
    AIMessage,        # AI 回复
)

messages = [
    SystemMessage(content="你是AI助手"),
    HumanMessage(content="你好"),
]
response = llm.invoke(messages)
```

## PromptTemplate

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 基本模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}"),
    ("human", "{question}"),
])
messages = prompt.invoke({"role": "专家", "question": "你好"})

# 带历史消息
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是AI助手"),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
```

## OutputParser

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

# 字符串解析
parser = StrOutputParser()

# JSON 解析（带 Pydantic 校验）
from langchain_core.pydantic_v1 import BaseModel, Field

class MyOutput(BaseModel):
    name: str = Field(description="名称")
    score: int = Field(description="分数")

parser = JsonOutputParser(pydantic_object=MyOutput)
format_instructions = parser.get_format_instructions()  # 加到 Prompt 里
```

## LCEL Chain 组合

```python
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
)

# 基本 Chain
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"question": "你好"})

# 透传 + 增强
chain = RunnablePassthrough.assign(
    context=RunnableLambda(retrieve_fn)
) | prompt | llm | parser

# 并行
chain = RunnableParallel(
    answer=answer_chain,
    keywords=keyword_chain,
)

# 条件分支
chain = RunnableBranch(
    (condition_fn, chain_a),
    chain_b,  # 默认
)

# 自定义函数
chain = RunnableLambda(my_function)
```

## Chain 调用方式

```python
# 同步
result = chain.invoke(input_dict)

# 异步
result = await chain.ainvoke(input_dict)

# 流式
for chunk in chain.stream(input_dict):
    print(chunk, end="")

# 批量
results = chain.batch([input1, input2, input3])
```

## 文档加载

```python
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    WebBaseLoader,
    DirectoryLoader,
)

# 文本
docs = TextLoader("file.txt", encoding="utf-8").load()

# PDF
docs = PyPDFLoader("file.pdf").load()

# 网页
docs = WebBaseLoader("https://example.com").load()

# 目录
docs = DirectoryLoader("./docs", glob="**/*.md").load()
```

## 文本分块

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    Language,
)

# 通用分块（最常用）
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", " ", ""],
)
chunks = splitter.split_documents(docs)

# Markdown 按标题分块
md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
)
chunks = md_splitter.split_text(markdown_text)

# 代码分块
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=500,
    chunk_overlap=50,
)
```

## 会话记忆（推荐方式）

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 存储
store = {}
def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 包装 Chain
chain_with_memory = RunnableWithMessageHistory(
    base_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 调用（带 session_id）
result = chain_with_memory.invoke(
    {"input": "你好"},
    config={"configurable": {"session_id": "user_123"}},
)
```

## 常见模式

### RAG Chain

```python
rag_chain = (
    RunnablePassthrough.assign(
        context=RunnableLambda(lambda x: retrieve(x["question"]))
    )
    | ChatPromptTemplate.from_messages([
        ("system", "根据参考资料回答。\n\n资料：{context}"),
        ("human", "{question}"),
    ])
    | llm
    | StrOutputParser()
)
```

### 带错误处理

```python
# fallback
safe_chain = main_chain.with_fallbacks([fallback_chain])

# 或用 RunnableLambda
def safe_invoke(input):
    try:
        return main_chain.invoke(input)
    except Exception as e:
        return f"出错了: {e}"
```

## LangChain vs 手写 对照表

| 手写版 | LangChain 版 |
|--------|-------------|
| `f"你好{name}"` | `ChatPromptTemplate` |
| `httpx.post(url, json=...)` | `ChatOpenAI().invoke()` |
| `json.loads(response)` | `JsonOutputParser()` |
| `def pipeline(): step1(); step2()` | `chain = step1 \| step2` |
| `history = []` | `RunnableWithMessageHistory` |
| `if condition: ...` | `RunnableBranch` |
| `for item in items: process(item)` | `chain.batch(items)` |

## 什么时候用 LangChain？

✅ 用：
- 快速原型
- 需要集成多种数据源
- 复杂的 Chain 编排
- 团队协作统一风格
- 需要 LangSmith 追踪

❌ 不用：
- 逻辑很简单（直接调 API）
- 需要极致性能
- 不想被框架绑定
- 团队不熟悉 LangChain
