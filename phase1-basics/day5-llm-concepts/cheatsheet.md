# LLM 工程概念速查表

随时查阅，不用死记。

## Prompt Engineering 技巧

| 技巧 | 说明 | 前端类比 |
|------|------|---------|
| 明确指令 | 具体描述任务、格式、约束 | 给组件传完整的 Props |
| Few-Shot | 给几个输入→输出的示例 | Storybook 的 Stories |
| Chain of Thought | "请一步一步思考" | console.log 调试 |
| 角色扮演 | "你是一个资深工程师" | 组件的 theme/variant |
| 输出格式控制 | 指定 JSON/Markdown 格式 | Response Schema |
| 分步拆解 | 把大任务拆成小步骤 | 组件拆分 |

## Prompt 结构模板

```
你是{角色}。

## 背景
{上下文信息}

## 任务
{具体要做什么}

## 输出格式
{期望的输出格式}

## 约束
{限制条件}

## 示例（可选）
输入: xxx
输出: xxx
```

## LLM API 消息格式

```python
# OpenAI 格式（事实标准，几乎所有 LLM 都兼容）
messages = [
    {"role": "system", "content": "你是..."},     # 全局设定
    {"role": "user", "content": "用户输入"},       # 用户消息
    {"role": "assistant", "content": "AI回复"},    # AI 回复
    {"role": "user", "content": "继续对话"},       # 多轮对话
]
```

## LLM API 调用（OpenAI）

```python
from openai import OpenAI

client = OpenAI(api_key="sk-...")

# 基本调用
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "你是AI助手"},
        {"role": "user", "content": "你好"},
    ],
    temperature=0.7,      # 随机性 0~2
    max_tokens=1000,       # 最大输出长度
)
answer = response.choices[0].message.content

# 流式输出
stream = client.chat.completions.create(
    model="gpt-4o",
    messages=[...],
    stream=True,
)
for chunk in stream:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end="")
```

## LLM API 调用（Anthropic Claude）

```python
from anthropic import Anthropic

client = Anthropic(api_key="sk-ant-...")

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1000,
    system="你是AI助手",
    messages=[
        {"role": "user", "content": "你好"},
    ],
)
answer = response.content[0].text
```

## LLM API 调用（兼容 OpenAI 格式的服务）

```python
from openai import OpenAI

# DeepSeek
client = OpenAI(
    api_key="sk-...",
    base_url="https://api.deepseek.com/v1",
)

# 本地 Ollama
client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1",
)

# 调用方式完全一样
response = client.chat.completions.create(
    model="deepseek-chat",  # 或 "llama3"
    messages=[...],
)
```

## Embedding 和向量搜索

```python
# OpenAI Embedding
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="要向量化的文本",
)
vector = response.data[0].embedding  # list[float], 1536 维

# 余弦相似度
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity([vec_a], [vec_b])[0][0]
# 1.0 = 完全相同, 0 = 无关, -1 = 完全相反
```

## 向量数据库（ChromaDB 示例）

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("my_docs")

# 添加文档（自动生成 Embedding）
collection.add(
    documents=["文档1内容", "文档2内容"],
    metadatas=[{"source": "a"}, {"source": "b"}],
    ids=["doc1", "doc2"],
)

# 搜索
results = collection.query(
    query_texts=["搜索内容"],
    n_results=3,
    where={"source": "a"},  # metadata 过滤
)
```

## RAG 流程

```
离线阶段（建索引）：
  原始文档 → 文本分块 → 生成 Embedding → 存入向量数据库

在线阶段（查询）：
  用户提问 → 生成查询 Embedding → 向量搜索 → 取 top_k 文档
  → 构建 Prompt（文档 + 问题）→ LLM 生成回答
```

### RAG Prompt 模板

```
请根据以下参考资料回答用户的问题。
如果参考资料中没有相关信息，请说"我不确定"。
不要编造参考资料中没有的信息。

## 参考资料
{检索到的文档内容}

## 用户问题
{用户的问题}

## 回答
```

## Function Calling

```python
# 定义工具
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取天气信息",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名"}
            },
            "required": ["city"]
        }
    }
}]

# 调用（LLM 决定是否使用工具）
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[...],
    tools=tools,
    tool_choice="auto",
)

# 检查是否调用了工具
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    func_name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    # 执行函数，把结果返回给 LLM
```

## AI 应用架构模式

| 模式 | 复杂度 | 适用场景 | 前端类比 |
|------|--------|---------|---------|
| 单次调用 | ⭐ | 翻译、摘要 | 无状态 API |
| Chatbot | ⭐⭐ | 客服、问答 | SPA |
| RAG | ⭐⭐⭐ | 知识库问答 | SSR |
| Agent | ⭐⭐⭐⭐ | 自动化任务 | 全栈应用 |
| Workflow | ⭐⭐⭐ | 内容生成 | CI/CD Pipeline |
| Multi-Agent | ⭐⭐⭐⭐⭐ | 复杂协作 | 微服务 |

## 关键参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| temperature | 随机性（0=确定, 2=很随机） | 代码生成: 0, 创意写作: 0.8 |
| max_tokens | 最大输出 token 数 | 按需设置，注意成本 |
| top_p | 核采样（和 temperature 二选一调） | 通常保持 1.0 |
| frequency_penalty | 降低重复词的概率 | 0~0.5 |
| presence_penalty | 鼓励谈论新话题 | 0~0.5 |

## 成本估算

| 模型 | 输入价格 | 输出价格 | 说明 |
|------|---------|---------|------|
| GPT-4o | $2.5/1M tokens | $10/1M tokens | 综合最强 |
| GPT-4o-mini | $0.15/1M tokens | $0.6/1M tokens | 性价比之王 |
| Claude Sonnet | $3/1M tokens | $15/1M tokens | 代码能力强 |
| DeepSeek V3 | ¥1/1M tokens | ¥2/1M tokens | 国产最便宜 |

1M tokens ≈ 75 万个英文单词 ≈ 50 万个中文字

## 常见陷阱

1. **Prompt 太模糊**：LLM 输出不稳定 → 加具体指令和示例
2. **上下文太长**：超出窗口限制 → 裁剪历史、压缩 Prompt
3. **不设 temperature**：默认值可能不适合你的场景 → 代码用 0，创意用 0.7+
4. **忽略流式输出**：用户等太久 → 生产环境必须用 stream
5. **不做错误处理**：API 可能超时/限流 → 加重试和降级
6. **Embedding 不标准化**：不同模型的向量不兼容 → 统一用一个 Embedding 模型
7. **RAG 分块太大/太小**：影响检索质量 → 200-500 tokens，重叠 10-20%
8. **不记录 Prompt 版本**：无法复现和优化 → 用 Git 管理 Prompt
