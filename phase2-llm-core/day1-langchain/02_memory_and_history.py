"""
Phase 2 - Day 1: 会话记忆 —— 让 LLM 记住上下文

Phase 1 你在 Day 6 的 cheatsheet 里提到了会话管理：
  - 用 session_id 区分用户
  - 保存最近 N 轮消息
  - 超出长度自动裁剪

LangChain 把这些模式封装成了 Memory 组件。
本文件带你理解不同的记忆策略，以及什么时候用哪种。

本文件内容：
  1. 为什么需要记忆？
  2. ConversationBufferMemory —— 全量记忆
  3. ConversationBufferWindowMemory —— 滑动窗口
  4. ConversationSummaryMemory —— 摘要记忆
  5. 组合记忆策略
  6. 手动管理 ChatMessageHistory（推荐）

运行方式: python 02_memory_and_history.py
"""

# ============================================================
# 1. 为什么需要记忆？
# ============================================================

print("=" * 60)
print("1. 为什么 LLM 需要记忆？")
print("=" * 60)

print("""
LLM 本身是无状态的 —— 每次调用都是独立的。

  没有记忆：
    用户: 我叫小明
    AI:   你好小明！
    用户: 我叫什么？
    AI:   我不知道你叫什么。  ← 忘了！

  有记忆：
    用户: 我叫小明
    AI:   你好小明！
    用户: 我叫什么？
    AI:   你叫小明。  ← 记住了！

实现原理很简单：把历史消息塞进 Prompt。

  messages = [
    {"role": "system", "content": "你是AI助手"},
    {"role": "user", "content": "我叫小明"},        ← 历史
    {"role": "assistant", "content": "你好小明！"},  ← 历史
    {"role": "user", "content": "我叫什么？"},       ← 当前
  ]

问题是：历史越来越长，token 会爆。
所以需要不同的记忆策略来控制长度。
""")


# ============================================================
# 2. ChatMessageHistory —— 基础消息存储
# ============================================================

print("=" * 60)
print("2. ChatMessageHistory —— 消息存储")
print("=" * 60)

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# 创建一个消息历史存储
history = InMemoryChatMessageHistory()

# 添加消息
history.add_user_message("我叫小明，是一个 Python 开发者")
history.add_ai_message("你好小明！很高兴认识一位 Python 开发者。")
history.add_user_message("我最近在学 LangChain")
history.add_ai_message("LangChain 是个很好的框架，适合构建 LLM 应用。")

print(f"消息数量: {len(history.messages)}")
print("\n历史消息:")
for msg in history.messages:
    role = "用户" if isinstance(msg, HumanMessage) else "AI"
    print(f"  [{role}]: {msg.content[:50]}")


# ============================================================
# 3. 滑动窗口记忆
# ============================================================

print("\n" + "=" * 60)
print("3. 滑动窗口记忆 —— 只保留最近 N 轮")
print("=" * 60)

print("""
最简单实用的策略：只保留最近 K 轮对话。

  优点：实现简单，token 用量可控
  缺点：早期信息会丢失
  适用：大多数聊天场景
""")


class WindowMemory:
    """
    滑动窗口记忆
    
    保留最近 k 轮对话（1轮 = 1个 user + 1个 assistant）
    """
    
    def __init__(self, k: int = 5):
        self.k = k
        self.messages: list = []
    
    def add_user_message(self, content: str):
        self.messages.append(HumanMessage(content=content))
        self._trim()
    
    def add_ai_message(self, content: str):
        self.messages.append(AIMessage(content=content))
        self._trim()
    
    def _trim(self):
        """保留最近 k 轮（2k 条消息）"""
        max_messages = self.k * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]
    
    def get_messages(self) -> list:
        return self.messages.copy()
    
    def clear(self):
        self.messages = []


# 演示
window = WindowMemory(k=2)  # 只保留最近 2 轮

# 模拟 5 轮对话
conversations = [
    ("第1轮：我叫小明", "你好小明！"),
    ("第2轮：我喜欢 Python", "Python 很棒！"),
    ("第3轮：我在学 LangChain", "LangChain 是好框架！"),
    ("第4轮：推荐什么项目？", "可以做一个 RAG 系统。"),
    ("第5轮：我叫什么？", "抱歉，我不记得了。"),  # 第1轮已被裁剪
]

for user_msg, ai_msg in conversations:
    window.add_user_message(user_msg)
    window.add_ai_message(ai_msg)

print(f"总共 5 轮对话，窗口大小 k=2")
print(f"当前保留的消息数: {len(window.get_messages())}")
print("\n保留的消息:")
for msg in window.get_messages():
    role = "用户" if isinstance(msg, HumanMessage) else "AI"
    print(f"  [{role}]: {msg.content}")
print("\n注意：第1-3轮的消息已经被裁剪掉了")


# ============================================================
# 4. 摘要记忆
# ============================================================

print("\n" + "=" * 60)
print("4. 摘要记忆 —— 用 LLM 压缩历史")
print("=" * 60)

print("""
思路：当历史太长时，用 LLM 把旧消息压缩成摘要。

  原始历史（10轮对话，2000 tokens）
    ↓ LLM 压缩
  摘要（200 tokens）+ 最近 3 轮（600 tokens）

  优点：保留关键信息，token 可控
  缺点：压缩本身要调 LLM（额外成本），可能丢失细节
  适用：长对话、需要记住关键信息的场景
""")


class SummaryMemory:
    """
    摘要记忆
    
    当消息超过阈值时，把旧消息压缩成摘要。
    实际生产中，压缩用 LLM 完成。这里用简单截断模拟。
    """
    
    def __init__(self, max_messages: int = 6, summary_threshold: int = 10):
        self.max_messages = max_messages
        self.summary_threshold = summary_threshold
        self.messages: list = []
        self.summary: str = ""
    
    def add_user_message(self, content: str):
        self.messages.append(HumanMessage(content=content))
        self._maybe_summarize()
    
    def add_ai_message(self, content: str):
        self.messages.append(AIMessage(content=content))
        self._maybe_summarize()
    
    def _maybe_summarize(self):
        """当消息过多时，压缩旧消息为摘要"""
        if len(self.messages) > self.summary_threshold:
            # 取出要压缩的消息
            to_summarize = self.messages[:-self.max_messages]
            
            # 实际生产中这里调 LLM 生成摘要
            # summary = llm.invoke(f"请总结以下对话：{to_summarize}")
            # 这里简单模拟
            topics = []
            for msg in to_summarize:
                if isinstance(msg, HumanMessage):
                    topics.append(msg.content[:20])
            
            new_summary = f"之前讨论了：{', '.join(topics)}"
            self.summary = (self.summary + " " + new_summary).strip()
            
            # 只保留最近的消息
            self.messages = self.messages[-self.max_messages:]
    
    def get_context(self) -> str:
        """获取完整上下文（摘要 + 最近消息）"""
        parts = []
        if self.summary:
            parts.append(f"[对话摘要]: {self.summary}")
        for msg in self.messages:
            role = "用户" if isinstance(msg, HumanMessage) else "AI"
            parts.append(f"[{role}]: {msg.content}")
        return "\n".join(parts)


# 演示
summary_mem = SummaryMemory(max_messages=4, summary_threshold=8)

# 模拟多轮对话
for i in range(6):
    summary_mem.add_user_message(f"第{i+1}轮问题：关于话题{i+1}")
    summary_mem.add_ai_message(f"第{i+1}轮回答：这是关于话题{i+1}的回答")

print("摘要记忆的上下文:")
print(summary_mem.get_context())


# ============================================================
# 5. Token 感知记忆
# ============================================================

print("\n" + "=" * 60)
print("5. Token 感知记忆 —— 按 token 数裁剪")
print("=" * 60)

print("""
比按轮数裁剪更精确：按 token 数量控制。

  为什么？因为不同消息长度差异很大：
    - "好的" → 2 tokens
    - 一段代码 → 500 tokens

  按轮数裁剪可能浪费空间，也可能超限。
  按 token 裁剪更精确。
""")


class TokenAwareMemory:
    """
    Token 感知记忆
    
    按 token 数量控制历史长度。
    简化版：用字符数 / 4 估算 token 数（中文约 1字 = 1-2 token）
    """
    
    def __init__(self, max_tokens: int = 2000):
        self.max_tokens = max_tokens
        self.messages: list = []
    
    def _estimate_tokens(self, text: str) -> int:
        """粗略估算 token 数"""
        # 中文：约 1 字 = 1.5 token
        # 英文：约 4 字符 = 1 token
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        other_chars = len(text) - chinese_chars
        return int(chinese_chars * 1.5 + other_chars / 4)
    
    def _total_tokens(self) -> int:
        return sum(self._estimate_tokens(msg.content) for msg in self.messages)
    
    def add_message(self, message):
        self.messages.append(message)
        # 从前面删除，直到总 token 数在限制内
        while self._total_tokens() > self.max_tokens and len(self.messages) > 1:
            self.messages.pop(0)
    
    def add_user_message(self, content: str):
        self.add_message(HumanMessage(content=content))
    
    def add_ai_message(self, content: str):
        self.add_message(AIMessage(content=content))
    
    def get_messages(self) -> list:
        return self.messages.copy()
    
    def get_token_usage(self) -> dict:
        return {
            "total_tokens": self._total_tokens(),
            "max_tokens": self.max_tokens,
            "message_count": len(self.messages),
            "utilization": f"{self._total_tokens() / self.max_tokens * 100:.1f}%",
        }


# 演示
token_mem = TokenAwareMemory(max_tokens=100)

token_mem.add_user_message("你好，我是一个 Python 开发者，最近在学习 LangChain 框架")
token_mem.add_ai_message("你好！LangChain 是一个很好的选择")
token_mem.add_user_message("能推荐一些学习资源吗？")
token_mem.add_ai_message("推荐官方文档和 DeepLearning.AI 的课程")
token_mem.add_user_message("谢谢！我还想了解 RAG 的最佳实践")

print(f"Token 使用情况: {token_mem.get_token_usage()}")
print(f"保留的消息数: {len(token_mem.get_messages())}")


# ============================================================
# 6. LangChain 推荐方式：RunnableWithMessageHistory
# ============================================================

print("\n" + "=" * 60)
print("6. LangChain 推荐方式：RunnableWithMessageHistory")
print("=" * 60)

print("""
LangChain 最新推荐的记忆管理方式：
  - 不再用旧的 ConversationBufferMemory（已废弃）
  - 用 RunnableWithMessageHistory 包装 Chain
  - 自己管理 ChatMessageHistory 的存储

核心思路：
  1. 定义一个函数，根据 session_id 返回对应的 history
  2. 用 RunnableWithMessageHistory 包装你的 chain
  3. 调用时传入 session_id，框架自动管理历史
""")

from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.fake import FakeListChatModel

# 模拟 LLM
memory_llm = FakeListChatModel(
    responses=[
        "你好小明！很高兴认识你。",
        "你叫小明呀，刚才你告诉我的。",
        "你好小红！有什么可以帮你的？",
    ]
)

# 存储：session_id → ChatMessageHistory
session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """根据 session_id 获取或创建历史"""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


# 定义带历史的 Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的 AI 助手，记住用户告诉你的信息。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 基础 chain
base_chain = prompt | memory_llm

# 包装成带记忆的 chain
chain_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 模拟两个用户的对话
print("--- 用户 A 的对话 ---")
config_a = {"configurable": {"session_id": "user_a"}}

response1 = chain_with_history.invoke(
    {"input": "我叫小明"},
    config=config_a,
)
print(f"  用户A: 我叫小明")
print(f"  AI: {response1.content}")

response2 = chain_with_history.invoke(
    {"input": "我叫什么？"},
    config=config_a,
)
print(f"  用户A: 我叫什么？")
print(f"  AI: {response2.content}")

print("\n--- 用户 B 的对话（独立的历史）---")
config_b = {"configurable": {"session_id": "user_b"}}

response3 = chain_with_history.invoke(
    {"input": "我叫小红"},
    config=config_b,
)
print(f"  用户B: 我叫小红")
print(f"  AI: {response3.content}")

# 查看存储状态
print(f"\n当前 session 数量: {len(session_store)}")
for sid, hist in session_store.items():
    print(f"  {sid}: {len(hist.messages)} 条消息")


# ============================================================
# 7. 生产环境建议
# ============================================================

print("\n" + "=" * 60)
print("7. 生产环境记忆管理建议")
print("=" * 60)

print("""
┌─────────────────────────────────────────────────────────┐
│  场景              │ 推荐策略          │ 存储方式        │
├────────────────────┼──────────────────┼────────────────┤
│  简单问答          │ 无记忆            │ -              │
│  短对话（<10轮）   │ 滑动窗口 k=10    │ 内存           │
│  长对话（>10轮）   │ 摘要 + 窗口      │ Redis          │
│  多用户            │ session_id 隔离   │ Redis/DB       │
│  需要精确控制      │ Token 感知        │ Redis          │
│  需要持久化        │ 任意策略          │ PostgreSQL     │
└─────────────────────────────────────────────────────────┘

生产 Checklist：
  ✅ 用 Redis 存储（重启不丢失，支持 TTL 自动过期）
  ✅ 设置最大轮数或最大 token 数
  ✅ System Prompt 永远保留（不被裁剪）
  ✅ 记录完整历史到数据库（用于分析和审计）
  ✅ 裁剪时保留第一轮（用户可能在第一轮说了关键信息）
  ✅ 考虑用摘要保留被裁剪的信息

常见坑：
  ❌ 把所有历史都塞进 Prompt → token 爆炸
  ❌ 只按轮数裁剪 → 一轮可能有很长的代码
  ❌ 不隔离 session → 用户 A 看到用户 B 的对话
  ❌ 只存内存 → 服务重启全丢
""")


print("\n\n✅ Day 1 - Part 2 完成！")
print("下一步: 03_document_loaders.py —— 文档加载器")
