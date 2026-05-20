"""
Day 5: LLM API 调用实战 —— 连接真实的 AI 大脑

前端类比：
  你调用过 REST API 对吧？LLM API 也是 REST API，
  只不过请求体是"对话消息"，响应体是"AI 生成的文本"。

  fetch("/api/chat", { body: messages }) → response.text
  就这么简单。

本文件内容：
  1. LLM API 的通用结构（OpenAI 格式）
  2. 用 Python 模拟 LLM API 调用
  3. 流式输出 (Streaming)
  4. Function Calling（函数调用）
  5. 多轮对话管理
  6. 错误处理和最佳实践

运行方式: python 04_llm_api_basics.py
注意: 本文件不需要真实的 API Key，用模拟数据演示 API 结构
"""

import json
import time
import random
from dataclasses import dataclass, field
from typing import Optional, Generator

# ============================================================
# 1. LLM API 的通用结构
# ============================================================

print("=" * 60)
print("1. LLM API 的通用结构")
print("=" * 60)

print("""
几乎所有 LLM API 都遵循 OpenAI 的格式（已成为事实标准）：

请求格式（≈ fetch 的 body）：
  {
    "model": "gpt-4",                    // 选择模型
    "messages": [                         // 对话历史
      {"role": "system", "content": "你是..."},
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好！"},
      {"role": "user", "content": "帮我写代码"}
    ],
    "temperature": 0.7,                   // 随机性 0~2
    "max_tokens": 1000,                   // 最大输出长度
    "stream": false                       // 是否流式输出
  }

响应格式（≈ fetch 的 response）：
  {
    "id": "chatcmpl-xxx",
    "choices": [{
      "message": {
        "role": "assistant",
        "content": "这是 AI 的回复..."
      },
      "finish_reason": "stop"
    }],
    "usage": {
      "prompt_tokens": 50,                // 输入消耗的 token
      "completion_tokens": 100,           // 输出消耗的 token
      "total_tokens": 150                 // 总计（按这个计费）
    }
  }

前端类比：
  model       ≈ API 的 endpoint / version
  messages    ≈ 请求的 body
  temperature ≈ 配置项 / options
  usage       ≈ API 的 rate limit 信息
""")


# ============================================================
# 2. 模拟 LLM API Client
# ============================================================

print("=" * 60)
print("2. 模拟 LLM API Client")
print("=" * 60)


@dataclass
class ChatMessage:
    """消息对象 ≈ { role, content }"""
    role: str       # "system" | "user" | "assistant"
    content: str
    
    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatCompletion:
    """API 响应对象"""
    id: str
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class MockLLMClient:
    """
    模拟 LLM API Client
    
    实际项目中用:
      from openai import OpenAI
      client = OpenAI(api_key="sk-...")
      
    或:
      from anthropic import Anthropic
      client = Anthropic(api_key="sk-ant-...")
    
    API 结构几乎一样，这里用模拟数据演示
    """
    
    def __init__(self, model: str = "mock-gpt-4"):
        self.model = model
        self._call_count = 0
    
    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> ChatCompletion:
        """
        发送聊天请求 ≈ fetch("/api/chat", { body: messages })
        
        实际代码:
          response = client.chat.completions.create(
              model="gpt-4",
              messages=[m.to_dict() for m in messages],
              temperature=temperature,
              max_tokens=max_tokens,
          )
        """
        self._call_count += 1
        
        # 模拟处理延迟
        time.sleep(0.1)
        
        # 模拟根据输入生成回复
        last_message = messages[-1].content if messages else ""
        response_content = self._generate_mock_response(last_message)
        
        # 模拟 token 计算
        prompt_tokens = sum(len(m.content) for m in messages) // 2
        completion_tokens = len(response_content) // 2
        
        return ChatCompletion(
            id=f"mock-{self._call_count}",
            content=response_content,
            finish_reason="stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    
    def chat_stream(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
    ) -> Generator[str, None, None]:
        """
        流式输出 ≈ Server-Sent Events (SSE)
        
        实际代码:
          stream = client.chat.completions.create(
              model="gpt-4",
              messages=[...],
              stream=True,
          )
          for chunk in stream:
              content = chunk.choices[0].delta.content
              if content:
                  print(content, end="")
        """
        last_message = messages[-1].content if messages else ""
        response = self._generate_mock_response(last_message)
        
        # 模拟逐字输出
        for char in response:
            time.sleep(0.02)  # 模拟网络延迟
            yield char
    
    def _generate_mock_response(self, user_input: str) -> str:
        """模拟 LLM 回复（实际项目中这是 LLM 做的）"""
        responses = {
            "你好": "你好！我是 AI 助手，有什么可以帮你的吗？",
            "python": "Python 是一门优雅的编程语言，特别适合 AI 和后端开发。你想了解哪方面？",
            "fastapi": "FastAPI 是 Python 最流行的现代 Web 框架，自带类型校验和自动文档。",
        }
        
        for key, response in responses.items():
            if key in user_input.lower():
                return response
        
        return f"收到你的消息：'{user_input[:50]}'。这是一个模拟回复，实际项目中会调用真实的 LLM API。"


# 使用模拟 Client
client = MockLLMClient()

# 简单对话
messages = [
    ChatMessage("system", "你是一个友好的 AI 助手，用中文回复。"),
    ChatMessage("user", "你好，介绍一下 Python"),
]

response = client.chat(messages)
print(f"模型回复: {response.content}")
print(f"Token 使用: {response.prompt_tokens} + {response.completion_tokens} = {response.total_tokens}")


# ============================================================
# 3. 流式输出 (Streaming)
# ============================================================

print("\n" + "=" * 60)
print("3. 流式输出 (Streaming)")
print("=" * 60)

print("""
流式输出 ≈ 前端的 Server-Sent Events (SSE) / ReadableStream

为什么需要流式？
  - LLM 生成文本需要几秒到几十秒
  - 不用流式 → 用户等很久才看到完整回复（≈ 白屏时间长）
  - 用流式 → 逐字显示，用户体验好（≈ 渐进式渲染）

前端接收流式响应：
  // JavaScript
  const response = await fetch("/api/chat", { body: ... })
  const reader = response.body.getReader()
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    const text = new TextDecoder().decode(value)
    appendToUI(text)  // 逐步更新 UI
  }
""")

# 演示流式输出
print("流式输出演示:")
print("  AI: ", end="", flush=True)

stream_messages = [
    ChatMessage("user", "你好"),
]

for char in client.chat_stream(stream_messages):
    print(char, end="", flush=True)
print("\n")


# ============================================================
# 4. Function Calling（函数调用）
# ============================================================

print("=" * 60)
print("4. Function Calling —— 让 LLM 调用你的代码")
print("=" * 60)

print("""
Function Calling ≈ 前端的事件处理 + 回调函数

普通对话：用户 → LLM → 文本回复
Function Calling：用户 → LLM → "我需要调用 xxx 函数" → 你执行函数 → 结果给 LLM → 最终回复

前端类比：
  ≈ React 的 useEffect + 外部 API 调用
  组件说"我需要数据" → 你调 API 获取 → 数据回来后渲染

实际场景：
  用户: "北京今天天气怎么样？"
  LLM: (我需要调用 get_weather 函数，参数是 city="北京")
  你的代码: get_weather("北京") → {"temp": 25, "weather": "晴"}
  LLM: "北京今天 25°C，晴天，适合出门。"
""")

# 模拟 Function Calling
def get_weather(city: str) -> dict:
    """模拟天气 API"""
    weathers = {
        "北京": {"temp": 25, "weather": "晴", "humidity": 40},
        "上海": {"temp": 28, "weather": "多云", "humidity": 65},
        "深圳": {"temp": 32, "weather": "雷阵雨", "humidity": 80},
    }
    return weathers.get(city, {"temp": 20, "weather": "未知", "humidity": 50})


def calculate(expression: str) -> float:
    """模拟计算器"""
    # 安全的数学计算（实际项目中要做安全校验）
    allowed = set("0123456789+-*/.() ")
    if all(c in allowed for c in expression):
        return eval(expression)
    return 0.0


# Function Calling 的定义格式（OpenAI 格式）
tools_definition = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如'北京'",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2 + 3 * 4'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

print("\n注册的工具 (Tools):")
for tool in tools_definition:
    func = tool["function"]
    print(f"  📌 {func['name']}: {func['description']}")

# 模拟 Function Calling 流程
print("\n--- 模拟 Function Calling 流程 ---")
print("用户: 北京今天天气怎么样？")
print("LLM 决定调用: get_weather(city='北京')")

weather = get_weather("北京")
print(f"函数返回: {weather}")
print(f"LLM 最终回复: 北京今天{weather['weather']}，气温{weather['temp']}°C，湿度{weather['humidity']}%。")


# ============================================================
# 5. 多轮对话管理
# ============================================================

print("\n" + "=" * 60)
print("5. 多轮对话管理")
print("=" * 60)


class ConversationManager:
    """
    对话管理器 ≈ 前端的状态管理 (Redux / Zustand)
    
    管理对话历史，控制上下文长度
    """
    
    def __init__(
        self,
        system_prompt: str = "",
        max_history: int = 20,
        max_tokens: int = 4000,
    ):
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.max_tokens = max_tokens
        self.history: list[ChatMessage] = []
    
    def add_user_message(self, content: str):
        """添加用户消息 ≈ dispatch(action)"""
        self.history.append(ChatMessage("user", content))
        self._trim_history()
    
    def add_assistant_message(self, content: str):
        """添加 AI 回复 ≈ reducer 更新 state"""
        self.history.append(ChatMessage("assistant", content))
        self._trim_history()
    
    def get_messages(self) -> list[ChatMessage]:
        """
        获取完整消息列表 ≈ useSelector(state)
        
        返回: [system_prompt] + history
        """
        messages = []
        if self.system_prompt:
            messages.append(ChatMessage("system", self.system_prompt))
        messages.extend(self.history)
        return messages
    
    def _trim_history(self):
        """
        裁剪历史 ≈ 前端的虚拟滚动，只保留可见部分
        
        LLM 有上下文窗口限制，不能无限传历史消息
        策略：保留最近的 N 轮对话
        """
        if len(self.history) > self.max_history:
            # 保留最近的消息
            self.history = self.history[-self.max_history:]
    
    def clear(self):
        """清空对话 ≈ 重置状态"""
        self.history = []
    
    def get_stats(self) -> dict:
        return {
            "total_messages": len(self.history),
            "user_messages": sum(1 for m in self.history if m.role == "user"),
            "assistant_messages": sum(1 for m in self.history if m.role == "assistant"),
            "estimated_tokens": sum(len(m.content) for m in self.history) // 2,
        }


# 演示多轮对话
conv = ConversationManager(
    system_prompt="你是一个 Python 编程助手，用简洁的中文回复。"
)

# 模拟多轮对话
conversations = [
    ("什么是 FastAPI？", "FastAPI 是 Python 的现代 Web 框架，自带类型校验和自动文档。"),
    ("它和 Flask 有什么区别？", "FastAPI 更快、自带异步支持和数据校验，Flask 更轻量但需要手动配置。"),
    ("给我一个简单的例子", "```python\nfrom fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\nasync def root():\n    return {'message': 'Hello'}\n```"),
]

print("模拟多轮对话:")
for user_msg, ai_reply in conversations:
    conv.add_user_message(user_msg)
    conv.add_assistant_message(ai_reply)
    print(f"  👤 {user_msg}")
    print(f"  🤖 {ai_reply[:60]}...")

print(f"\n对话统计: {conv.get_stats()}")
print(f"完整消息列表长度: {len(conv.get_messages())} 条 (含 system prompt)")


# ============================================================
# 6. 错误处理和最佳实践
# ============================================================

print("\n" + "=" * 60)
print("6. 错误处理和最佳实践")
print("=" * 60)

print("""
调用 LLM API 的常见问题和解决方案：

1. Rate Limiting（限流）
   ≈ 前端的 API 限流 / 429 Too Many Requests
   解决：指数退避重试 (Exponential Backoff)

2. Token 超限
   ≈ 前端的 payload 太大
   解决：裁剪历史消息、压缩 Prompt

3. 超时
   ≈ 前端的 fetch timeout
   解决：设置合理的 timeout，流式输出

4. 内容过滤
   ≈ 前端的 XSS 防护
   解决：处理被过滤的响应，提供降级方案

5. 成本控制
   ≈ 前端的 CDN 流量费用
   解决：缓存常见问题、选择合适的模型、限制 max_tokens
""")


# 重试机制示例
def retry_with_backoff(func, max_retries: int = 3, base_delay: float = 1.0):
    """
    指数退避重试
    
    ≈ 前端的 retry 逻辑：
    const fetchWithRetry = async (url, retries = 3) => {
      for (let i = 0; i < retries; i++) {
        try { return await fetch(url) }
        catch { await sleep(2 ** i * 1000) }
      }
    }
    """
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt) + random.random()
            print(f"  重试 {attempt + 1}/{max_retries}，等待 {delay:.1f}s... (错误: {e})")
            time.sleep(0.1)  # 演示用短延迟
    return None


print("\n重试机制演示:")
call_count = 0

def flaky_api_call():
    """模拟不稳定的 API"""
    global call_count
    call_count += 1
    if call_count < 3:
        raise ConnectionError("API 暂时不可用")
    return "成功！"

result = retry_with_backoff(flaky_api_call)
print(f"  最终结果: {result}")


# ============================================================
# 7. 主流 LLM API 对比
# ============================================================

print("\n" + "=" * 60)
print("7. 主流 LLM API 对比")
print("=" * 60)

print("""
┌──────────────┬──────────────┬──────────────┬──────────────┐
│  提供商       │  模型         │  特点         │  Python SDK  │
├──────────────┼──────────────┼──────────────┼──────────────┤
│  OpenAI      │  GPT-4o      │  综合最强      │  openai      │
│              │  GPT-4o-mini │  性价比高      │              │
├──────────────┼──────────────┼──────────────┼──────────────┤
│  Anthropic   │  Claude 4    │  长文本、安全  │  anthropic   │
│              │  Claude 3.5  │  代码能力强    │              │
├──────────────┼──────────────┼──────────────┼──────────────┤
│  Google      │  Gemini 2.5  │  多模态       │  google-     │
│              │              │  免费额度大    │  genai       │
├──────────────┼──────────────┼──────────────┼──────────────┤
│  DeepSeek    │  DeepSeek V3 │  开源、便宜    │  openai 兼容 │
│              │  DeepSeek R1 │  推理能力强    │              │
├──────────────┼──────────────┼──────────────┼──────────────┤
│  本地部署     │  Llama 3     │  免费、隐私    │  ollama      │
│              │  Qwen 2.5   │  中文能力强    │              │
└──────────────┴──────────────┴──────────────┴──────────────┘

入门建议：
  1. 先用 OpenAI 或 DeepSeek（API 格式通用）
  2. 开发时用便宜的模型（GPT-4o-mini / DeepSeek）
  3. 生产环境根据需求选择
  4. 本地开发可以用 Ollama 跑开源模型（免费）

所有这些 API 的调用方式几乎一样（OpenAI 兼容格式），
学会一个就会用所有的。
""")


print("\n✅ Day 5 - Part 4 完成！")
print("下一步: 05_ai_app_patterns.py —— AI 应用架构模式")
