"""
Day 6 - Part 2: LLM 客户端封装

工程实践的核心：面向接口编程。
今天我们封装一个统一的 LLM 客户端，支持多个提供商。

前端类比：
  ≈ 你封装过 axios / fetch wrapper 吗？
    统一的错误处理、拦截器、换 base_url 不改业务代码。
  这里做的是同样的事情，只不过对象是 LLM API。

本文件内容：
  1. 抽象基类（定义接口）
  2. Mock Client（不依赖网络，本地测试用）
  3. OpenAI-Compatible Client（支持 OpenAI / DeepSeek / Ollama）
  4. 工厂函数 + 配置驱动
  5. 重试、错误处理

运行方式: python 02_llm_client.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Optional
import time
import random
import os


# ============================================================
# 1. 数据模型（Pydantic/dataclass）
# ============================================================

@dataclass
class Message:
    """对话消息 ≈ { role, content }"""
    role: str
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatResponse:
    """LLM 响应"""
    content: str
    model: str
    finish_reason: str = "stop"
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ============================================================
# 2. 抽象基类 —— 定义契约
# ============================================================
#
# 前端类比：
#   interface LLMClient {
#     chat(messages: Message[], options?: ChatOptions): Promise<ChatResponse>
#     chatStream(messages: Message[], options?: ChatOptions): AsyncIterable<string>
#   }
#
# Python 用 ABC (Abstract Base Class) 实现接口


class LLMClient(ABC):
    """
    LLM 客户端抽象基类
    所有具体实现都要继承这个类，保证接口一致
    """

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.config = kwargs

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> ChatResponse:
        """同步对话 —— 一次返回完整响应"""
        ...

    @abstractmethod
    def chat_stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> Iterator[str]:
        """流式对话 —— 逐字返回"""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"


# ============================================================
# 3. MockLLMClient —— 测试和开发用
# ============================================================
#
# 为什么需要 Mock？
# - 本地开发不依赖网络和 API Key
# - 单元测试要快、要确定
# - 演示教学用
#
# 前端类比：
#   MSW (Mock Service Worker) / msw


class MockLLMClient(LLMClient):
    """
    Mock LLM 客户端 —— 用规则生成回复，不调用真实 API

    适用场景：
    - 开发调试
    - 单元测试
    - 演示教学
    """

    # 简单的关键词 → 回复映射
    _RESPONSES = {
        "你好": "你好！我是 AI 助手，有什么可以帮你？",
        "python": "Python 是一门优雅的高级语言，特别适合 AI 和后端开发。",
        "fastapi": "FastAPI 是 Python 最流行的现代 Web 框架，自带类型校验和自动文档。",
        "rag": "RAG（检索增强生成）是当前最实用的 LLM 应用模式。",
    }

    def __init__(self, model: str = "mock-model", delay: float = 0.01):
        super().__init__(model)
        self.delay = delay  # 模拟网络延迟

    def _generate_reply(self, messages: list[Message]) -> str:
        """根据最后一条用户消息生成回复"""
        if not messages:
            return "没有收到消息。"
        last = messages[-1].content.lower()
        for keyword, reply in self._RESPONSES.items():
            if keyword in last:
                return reply
        return f"[Mock回复] 你说的是：{messages[-1].content[:50]}"

    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> ChatResponse:
        time.sleep(self.delay)
        content = self._generate_reply(messages)
        return ChatResponse(
            content=content,
            model=self.model,
            input_tokens=sum(len(m.content) for m in messages) // 2,
            output_tokens=len(content) // 2,
        )

    def chat_stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> Iterator[str]:
        content = self._generate_reply(messages)
        for char in content:
            time.sleep(self.delay)
            yield char


# ============================================================
# 4. OpenAI-Compatible Client
# ============================================================
#
# OpenAI 的 API 格式已经成为事实标准，
# DeepSeek、Ollama、Together AI 等都兼容这个格式。
# 只要换 base_url 和 api_key 就能切换。
#
# 本文件为了不强依赖 openai 包，用 httpx 手写 HTTP 调用。
# 实际生产中推荐用 openai SDK：
#   from openai import OpenAI
#   client = OpenAI(api_key="sk-...", base_url="...")


class OpenAICompatibleClient(LLMClient):
    """
    OpenAI 兼容格式的 LLM 客户端

    支持：OpenAI、DeepSeek、Ollama、Together AI 等
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        super().__init__(model)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _retry(self, func, *args, **kwargs):
        """指数退避重试 ≈ 前端的 retry-axios"""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = (2 ** attempt) + random.random()
                    print(f"  [重试 {attempt + 1}/{self.max_retries}] {e}，等待 {delay:.1f}s")
                    time.sleep(min(delay, 10))
        raise last_error

    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> ChatResponse:
        """调用 /v1/chat/completions"""
        try:
            import httpx
        except ImportError:
            raise ImportError("请先安装 httpx: uv add httpx")

        def _call():
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json={
                        "model": self.model,
                        "messages": [m.to_dict() for m in messages],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                return resp.json()

        data = self._retry(_call)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return ChatResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.model),
            finish_reason=choice.get("finish_reason", "stop"),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    def chat_stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> Iterator[str]:
        """
        流式调用 —— Server-Sent Events (SSE)

        OpenAI 的流式响应格式：
          data: {"choices":[{"delta":{"content":"你"}}]}
          data: {"choices":[{"delta":{"content":"好"}}]}
          data: [DONE]
        """
        try:
            import httpx
        except ImportError:
            raise ImportError("请先安装 httpx: uv add httpx")

        import json

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "messages": [m.to_dict() for m in messages],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]  # 去掉 "data: " 前缀
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue


# ============================================================
# 5. 工厂函数 —— 根据配置创建客户端
# ============================================================
#
# 前端类比：
#   const apiClient = createApiClient({ env: process.env.API_ENV })
#
# 好处：业务代码不关心用的是哪个提供商


def create_llm_client(provider: Optional[str] = None) -> LLMClient:
    """
    根据环境变量或参数创建 LLM 客户端

    环境变量：
      LLM_PROVIDER   mock / openai / deepseek / ollama
      LLM_MODEL      模型名称
      LLM_API_KEY    API Key
      LLM_BASE_URL   （可选）API 地址
    """
    provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()

    if provider == "mock":
        model = os.getenv("LLM_MODEL", "mock-gpt-4")
        return MockLLMClient(model=model)

    if provider == "openai":
        return OpenAICompatibleClient(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        )

    if provider == "deepseek":
        return OpenAICompatibleClient(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        )

    if provider == "ollama":
        return OpenAICompatibleClient(
            model=os.getenv("LLM_MODEL", "llama3"),
            api_key="ollama",  # Ollama 不校验 key
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        )

    raise ValueError(f"不支持的 LLM provider: {provider}")


# ============================================================
# 6. 演示
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Mock LLM Client 演示")
    print("=" * 60)

    client = create_llm_client("mock")
    print(f"创建客户端: {client}")

    # 同步调用
    print("\n--- 同步调用 ---")
    messages = [
        Message(role="system", content="你是一个友好的 AI 助手"),
        Message(role="user", content="你好，介绍一下 RAG"),
    ]
    response = client.chat(messages)
    print(f"回复: {response.content}")
    print(f"Token: 输入 {response.input_tokens} + 输出 {response.output_tokens} = {response.total_tokens}")

    # 流式调用
    print("\n--- 流式调用 ---")
    print("AI: ", end="", flush=True)
    for char in client.chat_stream([Message("user", "什么是 fastapi")]):
        print(char, end="", flush=True)
    print()

    # 切换提供商（演示用）
    print("\n--- 切换提供商 ---")
    print("只需要改环境变量，业务代码不用改：")
    print("  export LLM_PROVIDER=deepseek")
    print("  export LLM_API_KEY=sk-xxx")
    print("  → 自动切换到 DeepSeek")

    print("\n✅ Day 6 - Part 2 完成！")
    print("下一步: 03_rag_service.py —— 构建 RAG 服务层")
