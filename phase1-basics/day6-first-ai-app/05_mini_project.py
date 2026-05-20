"""
Day 6 - Part 5: 迷你项目 —— 个人知识库问答机器人（可独立运行版）

把前 4 个文件的内容整合到一个文件里，
去掉动态 import，方便你直接运行和部署。

前端类比：
  ≈ 把 src/ 下所有代码打包成一个 bundle.js
    实际项目中会按模块组织，这里为了方便学习合并展示。

运行方式：
  # 1. 安装依赖
  uv add fastapi uvicorn scikit-learn numpy httpx python-multipart

  # 2. 启动
  uv run uvicorn 05_mini_project:app --reload
    # 或把本文件重命名为 app.py 后执行：
    # uv run uvicorn app:app --reload

  # 3. 浏览器打开
  http://127.0.0.1:8000/docs

环境变量（可选，默认用 mock）：
  LLM_PROVIDER=deepseek
  LLM_API_KEY=sk-xxx
  LLM_MODEL=deepseek-chat
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional
import json
import os
import time
import uuid

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# ========   一、LLM 客户端（简化版，合并了 Part 2）  ========
# ============================================================

@dataclass
class Message:
    role: str
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMChatResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMClient(ABC):
    def __init__(self, model: str):
        self.model = model

    @abstractmethod
    def chat(self, messages: list[Message], temperature: float = 0.3) -> LLMChatResponse: ...

    @abstractmethod
    def chat_stream(self, messages: list[Message], temperature: float = 0.3) -> Iterator[str]: ...


class MockLLMClient(LLMClient):
    """不需要网络的假 LLM，用来演示"""

    def _reply(self, messages: list[Message]) -> str:
        # 从 user prompt 里提取「用户问题」，套个模板返回
        last = messages[-1].content if messages else ""
        question = last.split("## 用户问题", 1)[-1].split("## 回答", 1)[0].strip()
        # 从 prompt 里提取第一个"来自《xxx》"作为来源提示
        source_hint = "参考资料"
        if "来自《" in last:
            start = last.index("来自《") + 3
            end = last.index("》", start)
            source_hint = last[start:end]
        return (
            f"根据《{source_hint}》的内容，关于「{question or '你的问题'}」，"
            f"简要回答：这里是 Mock LLM 返回的示例答案，实际使用请配置真实的 LLM 提供商。[1]"
        )

    def chat(self, messages: list[Message], temperature: float = 0.3) -> LLMChatResponse:
        time.sleep(0.05)
        content = self._reply(messages)
        return LLMChatResponse(
            content=content,
            model=self.model,
            input_tokens=sum(len(m.content) for m in messages) // 2,
            output_tokens=len(content) // 2,
        )

    def chat_stream(self, messages: list[Message], temperature: float = 0.3) -> Iterator[str]:
        for char in self._reply(messages):
            time.sleep(0.01)
            yield char


class OpenAICompatibleClient(LLMClient):
    """支持 OpenAI、DeepSeek、Ollama 等任何 OpenAI 兼容接口"""

    def __init__(self, model: str, api_key: str, base_url: str):
        super().__init__(model)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, messages: list[Message], temperature: float = 0.3) -> LLMChatResponse:
        import httpx
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "messages": [m.to_dict() for m in messages],
                    "temperature": temperature,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        return LLMChatResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    def chat_stream(self, messages: list[Message], temperature: float = 0.3) -> Iterator[str]:
        import httpx
        with httpx.Client(timeout=60.0) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "messages": [m.to_dict() for m in messages],
                    "temperature": temperature,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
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


def create_llm_client() -> LLMClient:
    provider = os.getenv("LLM_PROVIDER", "mock").lower()

    if provider == "mock":
        return MockLLMClient(model="mock-gpt")

    providers = {
        "openai": ("gpt-4o-mini", "https://api.openai.com/v1"),
        "deepseek": ("deepseek-chat", "https://api.deepseek.com/v1"),
        "ollama": ("llama3", "http://localhost:11434/v1"),
    }

    if provider not in providers:
        raise ValueError(f"不支持的 provider: {provider}")

    default_model, default_url = providers[provider]
    return OpenAICompatibleClient(
        model=os.getenv("LLM_MODEL", default_model),
        api_key=os.getenv("LLM_API_KEY", "ollama" if provider == "ollama" else ""),
        base_url=os.getenv("LLM_BASE_URL", default_url),
    )


# ============================================================
# ========   二、RAG 服务（简化版，合并了 Part 3）   ========
# ============================================================

@dataclass
class Document:
    id: str
    title: str
    content: str


@dataclass
class Chunk:
    id: str
    document_id: str
    content: str
    position: int
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


class TextSplitter:
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text] if text else []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            window = text[start:end]
            split_at = end
            for sep in ["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ",", "，"]:
                idx = window.rfind(sep)
                if idx > 0:
                    split_at = start + idx + len(sep)
                    break

            chunks.append(text[start:split_at].strip())
            start = max(split_at - self.chunk_overlap, start + 1)

        return [c for c in chunks if c]


class InMemoryVectorStore:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._vectors = None
        self._dirty = True

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)
        self._dirty = True

    def _build(self):
        if not self._chunks:
            self._vectors = None
        else:
            self._vectorizer = TfidfVectorizer()
            self._vectors = self._vectorizer.fit_transform([c.content for c in self._chunks])
        self._dirty = False

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if self._dirty:
            self._build()
        if not self._chunks or self._vectorizer is None:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._vectors)[0]
        top_indices = scores.argsort()[::-1][:top_k]

        return [
            RetrievalResult(chunk=self._chunks[i], score=float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    def delete_by_document(self, document_id: str) -> int:
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.document_id != document_id]
        deleted = before - len(self._chunks)
        if deleted:
            self._dirty = True
        return deleted

    def count(self) -> int:
        return len(self._chunks)


RAG_SYSTEM_PROMPT = """你是一个专业的知识库助手。请严格根据「参考资料」回答用户问题。

规则：
1. 只用参考资料中的信息，不要编造。
2. 如果参考资料中没有相关信息，告诉用户「根据现有资料无法回答」。
3. 回答简洁、准确，末尾用 [1][2] 标注引用来源。"""


def build_user_prompt(question: str, results: list[RetrievalResult]) -> str:
    if not results:
        context = "（无相关参考资料）"
    else:
        parts = []
        for i, r in enumerate(results, 1):
            title = r.chunk.metadata.get("document_title", "未命名")
            parts.append(f"[{i}] 来自《{title}》\n{r.chunk.content}")
        context = "\n\n".join(parts)
    return f"## 参考资料\n{context}\n\n## 用户问题\n{question}\n\n## 回答\n"


class RAGService:
    def __init__(self):
        self.store = InMemoryVectorStore()
        self.splitter = TextSplitter()

    def add_document(self, title: str, content: str) -> dict:
        doc = Document(id=str(uuid.uuid4())[:8], title=title, content=content)
        chunks = [
            Chunk(
                id=f"{doc.id}-{i}",
                document_id=doc.id,
                content=text,
                position=i,
                metadata={"document_title": doc.title},
            )
            for i, text in enumerate(self.splitter.split(doc.content))
        ]
        self.store.add(chunks)
        return {"document_id": doc.id, "title": doc.title, "chunks": len(chunks)}

    def remove_document(self, document_id: str) -> int:
        return self.store.delete_by_document(document_id)

    def query(self, question: str, top_k: int = 3) -> dict:
        results = self.store.search(question, top_k=top_k)
        return {
            "system_prompt": RAG_SYSTEM_PROMPT,
            "user_prompt": build_user_prompt(question, results),
            "sources": [
                {
                    "rank": i + 1,
                    "document_id": r.chunk.document_id,
                    "document_title": r.chunk.metadata.get("document_title", ""),
                    "score": round(r.score, 3),
                    "preview": r.chunk.content[:80],
                }
                for i, r in enumerate(results)
            ],
        }

    def stats(self) -> dict:
        return {"total_chunks": self.store.count()}


# ============================================================
# ========   三、FastAPI 应用（合并了 Part 4）      ========
# ============================================================

class DocumentCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(3, ge=1, le=10)
    temperature: float = Field(0.3, ge=0, le=2)


class _AppState:
    llm: Optional[LLMClient] = None
    rag: Optional[RAGService] = None


state = _AppState()


DEMO_DOCS = [
    (
        "FastAPI 介绍",
        "FastAPI 是一个现代 Python Web 框架，基于 Starlette 和 Pydantic 构建。"
        "它支持 async/await 异步编程，自带 Swagger UI 自动文档，性能对标 Node.js 和 Go。"
        "FastAPI 使用 Python 类型提示进行数据校验和序列化。",
    ),
    (
        "RAG 简介",
        "RAG 是 Retrieval-Augmented Generation 的缩写，中文叫检索增强生成。"
        "RAG 的核心流程：用户提问 → 从知识库检索相关文档 → 把文档作为上下文给 LLM → LLM 生成答案。"
        "RAG 解决了 LLM 知识过时、缺少私有数据、容易幻觉的问题，是当前最实用的 LLM 应用模式。",
    ),
    (
        "Python 异步",
        "Python 的异步编程基于 asyncio 和 async/await 语法。"
        "用 async def 定义协程函数，用 await 等待异步操作。"
        "asyncio.gather 可以并发执行多个协程，提升 IO 密集任务的性能。",
    ),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.llm = create_llm_client()
    state.rag = RAGService()
    for title, content in DEMO_DOCS:
        state.rag.add_document(title=title, content=content)
    print(f"✅ 启动完成 | LLM: {state.llm.__class__.__name__}({state.llm.model}) | {state.rag.stats()}")
    yield
    print("👋 应用关闭")


app = FastAPI(
    title="个人知识库问答机器人",
    description="Day 6 迷你项目：FastAPI + RAG + LLM",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_rag() -> RAGService:
    if state.rag is None:
        raise HTTPException(status_code=503, detail="服务未就绪")
    return state.rag


def get_llm() -> LLMClient:
    if state.llm is None:
        raise HTTPException(status_code=503, detail="LLM 未就绪")
    return state.llm


# ------------------------------------------------------------
# 路由
# ------------------------------------------------------------

@app.get("/health", tags=["系统"])
async def health():
    return {"status": "ok"}


@app.get("/stats", tags=["系统"])
async def stats(rag: RAGService = Depends(get_rag)):
    return rag.stats()


@app.post("/documents", status_code=201, tags=["文档"])
async def create_document(
    req: DocumentCreateRequest,
    rag: RAGService = Depends(get_rag),
):
    return rag.add_document(title=req.title, content=req.content)


@app.delete("/documents/{document_id}", tags=["文档"])
async def delete_document(document_id: str, rag: RAGService = Depends(get_rag)):
    deleted = rag.remove_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"document_id": document_id, "deleted_chunks": deleted}


@app.post("/chat", tags=["对话"])
async def chat(
    req: ChatRequest,
    rag: RAGService = Depends(get_rag),
    llm: LLMClient = Depends(get_llm),
):
    """同步 RAG 问答"""
    rag_result = rag.query(req.question, top_k=req.top_k)
    messages = [
        Message(role="system", content=rag_result["system_prompt"]),
        Message(role="user", content=rag_result["user_prompt"]),
    ]
    llm_resp = llm.chat(messages, temperature=req.temperature)
    return {
        "answer": llm_resp.content,
        "sources": rag_result["sources"],
        "model": llm_resp.model,
        "tokens": {
            "input": llm_resp.input_tokens,
            "output": llm_resp.output_tokens,
            "total": llm_resp.total_tokens,
        },
    }


@app.post("/chat/stream", tags=["对话"])
async def chat_stream(
    req: ChatRequest,
    rag: RAGService = Depends(get_rag),
    llm: LLMClient = Depends(get_llm),
):
    """流式 RAG 问答（Server-Sent Events）"""
    rag_result = rag.query(req.question, top_k=req.top_k)
    messages = [
        Message(role="system", content=rag_result["system_prompt"]),
        Message(role="user", content=rag_result["user_prompt"]),
    ]

    def _gen():
        yield _sse({"type": "sources", "data": rag_result["sources"]})
        for token in llm.chat_stream(messages, temperature=req.temperature):
            yield _sse({"type": "token", "data": token})
        yield _sse({"type": "done"})

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ============================================================
# 本地启动（方便调试）
# ============================================================

if __name__ == "__main__":
    import uvicorn

    print("""
🚀 启动个人知识库问答机器人

默认使用 Mock LLM（无需 API Key）。
如需使用真实 LLM，设置环境变量后再启动：
  export LLM_PROVIDER=deepseek
  export LLM_API_KEY=sk-xxx

打开浏览器访问：http://127.0.0.1:8000/docs
""")
    uvicorn.run(app, host="127.0.0.1", port=8000)
