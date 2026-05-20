"""
Day 6 - Part 4: FastAPI 集成

把前两个文件的 LLMClient + RAGService 包装成 HTTP API。
这样前端（或 curl、Postman）就能调用了。

前端类比：
  ≈ 把你的 React hook 包装成 REST API 暴露给其他客户端。
    只不过这里客户端是浏览器/手机 App。

本文件内容：
  1. FastAPI 应用搭建
  2. Pydantic 请求/响应模型
  3. 依赖注入（Dependency Injection）
  4. 流式响应（Server-Sent Events）
  5. CORS 跨域、错误处理

运行方式:
  uv add fastapi uvicorn scikit-learn numpy
  uv run uvicorn 04_fastapi_integration:app --reload
  打开 http://127.0.0.1:8000/docs

⚠️ 注意文件名含数字开头，uvicorn 路径可能需要写成模块形式
   或者复制到 app.py 再运行
"""

from contextlib import asynccontextmanager
from typing import Optional
import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# 动态 import 前面两个文件（因为文件名数字开头）
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module

_llm_module = import_module("02_llm_client")
_rag_module = import_module("03_rag_service")

Message = _llm_module.Message
LLMClient = _llm_module.LLMClient
create_llm_client = _llm_module.create_llm_client
RAGService = _rag_module.RAGService


# ============================================================
# 1. Pydantic 模型（≈ TypeScript interface）
# ============================================================

class DocumentCreateRequest(BaseModel):
    """上传文档请求"""
    title: str = Field(..., min_length=1, max_length=200, description="文档标题")
    content: str = Field(..., min_length=1, description="文档内容")
    metadata: Optional[dict] = Field(None, description="可选元数据")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "title": "FastAPI 简介",
                "content": "FastAPI 是一个现代、快速的 Python Web 框架...",
                "metadata": {"tag": "python"},
            }]
        }
    }


class DocumentCreateResponse(BaseModel):
    document_id: str
    chunks: int


class ChatRequest(BaseModel):
    """对话请求"""
    question: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(3, ge=1, le=10, description="检索文档数")
    temperature: float = Field(0.3, ge=0, le=2, description="LLM 随机性")


class SourceInfo(BaseModel):
    rank: int
    document_id: str
    document_title: str
    position: int
    score: float
    preview: str


class ChatResponse(BaseModel):
    """对话响应"""
    answer: str
    sources: list[SourceInfo]
    model: str
    tokens: dict


class StatsResponse(BaseModel):
    total_chunks: int


# ============================================================
# 2. 应用状态（全局单例 —— 生产环境用依赖注入更好）
# ============================================================

class AppState:
    """持有应用级别的单例对象"""
    rag: Optional[RAGService] = None
    llm: Optional[LLMClient] = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期钩子
    ≈ 前端的 useEffect(() => { init(); return cleanup }, [])

    启动时：创建单例（比每次请求都新建便宜）
    关闭时：清理资源（数据库连接、文件句柄等）
    """
    # 启动
    print("🚀 应用启动，初始化 LLM + RAG...")
    state.llm = create_llm_client()  # 从环境变量读取
    state.rag = RAGService()

    # 预置一点示例文档，方便体验
    _seed_demo_docs(state.rag)
    print(f"✅ 初始化完成 | LLM: {state.llm} | {state.rag.stats()}")

    yield  # 应用运行中

    # 关闭
    print("👋 应用关闭")


def _seed_demo_docs(rag: RAGService) -> None:
    """预置演示文档"""
    demo_docs = [
        ("FastAPI 介绍",
         "FastAPI 是一个现代 Python Web 框架，基于 Starlette 和 Pydantic。"
         "它支持异步编程（async/await），自带自动 API 文档生成（Swagger UI）。"
         "性能对标 Node.js 和 Go，是构建 API 的绝佳选择。"),
        ("Python 异步",
         "Python 通过 asyncio 和 async/await 语法支持异步编程。"
         "async def 定义协程，await 暂停协程等待结果。"
         "适合 IO 密集型任务，比如 HTTP 调用、数据库读写。"),
        ("RAG 简介",
         "RAG 是 Retrieval-Augmented Generation 的缩写，即检索增强生成。"
         "流程：用户提问 → 从知识库检索相关文档 → 把文档作为上下文给 LLM → LLM 生成答案。"
         "解决了 LLM 知识过时、缺少私有数据、容易幻觉的问题。"),
    ]
    for title, content in demo_docs:
        rag.add_document(title=title, content=content)


# ============================================================
# 3. 依赖注入
# ============================================================
#
# 前端类比：
#   ≈ React Context：组件通过 useContext 拿到共享对象
#   这里路由通过 Depends 拿到 RAG 和 LLM


def get_rag() -> RAGService:
    if state.rag is None:
        raise RuntimeError("RAG 服务未初始化")
    return state.rag


def get_llm() -> LLMClient:
    if state.llm is None:
        raise RuntimeError("LLM 客户端未初始化")
    return state.llm


# ============================================================
# 4. FastAPI 应用
# ============================================================

app = FastAPI(
    title="个人知识库问答机器人",
    description="Day 6 项目：FastAPI + RAG + LLM",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS：允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境改成具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# 健康检查
# ------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


# ------------------------------------------------------------
# 文档管理
# ------------------------------------------------------------

@app.post(
    "/documents",
    response_model=DocumentCreateResponse,
    status_code=201,
    tags=["文档"],
)
async def create_document(
    req: DocumentCreateRequest,
    rag: RAGService = Depends(get_rag),
):
    """上传文档到知识库"""
    result = rag.add_document(
        title=req.title,
        content=req.content,
        metadata=req.metadata,
    )
    return result


@app.delete("/documents/{document_id}", tags=["文档"])
async def delete_document(
    document_id: str,
    rag: RAGService = Depends(get_rag),
):
    """删除文档"""
    deleted = rag.remove_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"document_id": document_id, "deleted_chunks": deleted}


@app.get("/stats", response_model=StatsResponse, tags=["文档"])
async def stats(rag: RAGService = Depends(get_rag)):
    """查看知识库统计"""
    return rag.stats()


# ------------------------------------------------------------
# 对话接口
# ------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse, tags=["对话"])
async def chat(
    req: ChatRequest,
    rag: RAGService = Depends(get_rag),
    llm: LLMClient = Depends(get_llm),
):
    """
    RAG 问答（非流式，一次返回完整答案）

    试试：
      curl -X POST http://127.0.0.1:8000/chat \\
        -H "Content-Type: application/json" \\
        -d '{"question":"FastAPI 支持异步吗？"}'
    """
    # 检索 + 构建 Prompt
    rag_result = rag.query(req.question, top_k=req.top_k)

    # 调 LLM
    messages = [
        Message(role="system", content=rag_result.system_prompt),
        Message(role="user", content=rag_result.user_prompt),
    ]
    llm_response = llm.chat(messages, temperature=req.temperature)

    return ChatResponse(
        answer=llm_response.content,
        sources=rag_result.sources,
        model=llm_response.model,
        tokens={
            "input": llm_response.input_tokens,
            "output": llm_response.output_tokens,
            "total": llm_response.total_tokens,
        },
    )


@app.post("/chat/stream", tags=["对话"])
async def chat_stream(
    req: ChatRequest,
    rag: RAGService = Depends(get_rag),
    llm: LLMClient = Depends(get_llm),
):
    """
    流式问答（Server-Sent Events）

    响应格式（每行一个 JSON）：
      data: {"type":"sources","data":[...]}
      data: {"type":"token","data":"你"}
      data: {"type":"token","data":"好"}
      data: {"type":"done"}

    前端接收：
      const eventSource = new EventSource("/chat/stream?...")
      eventSource.onmessage = (e) => {
        const msg = JSON.parse(e.data)
        if (msg.type === "token") appendToUI(msg.data)
      }
    """
    rag_result = rag.query(req.question, top_k=req.top_k)
    messages = [
        Message(role="system", content=rag_result.system_prompt),
        Message(role="user", content=rag_result.user_prompt),
    ]

    def _event_generator():
        # 先把来源发出去
        yield _sse({"type": "sources", "data": rag_result.sources})

        # 流式 token
        for token in llm.chat_stream(messages, temperature=req.temperature):
            yield _sse({"type": "token", "data": token})

        # 结束标识
        yield _sse({"type": "done"})

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )


def _sse(data: dict) -> str:
    """封装成 SSE 格式"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------
# 全局错误处理
# ------------------------------------------------------------

from fastapi import Request
from fastapi.responses import JSONResponse


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """业务异常 → 400"""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


# ============================================================
# 5. 启动提示
# ============================================================

if __name__ == "__main__":
    print(__doc__)
    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
启动方式（由于文件名以数字开头，推荐把此文件复制为 app.py）:

  cp 04_fastapi_integration.py app.py
  uv run uvicorn app:app --reload

或者直接运行（仅适用于相对 import 的场景）:

  uv run python -m uvicorn 04_fastapi_integration:app --reload

启动后访问：
  http://127.0.0.1:8000/docs   交互式 API 文档（自动生成）
  http://127.0.0.1:8000/chat   POST 请求测试对话

尝试这些 curl:
  curl -X POST http://127.0.0.1:8000/chat \\
    -H "Content-Type: application/json" \\
    -d '{"question":"什么是 RAG？"}' | python -m json.tool

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
