# Day 6: 第一个 AI 应用 —— 个人知识库问答机器人

前 5 天学的所有东西，今天都会用到：
Python、FastAPI、数据库思维、ML 概念、Prompt、Embedding、RAG、LLM API。

## 项目目标

构建一个可以运行、可以部署的 RAG 问答系统：
- 上传你的文档（MD、TXT、笔记）
- 用自然语言提问
- AI 基于你的文档回答，标注来源
- 流式返回（打字机效果）
- 支持 Mock / OpenAI / DeepSeek / Ollama，随时切换

## 文件清单

| 文件 | 内容 | 用途 |
|------|------|------|
| `01_project_architecture.py` | 架构设计、需求、选型 | 理论课 |
| `02_llm_client.py` | LLMClient 抽象 + 多 Provider | 基础设施 |
| `03_rag_service.py` | TextSplitter + VectorStore + RAGService | 业务服务 |
| `04_fastapi_integration.py` | FastAPI 路由 + SSE 流式 | API 层 |
| `05_mini_project.py` | 合并版，可独立运行、可 Docker 部署 | 项目成品 |
| `06_exercises.py` | 5 道扩展练习（会话/缓存/安全/混合搜索/SSE） | 巩固 |
| `cheatsheet.md` | 速查表 | 参考 |
| `Dockerfile` + `docker-compose.yml` | 容器化 | 部署 |

## 快速开始

### 方式 1：本地运行（最快）

```bash
# 安装依赖
pip install fastapi uvicorn scikit-learn numpy httpx pydantic

# 启动（默认用 Mock LLM，不需要 API Key）
python 05_mini_project.py

# 或用 uvicorn
uvicorn 05_mini_project:app --reload
```

然后打开 http://127.0.0.1:8000/docs，在 Swagger UI 里试用接口。

### 方式 2：用真实 LLM

```bash
# DeepSeek
export LLM_PROVIDER=deepseek
export LLM_API_KEY=sk-xxx
python 05_mini_project.py

# OpenAI
export LLM_PROVIDER=openai
export LLM_API_KEY=sk-xxx
export LLM_MODEL=gpt-4o-mini
python 05_mini_project.py

# 本地 Ollama
export LLM_PROVIDER=ollama
export LLM_MODEL=llama3
python 05_mini_project.py
```

### 方式 3：Docker 部署

```bash
# 先把文件重命名为 app.py 方便 Docker 使用
cp 05_mini_project.py app.py

# 构建 + 启动
docker compose up --build

# 带真实 LLM
LLM_PROVIDER=deepseek LLM_API_KEY=sk-xxx docker compose up --build
```

## API 测试

### 上传文档

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{
    "title": "我的笔记",
    "content": "Python 是一门动态类型的解释型语言，设计哲学强调代码可读性。"
  }'
```

### 同步问答

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"什么是 RAG？","top_k":3}' | python -m json.tool
```

返回：
```json
{
  "answer": "...",
  "sources": [
    {"rank":1, "document_title":"RAG 简介", "score":0.75, "preview":"..."}
  ],
  "model": "mock-gpt",
  "tokens": {"input": 50, "output": 30, "total": 80}
}
```

### 流式问答

```bash
curl -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"FastAPI 支持异步吗？"}' -N
```

响应：
```
data: {"type":"sources","data":[...]}
data: {"type":"token","data":"根"}
data: {"type":"token","data":"据"}
...
data: {"type":"done"}
```

## 前端接入示例

```javascript
// 同步请求
const res = await fetch("http://127.0.0.1:8000/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "什么是 RAG？" }),
});
const { answer, sources } = await res.json();

// 流式请求
const res = await fetch("http://127.0.0.1:8000/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "什么是 RAG？" }),
});
const reader = res.body.getReader();
const decoder = new TextDecoder();
let buf = "";
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  buf += decoder.decode(value, { stream: true });
  for (const line of buf.split("\n\n")) {
    if (!line.startsWith("data: ")) continue;
    const payload = line.slice(6);
    if (payload === "[DONE]") continue;
    const msg = JSON.parse(payload);
    if (msg.type === "token") appendToUI(msg.data);
  }
  buf = buf.split("\n\n").pop() ?? "";
}
```

## 架构亮点

1. **接口隔离**：业务代码面向 `LLMClient` 接口编程，不关心底层是哪家
2. **依赖注入**：通过 FastAPI 的 `Depends` 管理服务实例，方便测试
3. **流式优先**：生产环境必备，改善用户体验
4. **错误降级**：LLM 失败时返回友好错误，不让整个应用挂
5. **可容器化**：Dockerfile + docker-compose.yml 一键部署

## 下一步

- 做 Day 7 的复盘练习，巩固第一阶段所有知识
- 把这个项目换成真正的 Embedding（OpenAI / BGE）
- 把向量存储换成 ChromaDB 或 pgvector
- 做个前端（Next.js / Vite + React）跑起来
- 进入 Phase 2：LLM 核心技能进阶
