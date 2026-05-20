# Day 6 AI 应用工程速查表

## 分层架构模板

```
app/
├── api/             FastAPI 路由（HTTP 层）
├── services/        业务服务（编排）
├── infrastructure/  基础设施（LLM/DB/向量存储）
├── models/          Pydantic + SQLAlchemy
└── main.py          应用入口
```

**依赖方向**：API → Services → Infrastructure，下层不依赖上层。

## LLMClient 抽象模板

```python
from abc import ABC, abstractmethod

class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages, temperature=0.7): ...

    @abstractmethod
    def chat_stream(self, messages, temperature=0.7): ...
```

切换 Provider 只需改环境变量，业务代码不动。

## OpenAI 兼容接口

| Provider | base_url | 备注 |
|----------|----------|------|
| OpenAI | https://api.openai.com/v1 | 原版 |
| DeepSeek | https://api.deepseek.com/v1 | 国产便宜 |
| Ollama | http://localhost:11434/v1 | 本地免费 |
| Together AI | https://api.together.xyz/v1 | 开源模型 |
| 通义千问 | https://dashscope.aliyuncs.com/compatible-mode/v1 | 阿里云 |

## FastAPI 流式响应（SSE）

```python
from fastapi.responses import StreamingResponse
import json

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    def gen():
        yield sse({"type": "sources", "data": sources})
        for token in llm.chat_stream(messages):
            yield sse({"type": "token", "data": token})
        yield sse({"type": "done"})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )
```

## 前端接收 SSE

```javascript
const res = await fetch("/chat/stream", { method: "POST", body: JSON.stringify(req) });
const reader = res.body.getReader();
const decoder = new TextDecoder();
let buf = "";
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  buf += decoder.decode(value, { stream: true });
  const parts = buf.split("\n\n");
  buf = parts.pop() ?? "";
  for (const part of parts) {
    if (!part.startsWith("data: ")) continue;
    const msg = JSON.parse(part.slice(6));
    if (msg.type === "token") append(msg.data);
  }
}
```

## 文本分块策略

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| chunk_size | 200-500 tokens（≈ 300-800 字符） | 太大噪声多，太小上下文丢失 |
| chunk_overlap | chunk_size 的 10-20% | 保持边界信息连续 |
| 切分点优先级 | `\n\n` > `\n` > 句号 > 逗号 > 强制 | 优先在语义边界切 |

## FastAPI 依赖注入模式

```python
# 定义依赖
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(token: str = Header(...)) -> User:
    return decode_token(token)

# 使用依赖
@app.get("/items")
def list_items(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
): ...
```

好处：逻辑解耦、方便 mock 测试、可组合。

## lifespan 生命周期

```python
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时执行
    state.llm = create_llm_client()
    state.db = await create_db_pool()
    yield
    # 关闭时执行
    await state.db.close()

app = FastAPI(lifespan=lifespan)
```

## 会话管理（多轮对话）

核心思路：
1. 用 `session_id` 区分不同用户
2. 每次请求带上 session_id，服务端保存最近 N 轮消息
3. 超出长度自动裁剪（保留 system prompt）
4. 生产环境存 Redis，不要存内存

## LLM 响应缓存

- Key：`hash(system_prompt + user_message + model + temperature)`
- Value：LLM 完整响应
- 策略：LRU / TTL，容量按内存/成本权衡
- 注意：temperature > 0 时缓存意义不大（每次结果不同）

## Prompt 注入防御

1. **长度限制**：最基本的防御，防止用超长输入污染上下文
2. **关键词过滤**：检测"忽略之前的指令"等模式
3. **输入边界**：在 Prompt 里用明确的分隔符包裹用户输入
4. **System Prompt 强化**：明确规则"只回答 X 相关问题"
5. **输出验证**：对 LLM 返回做后处理，过滤敏感信息

## 错误处理 Checklist

- [ ] LLM API 超时重试（指数退避）
- [ ] Rate Limit 优雅降级
- [ ] Token 超限时裁剪上下文
- [ ] 向量检索失败时回退到关键词搜索
- [ ] 流式响应中断时告知前端
- [ ] 全局异常处理器，返回统一错误格式

## 性能优化

| 优化点 | 做法 |
|--------|------|
| 减少 LLM 调用 | 缓存、短路判断（简单问题不走 RAG） |
| 降低首字延迟 | 流式输出 |
| 减少检索延迟 | 预热索引、向量数据库 ANN 索引 |
| 降低成本 | 选对模型（GPT-4o-mini / DeepSeek） |
| 并发能力 | 用 async、连接池 |

## 安全 Checklist

- [ ] API Key 放环境变量，不写代码里
- [ ] 用户输入做长度限制和清洗
- [ ] LLM 响应里过滤敏感信息
- [ ] CORS 白名单，不要 `*`
- [ ] 开启 HTTPS
- [ ] 加限流（SlowAPI）
- [ ] 审计日志（记录 prompt 和 response）

## 常见陷阱

1. **文件名数字开头**：`from 05_mini_project import` 不能用，用 `importlib` 或重命名
2. **uvicorn reload 加载不到模块**：重命名去掉数字开头（`app.py`）
3. **SSE 被 Nginx 缓冲**：加 `X-Accel-Buffering: no` 头
4. **流式返回里有异常**：异常会吞掉，记得 try/except + 发送错误事件
5. **TF-IDF 每次 add 都要重 fit**：批量入库，别一条一条加
6. **LLM 幻觉**：System Prompt 里强制"不确定就说不知道"
7. **多轮对话 token 爆炸**：设 max_turns 裁剪，或用摘要
