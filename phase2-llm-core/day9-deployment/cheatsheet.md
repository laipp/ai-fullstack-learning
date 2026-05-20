# Day 9 部署与运维 速查表

## 架构选择

| 架构 | 适合阶段 | 优点 | 缺点 |
|------|---------|------|------|
| 单体 | 0→1 验证 | 简单、快速 | 扩展难 |
| 单体+队列 | 1→10 增长 | 平衡 | 队列运维 |
| 微服务 | 10→100 规模 | 独立扩展 | 复杂度高 |
| Serverless | 流量不稳定 | 按需付费 | 冷启动 |

## 异步队列（Celery + Redis）

```python
# celery_app.py
from celery import Celery

app = Celery("llm_tasks", broker="redis://localhost:6379/0")

@app.task(bind=True, max_retries=3)
def process_llm_request(self, prompt: str, model: str = "gpt-4o-mini"):
    try:
        result = call_llm(prompt, model)
        return {"status": "success", "result": result}
    except Exception as e:
        self.retry(countdown=2 ** self.request.retries)

# 提交任务
task = process_llm_request.delay("你好")
result = task.get(timeout=30)  # 等待结果
```

```python
# FastAPI 集成
from fastapi import FastAPI
app = FastAPI()

@app.post("/chat")
async def chat(request: ChatRequest):
    task = process_llm_request.delay(request.prompt)
    return {"task_id": task.id}

@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    task = process_llm_request.AsyncResult(task_id)
    return {"status": task.status, "result": task.result}
```

## 速率限制

### 令牌桶（推荐）

```python
import time

class TokenBucket:
    def __init__(self, capacity: int, refill_rate: float):
        self.capacity = capacity
        self.tokens = capacity
        self.refill_rate = refill_rate  # tokens/sec
        self.last_refill = time.time()
    
    def allow(self) -> bool:
        self._refill()
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
    
    def _refill(self):
        now = time.time()
        self.tokens = min(
            self.capacity,
            self.tokens + (now - self.last_refill) * self.refill_rate
        )
        self.last_refill = now
```

### FastAPI 限流中间件

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request):
    ...
```

## 缓存策略

### Redis 缓存

```python
import redis
import hashlib
import json

r = redis.Redis()

def cached_llm(prompt: str, ttl: int = 3600) -> str:
    key = f"llm:{hashlib.md5(prompt.encode()).hexdigest()}"
    
    # 查缓存
    cached = r.get(key)
    if cached:
        return json.loads(cached)
    
    # 调用 LLM
    result = call_llm(prompt)
    
    # 写缓存
    r.setex(key, ttl, json.dumps(result))
    return result
```

### 语义缓存

```python
def semantic_cache_get(query: str, threshold: float = 0.95):
    """基于 embedding 相似度的语义缓存"""
    query_embedding = get_embedding(query)
    
    # 在缓存的 embedding 中搜索
    results = vector_store.similarity_search(
        query_embedding, top_k=1
    )
    
    if results and results[0].score >= threshold:
        return results[0].metadata["response"]
    return None
```

## 成本优化

### 模型路由

```python
class ModelRouter:
    def route(self, query: str) -> str:
        # 简单问题 → 小模型
        if len(query) < 50 and "?" not in query:
            return "gpt-4o-mini"
        # 代码/分析 → 大模型
        if any(kw in query for kw in ["代码", "分析", "推理"]):
            return "gpt-4o"
        return "gpt-4o-mini"
```

### 成本对比（每 1M tokens）

| 模型 | 输入价格 | 输出价格 | 适合场景 |
|------|---------|---------|---------|
| GPT-4o | $2.5 | $10 | 复杂推理 |
| GPT-4o-mini | $0.15 | $0.6 | 通用任务 |
| DeepSeek | $0.14 | $0.28 | 性价比高 |
| Claude Sonnet | $3 | $15 | 长文本 |
| 本地 Ollama | 免费 | 免费 | 隐私敏感 |

### 省钱技巧

- ✅ 缓存相同问题的回答
- ✅ 压缩 system prompt
- ✅ 限制 max_tokens
- ✅ 简单任务用小模型
- ✅ 批量处理减少调用次数
- ✅ 设置预算告警

## 监控

### 关键指标

```python
# Prometheus 指标
from prometheus_client import Counter, Histogram, Gauge

llm_requests = Counter("llm_requests_total", "Total LLM requests", ["model", "status"])
llm_latency = Histogram("llm_latency_seconds", "LLM latency", ["model"])
llm_tokens = Counter("llm_tokens_total", "Total tokens used", ["model", "type"])
llm_cost = Counter("llm_cost_dollars", "Total cost", ["model"])
cache_hits = Counter("cache_hits_total", "Cache hits")
```

### 告警规则

```yaml
# 延迟告警
- alert: HighLLMLatency
  expr: histogram_quantile(0.95, llm_latency_seconds) > 10
  for: 5m

# 错误率告警
- alert: HighErrorRate
  expr: rate(llm_requests_total{status="error"}[5m]) > 0.1

# 成本告警
- alert: HighCost
  expr: increase(llm_cost_dollars[1h]) > 10
```

## Docker 部署

```yaml
# docker-compose.yml
version: "3.8"
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - REDIS_URL=redis://redis:6379
    depends_on: [redis]
    deploy:
      replicas: 2
  
  worker:
    build: .
    command: celery -A tasks worker --loglevel=info
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - REDIS_URL=redis://redis:6379
    depends_on: [redis]
    deploy:
      replicas: 3
  
  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]
```

## 安全检查清单

- [ ] API Key 不硬编码（用环境变量/密钥管理）
- [ ] HTTPS 加密传输
- [ ] 认证鉴权（JWT/API Key）
- [ ] Prompt 注入检测
- [ ] 输出内容过滤
- [ ] 速率限制
- [ ] 日志脱敏（不记录敏感信息）
- [ ] 定期轮换密钥

## 部署检查清单

- [ ] 异步处理（Celery/队列）
- [ ] 速率限制（按用户+全局）
- [ ] 缓存（Redis + TTL）
- [ ] 成本追踪 + 预算告警
- [ ] 监控 + 告警（Prometheus/Grafana）
- [ ] 日志（结构化 JSON 日志）
- [ ] 健康检查（/health 端点）
- [ ] 优雅关闭（graceful shutdown）
- [ ] 自动扩缩容
- [ ] 备份和恢复策略
