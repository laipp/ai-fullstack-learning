"""
Phase 2 - Day 9: LLM 应用生产部署模式

你已经能开发 LLM 应用了，但开发环境和生产环境差距巨大：
  - 开发：单用户、无并发、不在乎成本
  - 生产：多用户、高并发、成本敏感、需要监控

本文件内容：
  1. 部署架构选择：单体 vs 微服务 vs Serverless
  2. 异步队列处理
  3. 速率限制（Rate Limiting）
  4. 缓存策略
  5. 成本优化
  6. 监控与可观测性
  7. 完整部署方案示例

运行方式: python 01_deployment_patterns.py
依赖安装: pip install fastapi redis asyncio
"""

import json
import time
import hashlib
from typing import Optional
from dataclasses import dataclass, field
from collections import defaultdict
import asyncio
from datetime import datetime

# ============================================================
# 1. 部署架构选择
# ============================================================

print("=" * 60)
print("1. 部署架构选择")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────┐
  │           三种部署架构对比                            │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  单体 (Monolith)                                    │
  │  ┌─────────────────────────┐                       │
  │  │  FastAPI App            │                       │
  │  │  ├── /chat (LLM)       │                       │
  │  │  ├── /search (RAG)     │                       │
  │  │  ├── /upload (文档)    │                       │
  │  │  └── /admin (管理)     │                       │
  │  └─────────────────────────┘                       │
  │  ✅ 简单、部署快、适合初期                           │
  │  ❌ 扩展难、一个模块挂全挂                           │
  │                                                     │
  │  微服务 (Microservices)                             │
  │  ┌────────┐ ┌────────┐ ┌────────┐                 │
  │  │Chat Svc│ │RAG Svc │ │Doc Svc │                 │
  │  └───┬────┘ └───┬────┘ └───┬────┘                 │
  │      └──────────┼──────────┘                       │
  │           ┌─────┴─────┐                            │
  │           │ API Gateway│                            │
  │           └───────────┘                            │
  │  ✅ 独立扩展、故障隔离                              │
  │  ❌ 复杂、运维成本高                                │
  │                                                     │
  │  Serverless (无服务器)                              │
  │  ┌────────────────────────┐                        │
  │  │  API Gateway           │                        │
  │  │  ├── Lambda: /chat     │                        │
  │  │  ├── Lambda: /search   │                        │
  │  │  └── Lambda: /upload   │                        │
  │  └────────────────────────┘                        │
  │  ✅ 按需付费、自动扩展                              │
  │  ❌ 冷启动慢、执行时间限制                           │
  │                                                     │
  ├─────────────────────────────────────────────────────┤
  │  选择建议：                                          │
  │    • 0-1 阶段（验证想法）→ 单体                     │
  │    • 1-10 阶段（快速增长）→ 单体 + 队列             │
  │    • 10-100 阶段（规模化）→ 微服务                  │
  │    • 流量不稳定 → Serverless                        │
  └─────────────────────────────────────────────────────┘
""")


# ============================================================
# 2. 异步队列处理
# ============================================================

print("\n" + "=" * 60)
print("2. 异步队列 —— 解耦请求和处理")
print("=" * 60)

print("""
LLM 调用慢（几秒到几十秒），不能让用户同步等待。
解决方案：异步队列。

  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │  用户请求 → API → 入队 → 立即返回 task_id           │
  │                     │                               │
  │                     ▼                               │
  │              ┌─────────────┐                        │
  │              │  消息队列    │ (Redis/RabbitMQ/SQS)   │
  │              └──────┬──────┘                        │
  │                     │                               │
  │                     ▼                               │
  │              ┌─────────────┐                        │
  │              │  Worker     │ (处理 LLM 调用)        │
  │              └──────┬──────┘                        │
  │                     │                               │
  │                     ▼                               │
  │              ┌─────────────┐                        │
  │              │  结果存储    │ (Redis/DB)             │
  │              └─────────────┘                        │
  │                                                     │
  │  用户轮询 → GET /tasks/{task_id} → 获取结果         │
  │  或 WebSocket 推送结果                              │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")

import queue
import threading
import uuid


class TaskQueue:
    """简单的任务队列（生产中用 Redis/Celery）"""
    
    def __init__(self, num_workers: int = 2):
        self.queue = queue.Queue()
        self.results = {}  # task_id → result
        self.num_workers = num_workers
        self._start_workers()
    
    def _start_workers(self):
        """启动 worker 线程"""
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
    
    def _worker(self):
        """Worker: 从队列取任务并处理"""
        while True:
            task_id, task_fn, args = self.queue.get()
            try:
                result = task_fn(*args)
                self.results[task_id] = {"status": "completed", "result": result}
            except Exception as e:
                self.results[task_id] = {"status": "failed", "error": str(e)}
            finally:
                self.queue.task_done()
    
    def submit(self, task_fn, *args) -> str:
        """提交任务，返回 task_id"""
        task_id = str(uuid.uuid4())[:8]
        self.results[task_id] = {"status": "pending"}
        self.queue.put((task_id, task_fn, args))
        return task_id
    
    def get_result(self, task_id: str) -> dict:
        """获取任务结果"""
        return self.results.get(task_id, {"status": "not_found"})


# 模拟 LLM 调用
def slow_llm_call(prompt: str) -> str:
    """模拟耗时的 LLM 调用"""
    time.sleep(0.1)  # 模拟延迟
    return f"LLM 回复: {prompt[:20]}..."


# 使用队列
print("--- 异步队列示例 ---")

task_queue = TaskQueue(num_workers=2)

# 提交任务
task_id = task_queue.submit(slow_llm_call, "什么是 RAG？")
print(f"  提交任务: {task_id}")
print(f"  立即返回，状态: {task_queue.get_result(task_id)['status']}")

# 等待完成
time.sleep(0.2)
print(f"  稍后查询，状态: {task_queue.get_result(task_id)['status']}")
print(f"  结果: {task_queue.get_result(task_id).get('result', 'N/A')}")


# ============================================================
# 3. 速率限制（Rate Limiting）
# ============================================================

print("\n" + "=" * 60)
print("3. 速率限制 —— 保护系统和控制成本")
print("=" * 60)

print("""
为什么需要速率限制？
  1. 保护 LLM API（避免超出配额）
  2. 防止滥用（恶意用户刷接口）
  3. 控制成本（LLM 调用很贵）
  4. 保证公平（不让一个用户占满资源）

常见算法：
  - 固定窗口（Fixed Window）
  - 滑动窗口（Sliding Window）
  - 令牌桶（Token Bucket）← 最常用
  - 漏桶（Leaky Bucket）
""")


class TokenBucketRateLimiter:
    """
    令牌桶限流器
    
    原理：
      - 桶里有 N 个令牌
      - 每次请求消耗一个令牌
      - 令牌以固定速率补充
      - 桶满了就不再补充
      - 没有令牌就拒绝请求
    """
    
    def __init__(self, capacity: int, refill_rate: float):
        """
        Args:
            capacity: 桶容量（最大突发量）
            refill_rate: 每秒补充的令牌数
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()
    
    def _refill(self):
        """补充令牌"""
        now = time.time()
        elapsed = now - self.last_refill
        new_tokens = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + new_tokens)
        self.last_refill = now
    
    def allow_request(self, tokens_needed: int = 1) -> bool:
        """检查是否允许请求"""
        self._refill()
        if self.tokens >= tokens_needed:
            self.tokens -= tokens_needed
            return True
        return False
    
    def wait_time(self) -> float:
        """需要等待多久才有令牌"""
        if self.tokens >= 1:
            return 0
        return (1 - self.tokens) / self.refill_rate


class UserRateLimiter:
    """按用户限流"""
    
    def __init__(self, requests_per_minute: int = 10):
        self.limiters: dict[str, TokenBucketRateLimiter] = {}
        self.rpm = requests_per_minute
    
    def check(self, user_id: str) -> tuple[bool, str]:
        """检查用户是否可以请求"""
        if user_id not in self.limiters:
            self.limiters[user_id] = TokenBucketRateLimiter(
                capacity=self.rpm,
                refill_rate=self.rpm / 60.0,  # 每秒补充
            )
        
        limiter = self.limiters[user_id]
        if limiter.allow_request():
            return True, "allowed"
        else:
            wait = limiter.wait_time()
            return False, f"rate_limited, retry after {wait:.1f}s"


# 测试限流
print("--- 令牌桶限流示例 ---")

rate_limiter = UserRateLimiter(requests_per_minute=5)

for i in range(8):
    allowed, msg = rate_limiter.check("user_001")
    status = "✅" if allowed else "❌"
    print(f"  请求 #{i+1}: {status} {msg}")


# ============================================================
# 4. 缓存策略
# ============================================================

print("\n" + "=" * 60)
print("4. 缓存策略 —— 减少重复调用，降低成本")
print("=" * 60)

print("""
LLM 调用贵且慢，相同问题不需要重复调用。

  ┌─────────────────────────────────────────────────────┐
  │           缓存层次                                   │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  Level 1: 精确匹配缓存                              │
  │    → 完全相同的输入 → 直接返回缓存                   │
  │    → 命中率低，但 100% 准确                         │
  │                                                     │
  │  Level 2: 语义缓存                                  │
  │    → 语义相似的输入 → 返回缓存                      │
  │    → 命中率高，但可能不够精确                        │
  │    → 用 embedding 相似度判断                        │
  │                                                     │
  │  Level 3: 结果缓存 + TTL                            │
  │    → 缓存有过期时间                                 │
  │    → 适合时效性不强的内容                            │
  │                                                     │
  └─────────────────────────────────────────────────────┘

缓存什么？
  ✅ 知识库问答（答案不常变）
  ✅ 翻译结果
  ✅ 文本摘要
  ❌ 实时对话（上下文不同）
  ❌ 创意生成（需要多样性）
""")


class LLMCache:
    """LLM 响应缓存"""
    
    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        self.cache: dict[str, dict] = {}
        self.max_size = max_size
        self.ttl = ttl  # 过期时间（秒）
        self.stats = {"hits": 0, "misses": 0}
    
    def _make_key(self, prompt: str, model: str = "default") -> str:
        """生成缓存 key"""
        content = f"{model}:{prompt}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, prompt: str, model: str = "default") -> Optional[str]:
        """查询缓存"""
        key = self._make_key(prompt, model)
        
        if key in self.cache:
            entry = self.cache[key]
            # 检查是否过期
            if time.time() - entry["timestamp"] < self.ttl:
                self.stats["hits"] += 1
                return entry["response"]
            else:
                # 过期删除
                del self.cache[key]
        
        self.stats["misses"] += 1
        return None
    
    def set(self, prompt: str, response: str, model: str = "default"):
        """写入缓存"""
        # LRU: 超过容量删除最旧的
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k]["timestamp"])
            del self.cache[oldest_key]
        
        key = self._make_key(prompt, model)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time(),
            "prompt": prompt[:100],
        }
    
    def hit_rate(self) -> float:
        """缓存命中率"""
        total = self.stats["hits"] + self.stats["misses"]
        return self.stats["hits"] / total if total > 0 else 0.0


# 使用缓存
print("--- LLM 缓存示例 ---")

cache = LLMCache(ttl=60)

def cached_llm_call(prompt: str) -> str:
    """带缓存的 LLM 调用"""
    # 先查缓存
    cached = cache.get(prompt)
    if cached:
        return f"[缓存] {cached}"
    
    # 缓存未命中，调用 LLM
    response = f"LLM 生成: {prompt[:20]}的回答..."
    cache.set(prompt, response)
    return response


# 测试
prompts = ["什么是 Python？", "什么是 RAG？", "什么是 Python？", "什么是 Python？"]
for p in prompts:
    result = cached_llm_call(p)
    print(f"  {p[:15]}... → {result[:40]}")

print(f"  缓存命中率: {cache.hit_rate():.0%}")


# ============================================================
# 5. 成本优化
# ============================================================

print("\n" + "=" * 60)
print("5. 成本优化 —— LLM 调用很贵")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────┐
  │           成本优化策略                               │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  1. 模型分级                                        │
  │     简单任务 → GPT-4o-mini ($0.15/1M tokens)       │
  │     复杂任务 → GPT-4o ($2.5/1M tokens)             │
  │     本地部署 → Ollama (免费，但需要 GPU)            │
  │                                                     │
  │  2. Prompt 优化                                     │
  │     → 减少不必要的上下文                            │
  │     → 压缩 system prompt                           │
  │     → 限制输出长度 (max_tokens)                    │
  │                                                     │
  │  3. 缓存                                           │
  │     → 相同问题不重复调用                            │
  │     → 语义缓存提高命中率                            │
  │                                                     │
  │  4. 批量处理                                        │
  │     → 合并多个请求为一次调用                        │
  │     → 减少 API 调用次数                            │
  │                                                     │
  │  5. 流量控制                                        │
  │     → 限制每用户调用频率                            │
  │     → 非核心功能降级                               │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


class CostTracker:
    """LLM 调用成本追踪器"""
    
    # 价格表（每 1M tokens，美元）
    PRICING = {
        "gpt-4o": {"input": 2.5, "output": 10.0},
        "gpt-4o-mini": {"input": 0.15, "output": 0.6},
        "deepseek-chat": {"input": 0.14, "output": 0.28},
        "claude-sonnet": {"input": 3.0, "output": 15.0},
    }
    
    def __init__(self, budget_limit: float = 100.0):
        self.budget_limit = budget_limit  # 美元
        self.total_cost = 0.0
        self.calls = []
    
    def track_call(self, model: str, input_tokens: int, output_tokens: int):
        """记录一次调用"""
        pricing = self.PRICING.get(model, {"input": 1.0, "output": 2.0})
        cost = (
            input_tokens / 1_000_000 * pricing["input"] +
            output_tokens / 1_000_000 * pricing["output"]
        )
        
        self.total_cost += cost
        self.calls.append({
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "timestamp": time.time(),
        })
        
        return cost
    
    def is_over_budget(self) -> bool:
        return self.total_cost >= self.budget_limit
    
    def summary(self) -> dict:
        return {
            "total_cost": round(self.total_cost, 4),
            "total_calls": len(self.calls),
            "budget_remaining": round(self.budget_limit - self.total_cost, 2),
            "avg_cost_per_call": round(self.total_cost / len(self.calls), 4) if self.calls else 0,
        }


# 模拟成本追踪
print("--- 成本追踪示例 ---")

tracker = CostTracker(budget_limit=10.0)

# 模拟多次调用
calls = [
    ("gpt-4o-mini", 500, 200),
    ("gpt-4o-mini", 800, 300),
    ("gpt-4o", 1000, 500),  # 复杂任务用大模型
    ("gpt-4o-mini", 600, 250),
]

for model, inp, out in calls:
    cost = tracker.track_call(model, inp, out)
    print(f"  {model}: {inp}+{out} tokens = ${cost:.6f}")

summary = tracker.summary()
print(f"\n  总成本: ${summary['total_cost']}")
print(f"  总调用: {summary['total_calls']} 次")
print(f"  平均每次: ${summary['avg_cost_per_call']}")
print(f"  预算剩余: ${summary['budget_remaining']}")


# --- 模型路由（根据复杂度选模型）---
print("\n--- 智能模型路由 ---")


class ModelRouter:
    """根据任务复杂度选择模型"""
    
    def __init__(self):
        self.rules = [
            # (条件函数, 模型)
            (lambda q: len(q) < 20, "gpt-4o-mini"),      # 短问题用小模型
            (lambda q: "代码" in q or "code" in q.lower(), "gpt-4o"),  # 代码用大模型
            (lambda q: "分析" in q or "推理" in q, "gpt-4o"),  # 分析推理用大模型
            (lambda q: True, "gpt-4o-mini"),              # 默认小模型
        ]
    
    def route(self, question: str) -> str:
        """选择模型"""
        for condition, model in self.rules:
            if condition(question):
                return model
        return "gpt-4o-mini"


router = ModelRouter()
test_questions = [
    "你好",
    "帮我写一段 Python 代码实现快速排序",
    "分析这个系统架构的优缺点",
    "今天天气怎么样",
]

for q in test_questions:
    model = router.route(q)
    print(f"  '{q[:25]}...' → {model}")


# ============================================================
# 6. 监控与可观测性
# ============================================================

print("\n" + "=" * 60)
print("6. 监控与可观测性")
print("=" * 60)

print("""
生产环境必须监控的指标：

  ┌─────────────────────────────────────────────────────┐
  │           监控指标                                   │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  性能指标:                                          │
  │    • 延迟 (P50, P95, P99)                          │
  │    • 吞吐量 (QPS)                                  │
  │    • 错误率                                         │
  │                                                     │
  │  LLM 指标:                                         │
  │    • Token 使用量                                   │
  │    • 成本                                           │
  │    • 模型响应时间                                    │
  │    • 缓存命中率                                     │
  │                                                     │
  │  业务指标:                                          │
  │    • 用户满意度                                     │
  │    • 回答质量分数                                    │
  │    • 对话完成率                                     │
  │                                                     │
  │  系统指标:                                          │
  │    • CPU/内存使用率                                  │
  │    • 队列长度                                       │
  │    • 连接数                                         │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


class LLMMetrics:
    """LLM 应用监控指标收集器"""
    
    def __init__(self):
        self.latencies: list[float] = []
        self.errors: list[dict] = []
        self.token_usage: list[int] = []
        self.request_count = 0
    
    def record_request(self, latency: float, tokens: int, error: str = None):
        """记录一次请求"""
        self.request_count += 1
        self.latencies.append(latency)
        self.token_usage.append(tokens)
        
        if error:
            self.errors.append({"error": error, "time": time.time()})
    
    def get_percentile(self, values: list[float], percentile: int) -> float:
        """计算百分位数"""
        if not values:
            return 0.0
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile / 100)
        return sorted_values[min(index, len(sorted_values) - 1)]
    
    def report(self) -> dict:
        """生成监控报告"""
        return {
            "total_requests": self.request_count,
            "error_rate": len(self.errors) / self.request_count if self.request_count else 0,
            "latency_p50": round(self.get_percentile(self.latencies, 50), 3),
            "latency_p95": round(self.get_percentile(self.latencies, 95), 3),
            "latency_p99": round(self.get_percentile(self.latencies, 99), 3),
            "avg_tokens": round(sum(self.token_usage) / len(self.token_usage), 0) if self.token_usage else 0,
            "total_tokens": sum(self.token_usage),
        }


# 模拟监控
print("--- 监控指标示例 ---")

metrics = LLMMetrics()

# 模拟 20 次请求
import random
for i in range(20):
    latency = random.uniform(0.5, 3.0)
    tokens = random.randint(100, 1000)
    error = "timeout" if random.random() < 0.1 else None
    metrics.record_request(latency, tokens, error)

report = metrics.report()
print(f"  总请求: {report['total_requests']}")
print(f"  错误率: {report['error_rate']:.0%}")
print(f"  延迟 P50: {report['latency_p50']}s")
print(f"  延迟 P95: {report['latency_p95']}s")
print(f"  平均 tokens: {report['avg_tokens']}")


# ============================================================
# 7. 完整部署方案
# ============================================================

print("\n" + "=" * 60)
print("7. 完整部署方案示例")
print("=" * 60)

print("""
一个生产级 LLM 应用的完整架构：

  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │  用户 → Nginx → FastAPI                             │
  │                    │                                │
  │         ┌──────────┼──────────┐                    │
  │         ▼          ▼          ▼                    │
  │    [限流器]    [缓存层]    [认证]                   │
  │         │          │          │                    │
  │         └──────────┼──────────┘                    │
  │                    ▼                                │
  │              [模型路由器]                            │
  │              /    |    \\                            │
  │             ▼     ▼     ▼                          │
  │          [GPT-4] [Mini] [Local]                    │
  │                    │                                │
  │                    ▼                                │
  │              [结果处理]                              │
  │              │         │                           │
  │              ▼         ▼                           │
  │          [写缓存]  [记监控]                         │
  │                    │                                │
  │                    ▼                                │
  │              [返回用户]                              │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


class ProductionLLMService:
    """生产级 LLM 服务（综合所有模式）"""
    
    def __init__(self):
        self.cache = LLMCache(ttl=3600)
        self.rate_limiter = UserRateLimiter(requests_per_minute=10)
        self.cost_tracker = CostTracker(budget_limit=100.0)
        self.model_router = ModelRouter()
        self.metrics = LLMMetrics()
    
    def handle_request(self, user_id: str, question: str) -> dict:
        """处理一个请求（完整流程）"""
        start_time = time.time()
        
        # 1. 限流检查
        allowed, msg = self.rate_limiter.check(user_id)
        if not allowed:
            return {"error": "rate_limited", "message": msg}
        
        # 2. 缓存检查
        cached = self.cache.get(question)
        if cached:
            latency = time.time() - start_time
            self.metrics.record_request(latency, 0)
            return {"answer": cached, "source": "cache", "latency": latency}
        
        # 3. 预算检查
        if self.cost_tracker.is_over_budget():
            return {"error": "budget_exceeded", "message": "月度预算已用完"}
        
        # 4. 模型路由
        model = self.model_router.route(question)
        
        # 5. 调用 LLM（模拟）
        answer = f"[{model}] 关于'{question[:15]}'的回答..."
        input_tokens, output_tokens = 500, 200
        
        # 6. 记录成本
        self.cost_tracker.track_call(model, input_tokens, output_tokens)
        
        # 7. 写入缓存
        self.cache.set(question, answer)
        
        # 8. 记录指标
        latency = time.time() - start_time
        self.metrics.record_request(latency, input_tokens + output_tokens)
        
        return {
            "answer": answer,
            "model": model,
            "source": "llm",
            "latency": round(latency, 3),
        }


# 测试完整服务
print("--- 生产级服务测试 ---")

service = ProductionLLMService()

requests = [
    ("user1", "什么是 Python？"),
    ("user1", "什么是 Python？"),  # 缓存命中
    ("user2", "帮我分析这段代码的性能问题"),
    ("user1", "你好"),
]

for user_id, question in requests:
    result = service.handle_request(user_id, question)
    source = result.get("source", "error")
    print(f"  [{user_id}] {question[:20]}... → {source} | {result.get('answer', result.get('error', ''))[:30]}")

print(f"\n  服务统计: {service.metrics.report()}")
print(f"  成本统计: {service.cost_tracker.summary()}")


# ============================================================
# 8. 总结
# ============================================================

print("\n" + "=" * 60)
print("8. 总结")
print("=" * 60)

print("""
今天学了 LLM 应用的生产部署模式：

  模式          │ 解决什么问题        │ 关键技术
  ─────────────┼────────────────────┼──────────────────
  异步队列      │ LLM 调用慢         │ Redis/Celery/SQS
  速率限制      │ 防滥用、控成本      │ 令牌桶算法
  缓存          │ 减少重复调用        │ Redis + 语义缓存
  模型路由      │ 成本优化            │ 规则/分类器
  监控          │ 问题发现            │ Prometheus/Grafana
  熔断降级      │ 服务稳定性          │ Circuit Breaker

部署检查清单：
  □ 异步处理（不阻塞用户）
  □ 速率限制（按用户/全局）
  □ 缓存层（精确 + 语义）
  □ 成本追踪（预算告警）
  □ 监控告警（延迟、错误率）
  □ 日志追踪（请求链路）
  □ 优雅降级（备用模型/默认回复）
  □ 安全防护（认证、注入检测）

Phase 1 回顾：
  - Day 2 FastAPI → 今天的 API 服务
  - Day 3 Docker → 容器化部署
  - Day 6 错误处理 → 今天的熔断降级

下一个文件: Day 10 项目实战 —— 智能客服系统
""")
