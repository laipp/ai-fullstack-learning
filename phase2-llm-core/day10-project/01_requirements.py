"""
Phase 2 - Day 10: 智能客服系统 —— 需求与架构设计

这是 Phase 2 的综合项目，把前 9 天学的所有内容整合：
  - Day 1 LangChain → 框架选择
  - Day 2 Advanced RAG → 知识库检索
  - Day 3 向量数据库 → 知识存储
  - Day 4 Agent → 意图识别和工具调用
  - Day 5 结构化输出 → 可靠的响应格式
  - Day 6 评估 → 质量监控
  - Day 7 LlamaIndex → 文档索引
  - Day 8 多 Agent → 复杂对话处理
  - Day 9 部署 → 生产环境

本文件内容：
  1. 项目需求分析
  2. 系统架构设计
  3. 技术栈选择
  4. API 设计
  5. 核心模块实现
  6. 意图路由系统
  7. 对话管理
  8. 人工转接

运行方式: python 01_requirements.py
"""

import json
import time
import uuid
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

# ============================================================
# 1. 项目需求分析
# ============================================================

print("=" * 60)
print("1. 智能客服系统 —— 需求分析")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────┐
  │           智能客服系统需求                            │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  核心功能：                                          │
  │    1. 多轮对话 —— 理解上下文，连续交流               │
  │    2. 知识库问答 —— 基于产品文档回答                 │
  │    3. 意图识别 —— 判断用户想做什么                   │
  │    4. 工单创建 —— 自动创建售后工单                   │
  │    5. 人工转接 —— 复杂问题转人工                     │
  │    6. 多语言 —— 支持中英文                          │
  │                                                     │
  │  非功能需求：                                        │
  │    • 响应时间 < 3 秒                                │
  │    • 可用性 > 99.9%                                 │
  │    • 支持 1000 并发用户                             │
  │    • 日均处理 10000+ 对话                           │
  │    • 回答准确率 > 90%                               │
  │                                                     │
  │  用户角色：                                          │
  │    • 终端用户（提问）                                │
  │    • 客服人员（接管对话）                            │
  │    • 管理员（配置知识库、查看报表）                   │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


# ============================================================
# 2. 系统架构设计
# ============================================================

print("\n" + "=" * 60)
print("2. 系统架构设计")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────────────┐
  │                    智能客服系统架构                            │
  ├─────────────────────────────────────────────────────────────┤
  │                                                             │
  │  ┌──────────┐  ┌──────────┐  ┌──────────┐                 │
  │  │  Web UI  │  │ 微信小程序│  │  API 调用 │  ← 接入层       │
  │  └────┬─────┘  └────┬─────┘  └────┬─────┘                 │
  │       └──────────────┼──────────────┘                       │
  │                      ▼                                      │
  │  ┌─────────────────────────────────────┐                   │
  │  │         API Gateway (Nginx)         │  ← 网关层         │
  │  │    认证 | 限流 | 负载均衡 | 日志     │                   │
  │  └──────────────────┬──────────────────┘                   │
  │                      ▼                                      │
  │  ┌─────────────────────────────────────┐                   │
  │  │       对话管理服务 (FastAPI)         │  ← 业务层         │
  │  │  ┌─────────┐  ┌──────────────────┐  │                   │
  │  │  │会话管理  │  │  意图路由引擎     │  │                   │
  │  │  └─────────┘  └────────┬─────────┘  │                   │
  │  └─────────────────────────┼────────────┘                   │
  │                 ┌──────────┼──────────┐                     │
  │                 ▼          ▼          ▼                     │
  │  ┌──────────┐ ┌──────────┐ ┌──────────┐                   │
  │  │ RAG 服务 │ │ Agent 服务│ │ 转接服务 │  ← 能力层         │
  │  │(知识问答)│ │(工单/查询)│ │(人工客服)│                   │
  │  └────┬─────┘ └────┬─────┘ └────┬─────┘                   │
  │       │            │            │                           │
  │  ┌────┴────┐  ┌────┴────┐  ┌────┴────┐                    │
  │  │向量数据库│  │ 业务 DB │  │ 消息队列 │  ← 数据层         │
  │  │(Milvus) │  │(Postgres)│  │ (Redis) │                    │
  │  └─────────┘  └─────────┘  └─────────┘                    │
  │                                                             │
  └─────────────────────────────────────────────────────────────┘
""")


# ============================================================
# 3. 技术栈选择
# ============================================================

print("\n" + "=" * 60)
print("3. 技术栈选择")
print("=" * 60)

print("""
  ┌─────────────────────────────────────────────────────┐
  │  层次        │ 技术选择            │ 理由            │
  │  ───────────┼────────────────────┼───────────────  │
  │  Web 框架   │ FastAPI             │ 异步、类型安全   │
  │  LLM 框架   │ LangChain           │ 生态丰富        │
  │  向量数据库  │ Milvus / PGVector   │ 生产级          │
  │  关系数据库  │ PostgreSQL          │ 可靠、功能全    │
  │  缓存/队列  │ Redis               │ 快、多用途      │
  │  LLM 模型   │ GPT-4o-mini (主)    │ 性价比高        │
  │             │ GPT-4o (复杂)       │ 质量高          │
  │  Embedding  │ text-embedding-3    │ 效果好          │
  │  部署       │ Docker + K8s        │ 标准化          │
  │  监控       │ Prometheus+Grafana  │ 开源标准        │
  │  日志       │ ELK / Loki          │ 结构化日志      │
  └─────────────────────────────────────────────────────┘
""")


# ============================================================
# 4. API 设计
# ============================================================

print("\n" + "=" * 60)
print("4. API 设计")
print("=" * 60)

print("""
RESTful API + WebSocket 混合设计：
  - REST: 管理类操作（创建会话、查询历史）
  - WebSocket: 实时对话（流式输出）
""")

# --- API 定义 ---
API_SPEC = {
    "对话相关": {
        "POST /api/v1/conversations": "创建新会话",
        "POST /api/v1/conversations/{id}/messages": "发送消息",
        "GET /api/v1/conversations/{id}/messages": "获取历史消息",
        "DELETE /api/v1/conversations/{id}": "结束会话",
        "WS /api/v1/ws/{conversation_id}": "WebSocket 实时对话",
    },
    "知识库相关": {
        "POST /api/v1/knowledge/upload": "上传文档",
        "GET /api/v1/knowledge/search": "搜索知识库",
        "DELETE /api/v1/knowledge/{doc_id}": "删除文档",
    },
    "管理相关": {
        "GET /api/v1/admin/stats": "获取统计数据",
        "GET /api/v1/admin/conversations": "查看所有会话",
        "POST /api/v1/admin/handoff/{id}": "人工接管会话",
    },
}

print("--- API 端点列表 ---")
for category, endpoints in API_SPEC.items():
    print(f"\n  [{category}]")
    for endpoint, desc in endpoints.items():
        print(f"    {endpoint}")
        print(f"      → {desc}")

# --- 请求/响应模型 ---
print("\n--- 核心数据模型 ---")


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class IntentType(str, Enum):
    FAQ = "faq"                    # 常见问题
    KNOWLEDGE = "knowledge"        # 知识库查询
    ORDER_QUERY = "order_query"    # 订单查询
    COMPLAINT = "complaint"        # 投诉
    HANDOFF = "handoff"           # 转人工
    CHITCHAT = "chitchat"         # 闲聊
    UNKNOWN = "unknown"           # 未知


class ConversationStatus(str, Enum):
    ACTIVE = "active"
    WAITING_HANDOFF = "waiting_handoff"
    HUMAN_SERVING = "human_serving"
    CLOSED = "closed"


@dataclass
class ChatMessage:
    """聊天消息"""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    role: MessageRole = MessageRole.USER
    content: str = ""
    intent: Optional[IntentType] = None
    metadata: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Conversation:
    """会话"""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    user_id: str = ""
    status: ConversationStatus = ConversationStatus.ACTIVE
    messages: list = field(default_factory=list)
    context: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


print(f"  MessageRole: {[e.value for e in MessageRole]}")
print(f"  IntentType: {[e.value for e in IntentType]}")
print(f"  ConversationStatus: {[e.value for e in ConversationStatus]}")
