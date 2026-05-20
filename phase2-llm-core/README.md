# 阶段二：LLM 核心技能（4.23 - 5.6）

Phase 1 你已经能跑起一个 RAG 应用了。Phase 2 的目标是把每个环节做到**生产级别**。

## 学习目标

- 掌握主流 LLM 框架（LangChain / LlamaIndex）
- 深入 RAG：高级检索、重排序、评估
- Agent 开发：Function Calling → ReAct → 多步推理
- 向量数据库实战（ChromaDB / pgvector / Milvus）
- Prompt 工程进阶：结构化输出、Guardrails
- 可观测性：日志、追踪、评估指标
- 部署与成本优化

## 目录结构

```
phase2-llm-core/
├── day1-langchain/           # LangChain 框架入门
├── day2-advanced-rag/        # RAG 进阶：分块策略 + 检索优化
├── day3-vector-db/           # 向量数据库实战
├── day4-agents/              # Agent 开发：Function Calling → ReAct
├── day5-structured-output/   # 结构化输出 + Guardrails
├── day6-evaluation/          # LLM 应用评估与可观测性
├── day7-llamaindex/          # LlamaIndex + 框架对比
├── day8-multi-agent/         # 多 Agent 协作
├── day9-deployment/          # 生产部署 + 成本优化
├── day10-project/            # 综合项目：智能客服系统
├── day11-project-cont/       # 项目续：前端 + 完整部署
├── day12-review/             # 复盘 + Phase 3 准备
└── README.md
```

## 每日计划

### Day 1：LangChain 框架入门（4.23）

| 文件 | 内容 |
|------|------|
| `01_langchain_basics.py` | Chain / Prompt Template / Output Parser |
| `02_memory_and_history.py` | 会话记忆：Buffer / Summary / Window |
| `03_document_loaders.py` | 文档加载器：PDF / Web / Notion / Markdown |
| `04_text_splitters.py` | 分块策略：Recursive / Semantic / Code |
| `05_chains_deep_dive.py` | LCEL（LangChain Expression Language）|
| `06_exercises.py` | 练习：用 LangChain 重写 Day6 的 RAG |
| `cheatsheet.md` | 速查表 |

**核心收获**：理解框架抽象层的价值，知道什么时候该用框架、什么时候自己写。

---

### Day 2：RAG 进阶（4.24）

| 文件 | 内容 |
|------|------|
| `01_chunking_strategies.py` | 高级分块：语义分块、父子文档、滑动窗口 |
| `02_retrieval_optimization.py` | 混合检索：向量 + BM25 + 重排序（Reranker）|
| `03_query_transformation.py` | 查询改写：HyDE / Multi-Query / Step-Back |
| `04_context_compression.py` | 上下文压缩 + 相关性过滤 |
| `05_advanced_rag_patterns.py` | Self-RAG / Corrective RAG / Adaptive RAG |
| `06_exercises.py` | 练习：实现混合检索 + Reranker |
| `cheatsheet.md` | 速查表 |

**核心收获**：从"能用"到"好用"，掌握 RAG 质量优化的核心手段。

---

### Day 3：向量数据库实战（4.25）

| 文件 | 内容 |
|------|------|
| `01_chromadb_deep_dive.py` | ChromaDB：集合管理、过滤、持久化 |
| `02_pgvector.py` | pgvector：SQL + 向量的完美结合 |
| `03_milvus_basics.py` | Milvus：大规模向量检索 |
| `04_embedding_models.py` | Embedding 模型对比：OpenAI / BGE / Cohere |
| `05_indexing_strategies.py` | 索引策略：HNSW / IVF / PQ，如何选型 |
| `06_exercises.py` | 练习：用 pgvector 重构知识库 |
| `cheatsheet.md` | 速查表 |

**核心收获**：能根据场景选择合适的向量存储方案，理解 ANN 索引原理。

---

### Day 4：Agent 开发（4.26）

| 文件 | 内容 |
|------|------|
| `01_function_calling.py` | OpenAI Function Calling 深入 |
| `02_react_pattern.py` | ReAct：推理 + 行动循环 |
| `03_tool_creation.py` | 自定义工具：搜索、计算、API 调用 |
| `04_agent_memory.py` | Agent 记忆：短期 / 长期 / 工作记忆 |
| `05_error_handling.py` | Agent 错误处理 + 自我修正 |
| `06_exercises.py` | 练习：构建一个能搜索 + 计算的 Agent |
| `cheatsheet.md` | 速查表 |

**核心收获**：理解 Agent 的核心循环，能构建可靠的工具调用 Agent。

---

### Day 5：结构化输出 + Guardrails（4.27）

| 文件 | 内容 |
|------|------|
| `01_structured_output.py` | JSON Mode / Response Format / Pydantic |
| `02_output_parsing.py` | 输出解析：正则 / JSON / XML / 自定义 |
| `03_guardrails.py` | 输入验证 + 输出验证 + 内容安全 |
| `04_prompt_injection_defense.py` | Prompt 注入防御实战 |
| `05_reliability_patterns.py` | 重试、降级、熔断、超时 |
| `06_exercises.py` | 练习：构建带 Guardrails 的安全 API |
| `cheatsheet.md` | 速查表 |

**核心收获**：让 LLM 输出可控、可预测，生产环境必备技能。

---

### Day 6：评估与可观测性（4.28）

| 文件 | 内容 |
|------|------|
| `01_evaluation_metrics.py` | RAG 评估：Faithfulness / Relevance / Recall |
| `02_ragas_framework.py` | RAGAS 框架实战 |
| `03_llm_as_judge.py` | LLM-as-Judge：用 LLM 评估 LLM |
| `04_observability.py` | 追踪：LangSmith / Phoenix / Langfuse |
| `05_ab_testing.py` | A/B 测试 + Prompt 版本管理 |
| `06_exercises.py` | 练习：给知识库加评估 Pipeline |
| `cheatsheet.md` | 速查表 |

**核心收获**：能量化 RAG 效果，知道哪里该优化，建立数据驱动的迭代流程。

---

### Day 7：LlamaIndex + 框架对比（4.29）

| 文件 | 内容 |
|------|------|
| `01_llamaindex_basics.py` | LlamaIndex 核心概念：Index / Query Engine |
| `02_data_connectors.py` | 数据连接器：文件 / API / 数据库 |
| `03_index_types.py` | 索引类型：Vector / List / Tree / KG |
| `04_query_engine.py` | 查询引擎：Router / Sub-Question / SQL |
| `05_framework_comparison.py` | LangChain vs LlamaIndex vs 自研 |
| `06_exercises.py` | 练习：用 LlamaIndex 构建多源知识库 |
| `cheatsheet.md` | 速查表 |

**核心收获**：掌握第二个主流框架，能根据项目需求选择合适的工具。

---

### Day 8：多 Agent 协作（4.30）

| 文件 | 内容 |
|------|------|
| `01_multi_agent_patterns.py` | 协作模式：顺序 / 并行 / 层级 / 辩论 |
| `02_crewai_basics.py` | CrewAI 框架入门 |
| `03_autogen_basics.py` | AutoGen 框架入门 |
| `04_agent_communication.py` | Agent 间通信：消息传递 / 共享状态 |
| `05_orchestration.py` | 编排模式：Supervisor / Router / Planner |
| `06_exercises.py` | 练习：构建研究 + 写作的双 Agent 系统 |
| `cheatsheet.md` | 速查表 |

**核心收获**：理解多 Agent 架构，能设计分工合理的 Agent 团队。

---

### Day 9：生产部署 + 成本优化（5.1）

| 文件 | 内容 |
|------|------|
| `01_deployment_patterns.py` | 部署架构：单体 / 微服务 / Serverless |
| `02_scaling.py` | 扩展：异步队列 / Worker / 限流 |
| `03_cost_optimization.py` | 成本优化：缓存 / 模型选择 / Prompt 压缩 |
| `04_monitoring.py` | 监控：延迟 / 成本 / 质量 / 错误率 |
| `05_security.py` | 安全：API Key 管理 / 数据脱敏 / 审计 |
| `06_exercises.py` | 练习：给应用加监控 + 缓存 |
| `cheatsheet.md` | 速查表 |

**核心收获**：从 demo 到生产的关键差距，成本和稳定性的平衡。

---

### Day 10：综合项目 —— 智能客服系统（5.2）

| 文件 | 内容 |
|------|------|
| `01_requirements.py` | 需求分析 + 架构设计 |
| `02_knowledge_base.py` | 多源知识库：FAQ + 文档 + 历史工单 |
| `03_intent_router.py` | 意图识别 + 路由分发 |
| `04_conversation_engine.py` | 多轮对话引擎 + 上下文管理 |
| `05_human_handoff.py` | 人机协作：转人工 + 满意度评估 |
| `06_api_layer.py` | FastAPI 完整 API + WebSocket |
| `cheatsheet.md` | 速查表 |

**核心收获**：把前 9 天学的所有技能整合到一个真实项目中。

---

### Day 11：项目续 —— 前端 + 完整部署（5.3）

| 文件 | 内容 |
|------|------|
| `01_frontend_basics.py` | React/Next.js 基础（给后端工程师的最小前端）|
| `02_chat_ui.py` | 聊天界面：消息列表 + 流式渲染 |
| `03_admin_dashboard.py` | 管理后台：知识库管理 + 对话监控 |
| `04_docker_compose.py` | 完整 Docker Compose：前端 + 后端 + DB |
| `05_ci_cd.py` | CI/CD：GitHub Actions + 自动部署 |
| `06_exercises.py` | 练习：加功能（导出对话 / 反馈收集）|
| `cheatsheet.md` | 速查表 |

**核心收获**：端到端交付能力，从代码到上线的完整流程。

---

### Day 12：复盘 + Phase 3 准备（5.4）

| 文件 | 内容 |
|------|------|
| `01_phase2_review.py` | Phase 2 知识图谱 + 自测 |
| `02_common_mistakes.py` | 常见错误 + 最佳实践总结 |
| `03_tech_radar.py` | 技术雷达：该关注什么、该忽略什么 |
| `04_portfolio_prep.py` | 作品集准备：如何展示项目 |
| `05_phase3_preview.py` | Phase 3 预览：全栈项目实战 |
| `06_exercises.py` | 综合练习：查漏补缺 |
| `cheatsheet.md` | 速查表 |

**核心收获**：巩固所学，为全栈项目实战做好准备。

---

## 学习建议

1. **每天 3-4 小时**：前 4 个文件是核心，后 2 个是巩固
2. **动手优先**：每个代码文件都要跑一遍，改参数看效果
3. **对比学习**：LangChain vs 自研、ChromaDB vs pgvector，理解 trade-off
4. **记录问题**：遇到的坑和解决方案写进 cheatsheet
5. **项目驱动**：Day 10-11 的项目是重点，要做到能 demo 的程度

## 前置准备

```bash
# 核心依赖
pip install langchain langchain-openai langchain-community
pip install llama-index
pip install chromadb
pip install ragas
pip install crewai

# 可选
pip install pgvector psycopg2-binary
pip install langsmith
pip install arize-phoenix
```

## Phase 2 完成标准

- [ ] 能用 LangChain 和 LlamaIndex 构建 RAG 应用
- [ ] 理解并实现混合检索 + Reranker
- [ ] 能构建带工具调用的 Agent
- [ ] 能评估 RAG 质量并迭代优化
- [ ] 完成智能客服项目，可 demo
- [ ] 理解生产部署的关键考量
