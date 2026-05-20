# Day 8 多 Agent 协作 速查表

## 协作模式对比

| 模式 | 结构 | 适用场景 | 复杂度 |
|------|------|---------|--------|
| 顺序 (Sequential) | A→B→C | 流水线任务 | ⭐ |
| 并行 (Parallel) | A\|B\|C→合并 | 独立子任务 | ⭐⭐ |
| 层级 (Hierarchical) | Manager→Workers | 复杂项目 | ⭐⭐⭐ |
| 辩论 (Debate) | A↔B→Judge | 方案选型 | ⭐⭐⭐ |
| 反思 (Reflection) | A→B→A(修改) | 质量提升 | ⭐⭐ |

## CrewAI 快速上手

```python
from crewai import Agent, Task, Crew, Process

# 定义 Agent
researcher = Agent(
    role="研究员",
    goal="收集全面准确的信息",
    backstory="你是资深研究员...",
    tools=[search_tool],
    llm=llm,
)

writer = Agent(
    role="作者",
    goal="撰写高质量文章",
    backstory="你是专业技术作者...",
    llm=llm,
)

# 定义 Task
research_task = Task(
    description="调研 {topic} 的最新进展",
    expected_output="调研报告",
    agent=researcher,
)

write_task = Task(
    description="基于调研结果撰写文章",
    expected_output="完整文章",
    agent=writer,
)

# 创建 Crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,  # 顺序执行
    verbose=True,
)

# 执行
result = crew.kickoff(inputs={"topic": "RAG 技术"})
```

## AutoGen 快速上手

```python
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

# 定义 Agent
coder = AssistantAgent(
    name="Coder",
    system_message="你是 Python 专家，负责编写代码。",
    llm_config=llm_config,
)

reviewer = AssistantAgent(
    name="Reviewer",
    system_message="你是代码审核专家，负责审查代码质量。",
    llm_config=llm_config,
)

user_proxy = UserProxyAgent(
    name="User",
    human_input_mode="NEVER",
    code_execution_config={"work_dir": "coding"},
)

# 群聊模式
group_chat = GroupChat(
    agents=[user_proxy, coder, reviewer],
    messages=[],
    max_round=10,
)

manager = GroupChatManager(groupchat=group_chat, llm_config=llm_config)

# 启动对话
user_proxy.initiate_chat(manager, message="写一个快速排序算法")
```

## LangGraph 多 Agent

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated

class State(TypedDict):
    messages: list
    next_agent: str

# 定义节点（Agent）
def researcher(state: State) -> State:
    # 调研逻辑
    return {"messages": [...], "next_agent": "writer"}

def writer(state: State) -> State:
    # 写作逻辑
    return {"messages": [...], "next_agent": "reviewer"}

def reviewer(state: State) -> State:
    # 审核逻辑
    return {"messages": [...], "next_agent": END}

# 构建图
graph = StateGraph(State)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)

# 定义边（流转逻辑）
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "reviewer")
graph.set_entry_point("researcher")

# 编译执行
app = graph.compile()
result = app.invoke({"messages": ["写一篇关于RAG的文章"]})
```

## Agent 间通信设计

```python
from dataclasses import dataclass
from enum import Enum

class MessageType(Enum):
    TASK = "task"           # 任务分配
    RESULT = "result"       # 任务结果
    FEEDBACK = "feedback"   # 反馈意见
    QUESTION = "question"   # 提问
    APPROVAL = "approval"   # 审批

@dataclass
class AgentMessage:
    sender: str
    receiver: str
    content: str
    msg_type: MessageType
    priority: int = 0
    metadata: dict = None
```

## 错误处理策略

```python
class ResilientMultiAgent:
    def execute_with_retry(self, agent, task, max_retries=3):
        for attempt in range(max_retries):
            try:
                return agent.process(task)
            except Exception as e:
                if attempt == max_retries - 1:
                    return self.fallback(task)
                time.sleep(2 ** attempt)
    
    def fallback(self, task):
        """降级策略"""
        return f"[降级] 任务 '{task[:20]}...' 使用默认处理"
```

## 框架选择指南

```
简单流水线（内容创作）     → CrewAI
对话式协作（代码生成）     → AutoGen
复杂状态机（工作流）       → LangGraph
软件开发项目              → MetaGPT
自定义需求                → 自己实现
```

## 成本控制

| 策略 | 说明 |
|------|------|
| 限制轮次 | 设置最大对话轮数 |
| 缓存结果 | 相同输入不重复调用 |
| 分级模型 | 简单任务用小模型 |
| 早停机制 | 达到目标就停止 |
| Token 预算 | 设置每个 Agent 的 token 上限 |

## 设计原则

- ✅ 单一职责：每个 Agent 只做一件事
- ✅ 明确接口：输入输出格式标准化
- ✅ 容错设计：一个 Agent 失败不影响整体
- ✅ 可观测：记录每个 Agent 的输入输出
- ✅ 成本意识：控制 LLM 调用次数
- ❌ 避免过度设计：简单任务不需要多 Agent
- ❌ 避免循环依赖：Agent 间不要互相等待
