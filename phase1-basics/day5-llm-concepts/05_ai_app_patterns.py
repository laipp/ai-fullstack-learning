"""
Day 5: AI 应用架构模式 —— 从 Chatbot 到 Agent

学完了 Prompt、Embedding、RAG、LLM API，
现在把它们组合起来，看看实际的 AI 应用长什么样。

前端类比：
  学完了 HTML/CSS/JS，现在学 React 的设计模式
  （组件组合、状态管理、数据流）

本文件内容：
  1. AI 应用的常见架构模式
  2. Chatbot（对话机器人）
  3. AI Agent（智能代理）
  4. AI Workflow（工作流编排）
  5. 实战：构建一个多功能 AI 助手

运行方式: python 05_ai_app_patterns.py
"""

from dataclasses import dataclass, field
from typing import Optional, Callable
from enum import Enum
import json
import time

# ============================================================
# 1. AI 应用的常见架构模式
# ============================================================

print("=" * 60)
print("1. AI 应用架构模式")
print("=" * 60)

print("""
AI 应用的复杂度从低到高：

  Level 1: 单次调用
    用户 → Prompt → LLM → 回复
    ≈ 一个无状态的 API 接口
    例：翻译、摘要、代码生成

  Level 2: 对话 (Chatbot)
    用户 ⇄ 对话管理 ⇄ LLM
    ≈ 有状态的 SPA（单页应用）
    例：客服机器人、编程助手

  Level 3: RAG 应用
    用户 → 检索知识库 → 构建 Prompt → LLM → 回复
    ≈ SSR 应用（服务端获取数据 + 渲染）
    例：文档问答、企业知识库

  Level 4: Agent（智能代理）
    用户 → LLM 思考 → 调用工具 → 观察结果 → 继续思考 → ...
    ≈ 全栈应用（前端 + 后端 + 数据库 + 第三方 API）
    例：自动化助手、代码 Agent

  Level 5: Multi-Agent（多代理协作）
    多个 Agent 分工合作，各有专长
    ≈ 微服务架构
    例：软件开发团队模拟、复杂任务分解
""")


# ============================================================
# 2. Chatbot 模式
# ============================================================

print("=" * 60)
print("2. Chatbot 模式")
print("=" * 60)


class SimpleChatbot:
    """
    简单的 Chatbot
    
    前端类比：
      ≈ 一个 Chat 组件
      - state: 对话历史
      - props: system prompt, 模型配置
      - render: 显示对话
      - handler: 处理用户输入
    """
    
    def __init__(self, name: str, system_prompt: str):
        self.name = name
        self.system_prompt = system_prompt
        self.history: list[dict] = []
    
    def chat(self, user_input: str) -> str:
        """处理用户输入，返回回复"""
        self.history.append({"role": "user", "content": user_input})
        
        # 实际项目中这里调用 LLM API
        # response = client.chat.completions.create(
        #     model="gpt-4",
        #     messages=[{"role": "system", "content": self.system_prompt}] + self.history,
        # )
        # reply = response.choices[0].message.content
        
        # 模拟回复
        reply = f"[{self.name}] 收到: '{user_input}' (这里会调用 LLM API 生成真实回复)"
        
        self.history.append({"role": "assistant", "content": reply})
        return reply


bot = SimpleChatbot(
    name="编程助手",
    system_prompt="你是一个 Python 编程助手，帮助用户解决编程问题。"
)

print(f"Chatbot: {bot.name}")
print(f"  用户: 什么是装饰器？")
print(f"  {bot.chat('什么是装饰器？')}")
print(f"  对话历史: {len(bot.history)} 条消息")


# ============================================================
# 3. Agent 模式 —— 最重要的 AI 应用模式
# ============================================================

print("\n" + "=" * 60)
print("3. Agent 模式 —— 让 AI 自主行动")
print("=" * 60)

print("""
Agent = LLM + 工具 + 循环

前端类比：
  Chatbot ≈ 纯展示组件（只渲染，不操作）
  Agent   ≈ 交互式组件（能操作 DOM、调 API、修改状态）

Agent 的工作循环（ReAct 模式）：
  1. 思考 (Reason): 分析用户需求，决定下一步
  2. 行动 (Act): 调用工具执行操作
  3. 观察 (Observe): 查看工具返回的结果
  4. 重复: 直到任务完成

  ≈ 前端的事件循环：
  1. 监听事件
  2. 执行 handler
  3. 更新 state
  4. 重新渲染
""")


class Tool:
    """
    Agent 的工具 ≈ React 的 Hook
    
    每个工具有：
    - name: 工具名称
    - description: 描述（LLM 根据这个决定用哪个工具）
    - function: 实际执行的函数
    """
    
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func
    
    def execute(self, **kwargs) -> str:
        """执行工具"""
        try:
            result = self.func(**kwargs)
            return json.dumps(result, ensure_ascii=False) if isinstance(result, (dict, list)) else str(result)
        except Exception as e:
            return f"错误: {e}"


class SimpleAgent:
    """
    简单的 AI Agent
    
    前端类比：
      ≈ 一个有副作用的 React 组件
      - tools ≈ useEffect / custom hooks
      - think ≈ render logic
      - act ≈ side effects
      - observe ≈ state updates
    """
    
    def __init__(self, name: str, tools: list[Tool]):
        self.name = name
        self.tools = {tool.name: tool for tool in tools}
        self.thought_log: list[dict] = []
    
    def think(self, task: str) -> list[dict]:
        """
        模拟 Agent 的思考过程
        
        实际项目中，这个过程由 LLM 完成：
        LLM 看到任务描述和可用工具列表，决定调用哪个工具
        """
        steps = []
        
        # 模拟 Agent 的决策过程
        if "天气" in task:
            steps.append({
                "thought": "用户想知道天气，我需要调用天气工具",
                "action": "get_weather",
                "params": {"city": "北京"},
            })
        
        if "计算" in task or "多少" in task:
            steps.append({
                "thought": "用户需要计算，我需要调用计算器",
                "action": "calculator",
                "params": {"expression": "42 * 2"},
            })
        
        if "搜索" in task or "查找" in task:
            steps.append({
                "thought": "用户需要搜索信息，我需要调用搜索工具",
                "action": "search",
                "params": {"query": task},
            })
        
        if not steps:
            steps.append({
                "thought": "这个问题我可以直接回答，不需要工具",
                "action": "direct_answer",
                "params": {},
            })
        
        return steps
    
    def run(self, task: str) -> str:
        """
        执行任务 —— Agent 的主循环
        
        ≈ React 的 reconciliation 循环
        """
        print(f"\n🤖 Agent [{self.name}] 开始执行任务: {task}")
        
        # Step 1: 思考
        steps = self.think(task)
        
        results = []
        for i, step in enumerate(steps):
            # 记录思考过程
            print(f"  💭 思考: {step['thought']}")
            
            # Step 2: 行动
            action = step["action"]
            if action in self.tools:
                tool = self.tools[action]
                print(f"  🔧 调用工具: {tool.name}({step['params']})")
                
                # Step 3: 观察
                result = tool.execute(**step["params"])
                print(f"  👁️ 结果: {result}")
                results.append(result)
                
                self.thought_log.append({
                    "step": i + 1,
                    "thought": step["thought"],
                    "action": action,
                    "result": result,
                })
            else:
                print(f"  💬 直接回答（不需要工具）")
                results.append("直接回答")
        
        # Step 4: 综合结果生成最终回答
        # 实际项目中，这里会把所有结果发给 LLM 生成最终回复
        final_answer = f"任务完成。执行了 {len(steps)} 个步骤，结果: {'; '.join(results)}"
        print(f"  ✅ {final_answer}")
        
        return final_answer


# 创建工具
tools = [
    Tool("get_weather", "获取城市天气", lambda city: {"city": city, "temp": 25, "weather": "晴"}),
    Tool("calculator", "数学计算", lambda expression: {"result": eval(expression)}),
    Tool("search", "搜索信息", lambda query: {"results": [f"关于'{query}'的搜索结果..."]}),
]

# 创建 Agent
agent = SimpleAgent("全能助手", tools)

# 测试
agent.run("帮我查一下北京的天气")
agent.run("计算 42 乘以 2 是多少")
agent.run("你好，自我介绍一下")


# ============================================================
# 4. AI Workflow 模式
# ============================================================

print("\n" + "=" * 60)
print("4. AI Workflow —— 编排多个 AI 步骤")
print("=" * 60)

print("""
Workflow = 把多个 AI 步骤串联起来

前端类比：
  ≈ CI/CD Pipeline
  Step 1: lint → Step 2: test → Step 3: build → Step 4: deploy
  
  AI Workflow:
  Step 1: 提取关键词 → Step 2: 搜索文档 → Step 3: 生成回答 → Step 4: 质量检查
""")


class WorkflowStep:
    """工作流步骤 ≈ Pipeline 的一个 Stage"""
    
    def __init__(self, name: str, func: Callable, description: str = ""):
        self.name = name
        self.func = func
        self.description = description
    
    def execute(self, input_data: dict) -> dict:
        print(f"  ⚙️ 执行: {self.name}")
        result = self.func(input_data)
        print(f"     输出: {json.dumps(result, ensure_ascii=False)[:80]}...")
        return result


class AIWorkflow:
    """
    AI 工作流 ≈ CI/CD Pipeline
    
    把多个步骤串联起来，前一步的输出是后一步的输入
    """
    
    def __init__(self, name: str):
        self.name = name
        self.steps: list[WorkflowStep] = []
    
    def add_step(self, step: WorkflowStep) -> "AIWorkflow":
        """添加步骤 ≈ pipeline.addStage()"""
        self.steps.append(step)
        return self  # 支持链式调用
    
    def run(self, initial_input: dict) -> dict:
        """执行工作流"""
        print(f"\n🔄 工作流 [{self.name}] 开始执行")
        print(f"   输入: {json.dumps(initial_input, ensure_ascii=False)[:80]}...")
        
        current_data = initial_input
        for step in self.steps:
            current_data = step.execute(current_data)
        
        print(f"   ✅ 工作流完成")
        return current_data


# 示例：文章生成工作流
def extract_keywords(data: dict) -> dict:
    """Step 1: 提取关键词（实际用 LLM）"""
    topic = data.get("topic", "")
    keywords = topic.split()[:3]  # 简化：取前 3 个词
    return {**data, "keywords": keywords}


def generate_outline(data: dict) -> dict:
    """Step 2: 生成大纲（实际用 LLM）"""
    keywords = data.get("keywords", [])
    outline = [f"1. {keywords[0]}的介绍" if keywords else "1. 介绍",
               "2. 核心概念",
               "3. 实际应用",
               "4. 总结"]
    return {**data, "outline": outline}


def generate_content(data: dict) -> dict:
    """Step 3: 生成内容（实际用 LLM）"""
    outline = data.get("outline", [])
    content = f"# {data.get('topic', '文章')}\n\n"
    for section in outline:
        content += f"## {section}\n这里是关于{section}的内容...\n\n"
    return {**data, "content": content[:200]}


def quality_check(data: dict) -> dict:
    """Step 4: 质量检查（实际用 LLM）"""
    content = data.get("content", "")
    return {
        **data,
        "quality": {
            "word_count": len(content),
            "has_title": content.startswith("#"),
            "sections": content.count("##"),
            "score": 8.5,
        }
    }


# 构建工作流
article_workflow = (
    AIWorkflow("文章生成")
    .add_step(WorkflowStep("提取关键词", extract_keywords))
    .add_step(WorkflowStep("生成大纲", generate_outline))
    .add_step(WorkflowStep("生成内容", generate_content))
    .add_step(WorkflowStep("质量检查", quality_check))
)

# 执行
result = article_workflow.run({"topic": "Python FastAPI 入门教程"})


# ============================================================
# 5. 架构模式选择指南
# ============================================================

print("\n" + "=" * 60)
print("5. 架构模式选择指南")
print("=" * 60)

print("""
┌──────────────┬──────────────────────┬──────────────────────┐
│  模式         │  适用场景             │  复杂度              │
├──────────────┼──────────────────────┼──────────────────────┤
│  单次调用     │  翻译、摘要、分类     │  ⭐                  │
│  Chatbot     │  客服、问答           │  ⭐⭐                │
│  RAG         │  知识库问答、文档搜索  │  ⭐⭐⭐              │
│  Agent       │  自动化任务、代码助手  │  ⭐⭐⭐⭐            │
│  Workflow    │  内容生成、数据处理    │  ⭐⭐⭐              │
│  Multi-Agent │  复杂协作任务         │  ⭐⭐⭐⭐⭐          │
└──────────────┴──────────────────────┴──────────────────────┘

入门建议：
  1. 先做 Chatbot（最简单，理解基本流程）
  2. 加上 RAG（最实用，企业需求最多）
  3. 学习 Agent（最有前景，但也最复杂）
  4. Workflow 按需使用

主流框架：
  - LangChain: 最流行的 LLM 应用框架（功能全但较重）
  - LlamaIndex: 专注 RAG 的框架（RAG 做得最好）
  - CrewAI: Multi-Agent 框架
  - Dify / Flowise: 低代码 AI 工作流平台
  
  作为工程师，建议先理解原理（今天学的），
  再用框架提效（后续项目中学）。
""")


print("\n✅ Day 5 - Part 5 完成！")
print("下一步: 06_exercises.py —— 动手练习巩固今天的知识")
