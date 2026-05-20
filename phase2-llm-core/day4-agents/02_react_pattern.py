"""
Phase 2 - Day 4: ReAct 模式 —— 推理 + 行动的循环

Function Calling 是单次工具调用。
ReAct 是多步推理：思考 → 行动 → 观察 → 思考 → ...

ReAct = Reasoning + Acting
LLM 交替进行推理（思考下一步做什么）和行动（调用工具）。

本文件内容：
  1. ReAct 模式原理
  2. 从零实现 ReAct Agent
  3. 多步推理示例
  4. 停止条件与循环控制
  5. 与 LangChain Agent 的对比

运行方式: python 02_react_pattern.py
"""

import json
import re
from typing import Callable

# ============================================================
# 1. ReAct 模式原理
# ============================================================

print("=" * 60)
print("1. ReAct 模式原理")
print("=" * 60)

print("""
ReAct 的核心循环：

  ┌─────────────────────────────────────────────┐
  │                                             │
  │  Thought: 我需要先查北京的天气...            │
  │      ↓                                     │
  │  Action: get_weather(city="北京")            │
  │      ↓                                     │
  │  Observation: {"temp": 25, "weather": "晴"} │
  │      ↓                                     │
  │  Thought: 天气是晴天25度，用户还问了穿什么... │
  │      ↓                                     │
  │  Action: search(query="25度穿什么")          │
  │      ↓                                     │
  │  Observation: {"result": "建议穿薄外套"}     │
  │      ↓                                     │
  │  Thought: 我有了所有信息，可以回答了          │
  │      ↓                                     │
  │  Final Answer: 北京今天25°C晴天，建议穿...   │
  │                                             │
  └─────────────────────────────────────────────┘

和 Function Calling 的区别：
  Function Calling: LLM 一次决定调用什么 → 执行 → 回答
  ReAct: LLM 可以多次思考和行动，逐步解决复杂问题

ReAct 的 Prompt 模板：
  "你是一个助手，可以使用以下工具：
   {工具列表}
   
   请按以下格式回答：
   Thought: 思考过程
   Action: 工具名[参数]
   Observation: 工具返回结果
   ... (可以重复多次)
   Thought: 我现在知道答案了
   Final Answer: 最终回答"
""")


# ============================================================
# 2. 从零实现 ReAct Agent
# ============================================================

print("=" * 60)
print("2. 从零实现 ReAct Agent")
print("=" * 60)


class Tool:
    """工具定义"""
    
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func
    
    def run(self, input_str: str) -> str:
        """执行工具"""
        try:
            result = self.func(input_str)
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"


# 定义工具
def search_tool(query: str) -> str:
    """模拟搜索"""
    knowledge = {
        "Python": "Python 是高级编程语言，适合 AI 开发",
        "天气": "北京今天 25°C，晴天",
        "穿衣": "25度建议穿薄外套或长袖",
        "LangChain": "LangChain 是 LLM 应用开发框架",
        "RAG": "RAG 是检索增强生成技术",
    }
    for key, value in knowledge.items():
        if key in query:
            return value
    return f"未找到关于 '{query}' 的信息"


def calculator_tool(expression: str) -> str:
    """计算器"""
    try:
        allowed = set("0123456789+-*/().% ")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "不安全的表达式"
    except:
        return "计算错误"


def weather_tool(city: str) -> str:
    """天气查询"""
    weather = {"北京": "25°C 晴", "上海": "28°C 多云", "深圳": "32°C 雷阵雨"}
    return weather.get(city.strip(), f"{city}: 未知")


tools = [
    Tool("Search", "搜索知识库获取信息", search_tool),
    Tool("Calculator", "执行数学计算", calculator_tool),
    Tool("Weather", "查询城市天气", weather_tool),
]


class ReActAgent:
    """
    ReAct Agent 实现
    
    核心循环：Thought → Action → Observation → ... → Final Answer
    """
    
    def __init__(self, tools: list[Tool], max_steps: int = 5):
        self.tools = {tool.name: tool for tool in tools}
        self.max_steps = max_steps
    
    def _build_system_prompt(self) -> str:
        """构建 System Prompt"""
        tool_descriptions = "\n".join([
            f"  - {tool.name}: {tool.description}"
            for tool in self.tools.values()
        ])
        
        return f"""你是一个智能助手，可以使用以下工具来回答问题：

{tool_descriptions}

请严格按照以下格式回答：

Thought: 思考你需要做什么
Action: 工具名[输入参数]
Observation: (工具返回的结果，由系统填充)
... (可以重复 Thought/Action/Observation)
Thought: 我现在知道最终答案了
Final Answer: 你的最终回答

重要规则：
1. 每次只调用一个工具
2. 如果不需要工具，直接给出 Final Answer
3. 最多使用 {self.max_steps} 次工具"""
    
    def _mock_llm_step(self, messages: list[str], step: int) -> str:
        """
        模拟 LLM 的推理步骤
        实际项目中这里调用 OpenAI API
        """
        context = "\n".join(messages)
        
        # 根据上下文模拟 LLM 的推理
        if step == 0:
            if "天气" in context and "穿" in context:
                return "Thought: 用户想知道天气和穿衣建议。我先查天气。\nAction: Weather[北京]"
            elif "天气" in context:
                city = "北京"
                for c in ["北京", "上海", "深圳"]:
                    if c in context:
                        city = c
                        break
                return f"Thought: 用户想知道{city}的天气。\nAction: Weather[{city}]"
            elif "计算" in context or "+" in context or "*" in context:
                expr = re.findall(r'[\d+\-*/().]+', context)
                expression = expr[-1] if expr else "1+1"
                return f"Thought: 用户需要计算。\nAction: Calculator[{expression}]"
            else:
                return "Thought: 我可以直接回答这个问题。\nFinal Answer: 这是一个有趣的问题，让我来回答。"
        
        elif step == 1:
            if "天气" in context and "穿" in context:
                return "Thought: 我知道了天气，现在查穿衣建议。\nAction: Search[穿衣]"
            else:
                # 有了工具结果，给出最终答案
                return "Thought: 我已经有了需要的信息。\nFinal Answer: 根据查询结果，这是我的回答。"
        
        else:
            return "Thought: 我已经收集了足够的信息。\nFinal Answer: 综合以上信息，这是我的最终回答。"
    
    def _parse_action(self, text: str) -> tuple[str, str] | None:
        """解析 Action: ToolName[input]"""
        match = re.search(r'Action:\s*(\w+)\[(.+?)\]', text)
        if match:
            return match.group(1), match.group(2)
        return None
    
    def _parse_final_answer(self, text: str) -> str | None:
        """解析 Final Answer"""
        match = re.search(r'Final Answer:\s*(.+)', text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None
    
    def run(self, question: str) -> str:
        """运行 Agent"""
        print(f"\n{'─' * 50}")
        print(f"问题: {question}")
        print(f"{'─' * 50}")
        
        messages = [
            f"System: {self._build_system_prompt()}",
            f"User: {question}",
        ]
        
        for step in range(self.max_steps):
            # LLM 生成下一步
            llm_output = self._mock_llm_step(messages, step)
            print(f"\n[Step {step + 1}]")
            print(f"  {llm_output}")
            
            # 检查是否有 Final Answer
            final_answer = self._parse_final_answer(llm_output)
            if final_answer:
                print(f"\n✅ 最终答案: {final_answer}")
                return final_answer
            
            # 解析 Action
            action = self._parse_action(llm_output)
            if action:
                tool_name, tool_input = action
                
                # 执行工具
                if tool_name in self.tools:
                    observation = self.tools[tool_name].run(tool_input)
                else:
                    observation = f"Error: 未知工具 '{tool_name}'"
                
                print(f"  Observation: {observation}")
                messages.append(f"{llm_output}\nObservation: {observation}")
            else:
                messages.append(llm_output)
        
        return "达到最大步数，无法完成任务。"


# 测试
agent = ReActAgent(tools, max_steps=5)

agent.run("北京今天天气怎么样？")
agent.run("帮我计算 15*4+20")
agent.run("北京天气怎么样？我该穿什么？")


# ============================================================
# 3. ReAct 的关键设计
# ============================================================

print("\n\n" + "=" * 60)
print("3. ReAct 关键设计要点")
print("=" * 60)

print("""
1. 停止条件
   - 出现 "Final Answer" → 结束
   - 达到最大步数 → 强制结束
   - 连续失败 N 次 → 结束并报错

2. 错误恢复
   - 工具调用失败 → 告诉 LLM 失败原因，让它换个方式
   - 参数格式错误 → 提示正确格式
   - 工具不存在 → 列出可用工具

3. 上下文管理
   - 每步的 Thought/Action/Observation 都加入上下文
   - 上下文太长时需要裁剪（保留最近 N 步）
   - 关键信息不能丢

4. 与 LangChain Agent 的关系
   LangChain 的 Agent 就是 ReAct 模式的封装：
   
   from langchain.agents import create_react_agent
   agent = create_react_agent(llm, tools, prompt)
   
   底层原理完全一样，只是框架帮你处理了解析和循环。

5. 什么时候用 ReAct vs Function Calling？
   - 单步工具调用 → Function Calling（简单直接）
   - 多步推理、需要中间思考 → ReAct
   - 复杂任务分解 → ReAct
""")


print("\n\n✅ Day 4 - Part 2 完成！")
print("下一步: 03_tool_creation.py —— 自定义工具开发")
