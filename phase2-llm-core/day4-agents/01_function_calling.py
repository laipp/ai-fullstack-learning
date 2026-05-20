"""
Phase 2 - Day 4: Function Calling —— 让 LLM 调用工具

LLM 本身只能生成文本。Function Calling 让 LLM 能"调用函数"：
  - 查天气、搜索、计算、操作数据库
  - LLM 决定调用哪个函数、传什么参数
  - 你执行函数，把结果返回给 LLM
  - LLM 基于结果生成最终回答

这是 Agent 的基础：LLM + 工具 = Agent

本文件内容：
  1. Function Calling 原理
  2. OpenAI 格式的工具定义
  3. 工具调用流程
  4. 多工具选择
  5. 并行工具调用
  6. 错误处理

运行方式: python 01_function_calling.py
依赖: pip install openai
"""

import json
from typing import Any
from dataclasses import dataclass

# ============================================================
# 1. Function Calling 原理
# ============================================================

print("=" * 60)
print("1. Function Calling 工作原理")
print("=" * 60)

print("""
传统 LLM 调用：
  用户 → LLM → 文本回答

Function Calling：
  用户 → LLM → "我需要调用 get_weather(city='北京')"
                    ↓ 你执行函数
              get_weather('北京') → {"temp": 25, "weather": "晴"}
                    ↓ 结果返回给 LLM
              LLM → "北京今天 25°C，天气晴朗。"

完整流程：
  ┌─────────────────────────────────────────────────┐
  │  1. 定义工具（告诉 LLM 有哪些函数可用）          │
  │  2. 发送消息 + 工具定义给 LLM                    │
  │  3. LLM 返回：要调用的函数名 + 参数              │
  │  4. 你执行函数，获取结果                         │
  │  5. 把结果发回给 LLM                            │
  │  6. LLM 生成最终回答                            │
  └─────────────────────────────────────────────────┘

注意：LLM 不会真的执行函数！
它只是告诉你"我想调用这个函数"，执行是你的代码做的。
""")


# ============================================================
# 2. 工具定义（OpenAI 格式）
# ============================================================

print("=" * 60)
print("2. 工具定义")
print("=" * 60)

print("""
工具定义 = 告诉 LLM 这个函数是干什么的、接受什么参数。
用 JSON Schema 描述参数格式。
""")

# 定义工具
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的当前天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如'北京'、'上海'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位",
                        "default": "celsius",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "在知识库中搜索相关信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2 + 3 * 4'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

print("定义了 3 个工具:")
for tool in tools:
    func = tool["function"]
    params = list(func["parameters"]["properties"].keys())
    print(f"  {func['name']}({', '.join(params)}): {func['description']}")


# ============================================================
# 3. 工具执行
# ============================================================

print("\n" + "=" * 60)
print("3. 工具执行引擎")
print("=" * 60)


# 实际的工具函数
def get_weather(city: str, unit: str = "celsius") -> dict:
    """获取天气（模拟）"""
    weather_data = {
        "北京": {"temp": 25, "weather": "晴", "humidity": 40},
        "上海": {"temp": 28, "weather": "多云", "humidity": 65},
        "深圳": {"temp": 32, "weather": "雷阵雨", "humidity": 80},
    }
    data = weather_data.get(city, {"temp": 20, "weather": "未知", "humidity": 50})
    if unit == "fahrenheit":
        data["temp"] = data["temp"] * 9 / 5 + 32
    data["city"] = city
    data["unit"] = unit
    return data


def search_knowledge(query: str, top_k: int = 3) -> list[dict]:
    """知识库搜索（模拟）"""
    knowledge = [
        {"content": "Python 是高级编程语言", "score": 0.9},
        {"content": "FastAPI 是 Web 框架", "score": 0.7},
        {"content": "LangChain 用于 LLM 应用", "score": 0.8},
    ]
    return knowledge[:top_k]


def calculate(expression: str) -> dict:
    """安全的数学计算"""
    try:
        # 只允许数学运算（安全）
        allowed_chars = set("0123456789+-*/().% ")
        if not all(c in allowed_chars for c in expression):
            return {"error": "不安全的表达式"}
        result = eval(expression)  # 生产环境用 sympy 或 ast
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}


# 工具注册表
TOOL_REGISTRY = {
    "get_weather": get_weather,
    "search_knowledge": search_knowledge,
    "calculate": calculate,
}


def execute_tool(name: str, arguments: dict) -> Any:
    """执行工具调用"""
    if name not in TOOL_REGISTRY:
        return {"error": f"未知工具: {name}"}
    
    try:
        func = TOOL_REGISTRY[name]
        result = func(**arguments)
        return result
    except Exception as e:
        return {"error": f"执行失败: {str(e)}"}


# 测试
print("工具执行测试:")
print(f"  get_weather: {execute_tool('get_weather', {'city': '北京'})}")
print(f"  calculate: {execute_tool('calculate', {'expression': '2 + 3 * 4'})}")
print(f"  search: {execute_tool('search_knowledge', {'query': 'Python', 'top_k': 2})}")


# ============================================================
# 4. 完整的 Function Calling 循环
# ============================================================

print("\n" + "=" * 60)
print("4. 完整的 Function Calling 循环")
print("=" * 60)

print("""
模拟 OpenAI 的 Function Calling 完整流程。
实际项目中用 openai.ChatCompletion.create()。
""")


class FunctionCallingAgent:
    """
    Function Calling Agent
    
    模拟 OpenAI 的工具调用流程
    """
    
    def __init__(self, tools: list[dict], tool_registry: dict):
        self.tools = tools
        self.tool_registry = tool_registry
        self.messages = []
    
    def _mock_llm_decision(self, user_message: str) -> dict:
        """
        模拟 LLM 的决策（实际用 OpenAI API）
        
        LLM 会返回：
          - 直接回答（不需要工具）
          - 工具调用请求
        """
        # 简单规则模拟 LLM 的工具选择
        if "天气" in user_message:
            # 提取城市名
            for city in ["北京", "上海", "深圳"]:
                if city in user_message:
                    return {
                        "type": "tool_call",
                        "tool_calls": [{
                            "id": "call_001",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"city": city}),
                            },
                        }],
                    }
            return {
                "type": "tool_call",
                "tool_calls": [{
                    "id": "call_001",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "北京"}),
                    },
                }],
            }
        
        elif "计算" in user_message or any(c in user_message for c in "+-*/"):
            # 提取数学表达式
            import re
            expr = re.findall(r'[\d+\-*/().]+', user_message)
            expression = expr[0] if expr else "1+1"
            return {
                "type": "tool_call",
                "tool_calls": [{
                    "id": "call_002",
                    "function": {
                        "name": "calculate",
                        "arguments": json.dumps({"expression": expression}),
                    },
                }],
            }
        
        elif "搜索" in user_message or "知识库" in user_message:
            return {
                "type": "tool_call",
                "tool_calls": [{
                    "id": "call_003",
                    "function": {
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": user_message, "top_k": 3}),
                    },
                }],
            }
        
        else:
            return {
                "type": "message",
                "content": f"关于'{user_message}'，我可以直接回答：这是一个有趣的问题。",
            }
    
    def _mock_llm_final(self, user_message: str, tool_results: list[dict]) -> str:
        """模拟 LLM 基于工具结果生成最终回答"""
        results_text = json.dumps(tool_results, ensure_ascii=False)
        return f"根据查询结果：{results_text[:200]}，我的回答是..."
    
    def chat(self, user_message: str) -> str:
        """完整的对话流程"""
        print(f"  [用户] {user_message}")
        
        # Step 1: LLM 决策
        decision = self._mock_llm_decision(user_message)
        
        if decision["type"] == "message":
            # 不需要工具，直接回答
            print(f"  [AI] 直接回答")
            return decision["content"]
        
        # Step 2: 执行工具调用
        tool_results = []
        for tool_call in decision["tool_calls"]:
            func_name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])
            
            print(f"  [工具调用] {func_name}({arguments})")
            result = execute_tool(func_name, arguments)
            print(f"  [工具结果] {result}")
            
            tool_results.append({
                "tool_call_id": tool_call["id"],
                "name": func_name,
                "result": result,
            })
        
        # Step 3: 基于工具结果生成最终回答
        final_answer = self._mock_llm_final(user_message, tool_results)
        print(f"  [AI] {final_answer[:100]}")
        
        return final_answer


# 测试
agent = FunctionCallingAgent(tools, TOOL_REGISTRY)

print("--- 测试 1: 天气查询 ---")
agent.chat("北京今天天气怎么样？")

print("\n--- 测试 2: 数学计算 ---")
agent.chat("帮我计算 15*4+20")

print("\n--- 测试 3: 知识库搜索 ---")
agent.chat("在知识库中搜索 Python 相关内容")

print("\n--- 测试 4: 直接回答 ---")
agent.chat("你好，介绍一下你自己")


# ============================================================
# 5. OpenAI 实际调用代码
# ============================================================

print("\n" + "=" * 60)
print("5. OpenAI 实际调用代码（参考）")
print("=" * 60)

openai_code = """
from openai import OpenAI
import json

client = OpenAI()

# Step 1: 发送消息 + 工具定义
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "北京今天天气怎么样？"}
    ],
    tools=tools,
    tool_choice="auto",  # auto / none / required / 指定函数
)

message = response.choices[0].message

# Step 2: 检查是否有工具调用
if message.tool_calls:
    # 执行每个工具调用
    tool_messages = []
    for tool_call in message.tool_calls:
        func_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        
        # 执行函数
        result = execute_tool(func_name, arguments)
        
        # 构建工具结果消息
        tool_messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result, ensure_ascii=False),
        })
    
    # Step 3: 把工具结果发回给 LLM
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "北京今天天气怎么样？"},
            message,  # 包含 tool_calls 的 assistant 消息
            *tool_messages,  # 工具执行结果
        ],
    )
    
    final_answer = response.choices[0].message.content
    print(final_answer)

else:
    # 不需要工具，直接回答
    print(message.content)
"""

print(openai_code)


# ============================================================
# 6. 最佳实践
# ============================================================

print("=" * 60)
print("6. Function Calling 最佳实践")
print("=" * 60)

print("""
1. 工具描述要清晰
   ❌ "搜索函数"
   ✅ "在公司知识库中搜索技术文档，返回最相关的结果"

2. 参数描述要具体
   ❌ "city: 城市"
   ✅ "city: 城市名称，如'北京'、'上海'、'深圳'"

3. 限制工具数量
   - 工具太多 LLM 容易选错
   - 推荐 5-10 个工具
   - 超过 10 个考虑分组或路由

4. 错误处理
   - 工具执行可能失败，要返回友好的错误信息
   - LLM 可能传错参数，做参数验证
   - 设置最大调用次数，防止无限循环

5. 安全
   - 不要让 LLM 直接执行任意代码
   - 对参数做白名单验证
   - 敏感操作需要确认

6. 成本控制
   - 每次工具调用 = 额外的 API 调用
   - 工具结果太长要截断
   - 考虑缓存常见查询的结果
""")


print("\n\n✅ Day 4 - Part 1 完成！")
print("下一步: 02_react_pattern.py —— ReAct: 推理 + 行动循环")
