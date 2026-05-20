# Day 4 Agent 开发速查表

## Function Calling 流程

```
用户消息 → LLM（带工具定义）→ 工具调用请求
                                    ↓ 执行工具
                              工具结果 → LLM → 最终回答
```

## OpenAI 工具定义格式

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取城市天气",  # 描述要清晰！
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]
```

## OpenAI Function Calling 调用

```python
from openai import OpenAI
import json

client = OpenAI()

# Step 1: 发送
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "北京天气"}],
    tools=tools,
    tool_choice="auto",
)

# Step 2: 检查工具调用
msg = response.choices[0].message
if msg.tool_calls:
    for tc in msg.tool_calls:
        name = tc.function.name
        args = json.loads(tc.function.arguments)
        result = execute_tool(name, args)
        
    # Step 3: 返回结果
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "北京天气"},
            msg,
            {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)},
        ],
    )
```

## tool_choice 选项

| 值 | 含义 |
|----|------|
| `"auto"` | LLM 自己决定是否调用工具 |
| `"none"` | 禁止调用工具 |
| `"required"` | 必须调用工具 |
| `{"type": "function", "function": {"name": "xxx"}}` | 指定调用某个工具 |

## ReAct 模式

```
Thought: 我需要查天气
Action: Weather[北京]
Observation: 25°C 晴
Thought: 我知道答案了
Final Answer: 北京今天25度晴天
```

## ReAct Prompt 模板

```
你可以使用以下工具：
- Search: 搜索信息
- Calculator: 数学计算

格式：
Thought: 思考
Action: 工具名[参数]
Observation: (系统填充)
...
Final Answer: 最终回答
```

## ReAct Agent 核心循环

```python
for step in range(max_steps):
    # 1. LLM 生成 Thought + Action
    output = llm(messages)
    
    # 2. 检查是否结束
    if "Final Answer" in output:
        return parse_final_answer(output)
    
    # 3. 解析并执行 Action
    tool_name, tool_input = parse_action(output)
    observation = tools[tool_name].run(tool_input)
    
    # 4. 加入上下文
    messages.append(f"{output}\nObservation: {observation}")
```

## Agent 记忆类型

| 类型 | 说明 | 实现 |
|------|------|------|
| 短期记忆 | 当前对话的上下文 | messages 列表 |
| 工作记忆 | 当前任务的中间状态 | scratchpad |
| 长期记忆 | 跨对话的知识 | 向量数据库 |

## 工具设计原则

1. **单一职责**：每个工具只做一件事
2. **描述清晰**：LLM 靠描述选择工具
3. **参数简单**：尽量用基本类型
4. **错误友好**：返回有意义的错误信息
5. **幂等安全**：同样的输入同样的输出

## 错误处理

```python
def execute_tool(name, args):
    try:
        # 参数验证
        validate_args(name, args)
        # 执行
        result = tools[name](**args)
        return {"status": "success", "result": result}
    except ValidationError as e:
        return {"status": "error", "message": f"参数错误: {e}"}
    except TimeoutError:
        return {"status": "error", "message": "工具执行超时"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
```

## Agent 自我修正

```python
# 如果工具调用失败，把错误信息告诉 LLM
if result["status"] == "error":
    messages.append(f"Observation: 工具调用失败: {result['message']}")
    # LLM 会看到错误，尝试换个方式
```

## Function Calling vs ReAct

| 维度 | Function Calling | ReAct |
|------|-----------------|-------|
| 步骤 | 单步 | 多步 |
| 推理 | 隐式 | 显式（Thought） |
| 复杂度 | 低 | 中 |
| 适用 | 简单工具调用 | 复杂推理任务 |
| 可解释性 | 低 | 高（有思考过程）|

## 常见坑

1. **工具描述不清** → LLM 选错工具
2. **不设最大步数** → 无限循环
3. **上下文太长** → token 爆炸
4. **不处理工具错误** → Agent 卡住
5. **工具太多** → LLM 选择困难（建议 <10 个）
6. **不做参数验证** → 安全风险
