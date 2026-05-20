"""
Day 5: Prompt Engineering —— LLM 时代最重要的技能

作为前端工程师，你每天都在写"指令"让浏览器渲染 UI。
Prompt Engineering 也是写"指令"，只不过对象从浏览器变成了 LLM。

前端类比：
  - 好的 Props → 好的组件渲染
  - 好的 Prompt → 好的 LLM 输出
  - Props 设计不好 → 组件行为不可预测
  - Prompt 写不好 → LLM 输出质量差

本文件内容：
  1. Prompt 的基本结构
  2. 六大 Prompt 技巧
  3. System Prompt 设计
  4. 用 Python 构建 Prompt 模板
  5. 常见 Prompt 模式

运行方式: python 01_prompt_engineering.py
"""

# ============================================================
# 1. Prompt 的基本结构
# ============================================================

print("=" * 60)
print("1. Prompt 的基本结构")
print("=" * 60)

print("""
一个好的 Prompt 通常包含这些部分：

  ┌─────────────────────────────────────────────┐
  │  Role（角色）                                │
  │  "你是一个资深的 Python 后端工程师"            │
  ├─────────────────────────────────────────────┤
  │  Context（上下文）                            │
  │  "我们在开发一个电商平台的用户系统"             │
  ├─────────────────────────────────────────────┤
  │  Task（任务）                                 │
  │  "请帮我设计用户注册的 API 接口"               │
  ├─────────────────────────────────────────────┤
  │  Format（格式要求）                           │
  │  "用 FastAPI 代码实现，包含 Pydantic 模型"     │
  ├─────────────────────────────────────────────┤
  │  Constraints（约束条件）                      │
  │  "密码至少 8 位，邮箱必须唯一"                 │
  └─────────────────────────────────────────────┘

前端类比：
  Role       ≈ 组件的 displayName / 类型
  Context    ≈ 父组件传递的上下文 (React Context)
  Task       ≈ 组件要渲染的内容
  Format     ≈ 组件的 className / style
  Constraints ≈ Props 的 validation / PropTypes
""")


# ============================================================
# 2. 六大 Prompt 技巧
# ============================================================

print("=" * 60)
print("2. 六大 Prompt 技巧")
print("=" * 60)

# 用 Python 数据结构来组织 Prompt 技巧
techniques = [
    {
        "name": "1. 明确指令 (Be Specific)",
        "bad": "写一个函数",
        "good": "用 Python 写一个函数，接收一个字符串列表，返回去重后按字母排序的列表，包含类型提示",
        "frontend_analogy": "≈ 给组件传完整的 Props，而不是让组件自己猜",
    },
    {
        "name": "2. Few-Shot 示例",
        "bad": "把英文翻译成中文",
        "good": """把英文翻译成中文，参考以下示例：
  输入: "Hello, how are you?"
  输出: "你好，你怎么样？"
  输入: "I love programming"
  输出: "我热爱编程"
  输入: "The weather is nice today"
  输出: """,
        "frontend_analogy": "≈ Storybook 里的 Stories，给组件展示期望的渲染效果",
    },
    {
        "name": "3. Chain of Thought (思维链)",
        "bad": "这道数学题答案是什么？",
        "good": "请一步一步思考这道数学题，先分析已知条件，再列出解题步骤，最后给出答案",
        "frontend_analogy": "≈ 在代码里加 console.log 调试，让过程可见",
    },
    {
        "name": "4. 角色扮演 (Role Playing)",
        "bad": "帮我 review 这段代码",
        "good": "你是一个有 10 年经验的 Python 后端架构师，请从性能、安全性、可维护性三个角度 review 这段代码",
        "frontend_analogy": "≈ 给组件设置 theme/variant，改变行为模式",
    },
    {
        "name": "5. 输出格式控制",
        "bad": "列出 Python 的优点",
        "good": """列出 Python 的 5 个优点，用以下 JSON 格式输出：
[{"point": "优点名称", "description": "一句话描述", "example": "代码示例"}]""",
        "frontend_analogy": "≈ 定义 API 的 Response Schema / TypeScript interface",
    },
    {
        "name": "6. 分步拆解 (Task Decomposition)",
        "bad": "帮我做一个完整的用户系统",
        "good": """帮我做一个用户系统，分步进行：
  Step 1: 先设计数据库模型
  Step 2: 实现注册接口
  Step 3: 实现登录接口
  Step 4: 实现 JWT 认证
  现在先做 Step 1""",
        "frontend_analogy": "≈ 把大组件拆成小组件，逐个实现",
    },
]

for tech in techniques:
    print(f"\n{'─' * 50}")
    print(f"  {tech['name']}")
    print(f"  {tech['frontend_analogy']}")
    print(f"  ❌ 差: {tech['bad']}")
    good_preview = tech['good'][:80] + "..." if len(tech['good']) > 80 else tech['good']
    print(f"  ✅ 好: {good_preview}")


# ============================================================
# 3. System Prompt 设计
# ============================================================

print("\n\n" + "=" * 60)
print("3. System Prompt —— LLM 的'全局配置'")
print("=" * 60)

print("""
System Prompt ≈ React 的 Context Provider / 全局 CSS 变量
它设定了 LLM 的"基础人格"和"行为规范"

LLM API 的消息结构：
  messages = [
    {"role": "system",    "content": "你是..."},   ← 全局设定
    {"role": "user",      "content": "请帮我..."},  ← 用户输入
    {"role": "assistant", "content": "好的..."},    ← LLM 回复
    {"role": "user",      "content": "继续..."},    ← 多轮对话
  ]

前端类比：
  system    ≈ <ThemeProvider> / 全局 CSS 变量
  user      ≈ 用户事件 (onClick, onChange)
  assistant ≈ 组件的渲染输出
""")

# 一个好的 System Prompt 模板
system_prompt_template = """
你是一个 {role}。

## 背景
{context}

## 你的职责
{responsibilities}

## 输出规范
{output_format}

## 约束
{constraints}
"""

# 实际例子：代码审查助手
code_review_prompt = system_prompt_template.format(
    role="资深 Python 后端工程师，专注于代码质量和最佳实践",
    context="用户会发送 Python 代码片段，你需要进行代码审查。",
    responsibilities="""
- 检查代码的正确性和潜在 bug
- 评估代码的可读性和可维护性
- 检查安全隐患（SQL 注入、XSS 等）
- 提出具体的改进建议""",
    output_format="""
用以下格式输出：
1. 总体评价（一句话）
2. 问题列表（按严重程度排序）
3. 改进建议（附代码示例）""",
    constraints="""
- 只关注代码质量，不要重写整个代码
- 用中文回复
- 每个问题都要给出具体的修改建议"""
)

print("示例 System Prompt（代码审查助手）:")
print(code_review_prompt)


# ============================================================
# 4. 用 Python 构建 Prompt 模板
# ============================================================

print("=" * 60)
print("4. Prompt 模板系统")
print("=" * 60)

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Message:
    """单条消息 ≈ 一个 React 组件的 Props"""
    role: str       # "system" | "user" | "assistant"
    content: str


@dataclass
class PromptTemplate:
    """
    Prompt 模板 ≈ React 组件
    
    前端类比：
      const UserCard = ({ name, role }) => (
        <div>{name} - {role}</div>
      )
      
    Prompt 模板：
      template = "你好 {name}，你的角色是 {role}"
      template.format(name="Alice", role="工程师")
    """
    template: str
    variables: list[str] = field(default_factory=list)
    
    def render(self, **kwargs) -> str:
        """渲染模板 ≈ React 的 render()"""
        missing = [v for v in self.variables if v not in kwargs]
        if missing:
            raise ValueError(f"缺少变量: {missing}")
        return self.template.format(**kwargs)


# --- 实用 Prompt 模板 ---

# 模板 1: 代码生成
code_gen_template = PromptTemplate(
    template="""请用 {language} 实现以下功能：

功能描述：{description}

要求：
- 包含完整的类型提示
- 包含 docstring 文档
- 包含错误处理
- 遵循 {language} 的最佳实践

{extra_requirements}""",
    variables=["language", "description", "extra_requirements"],
)

# 模板 2: 文本分析
analysis_template = PromptTemplate(
    template="""请分析以下{content_type}：

---
{content}
---

分析维度：
{dimensions}

输出格式：JSON
{{
  "summary": "一句话总结",
  "analysis": [
    {{"dimension": "维度名", "score": "1-10", "comment": "评价"}}
  ],
  "suggestions": ["建议1", "建议2"]
}}""",
    variables=["content_type", "content", "dimensions"],
)

# 模板 3: Few-Shot 分类
classification_template = PromptTemplate(
    template="""你是一个文本分类器。请将用户输入分类到以下类别之一：
{categories}

示例：
{examples}

现在请分类：
输入: "{input_text}"
类别: """,
    variables=["categories", "examples", "input_text"],
)

# 演示
print("--- 代码生成 Prompt ---")
prompt1 = code_gen_template.render(
    language="Python",
    description="一个 LRU 缓存装饰器，支持设置最大缓存数量和过期时间",
    extra_requirements="- 线程安全\n- 支持异步函数",
)
print(prompt1[:200] + "...\n")

print("--- 文本分类 Prompt ---")
prompt2 = classification_template.render(
    categories="[积极, 消极, 中性]",
    examples="""输入: "这个产品太棒了！" → 类别: 积极
输入: "质量很差，不推荐" → 类别: 消极
输入: "还行吧，一般般" → 类别: 中性""",
    input_text="今天天气不错，心情很好",
)
print(prompt2)


# ============================================================
# 5. 常见 Prompt 模式
# ============================================================

print("\n" + "=" * 60)
print("5. 常见 Prompt 模式（设计模式）")
print("=" * 60)

print("""
就像前端有设计模式（HOC、Render Props、Hooks），
Prompt 也有常见的设计模式：

1. Zero-Shot（零样本）
   直接问，不给示例
   "把这段英文翻译成中文: Hello World"
   适用：简单任务

2. Few-Shot（少样本）
   给几个示例，让 LLM 学习模式
   "示例1: ... → ... 示例2: ... → ... 现在: ..."
   适用：需要特定格式或风格的任务

3. Chain of Thought (CoT)
   让 LLM 展示推理过程
   "请一步一步思考..."
   适用：复杂推理、数学、逻辑题

4. ReAct (Reasoning + Acting)
   思考 → 行动 → 观察 → 思考 → ...
   "思考: 我需要... 行动: 调用搜索API... 观察: 结果是..."
   适用：需要调用工具的 Agent

5. Self-Consistency（自洽性）
   让 LLM 多次回答，取多数一致的答案
   适用：需要高可靠性的场景

6. Tree of Thought (ToT)
   探索多条推理路径，选最优的
   适用：复杂决策问题

对于 AI 工程师，最常用的是 1-4。
""")


# ============================================================
# 6. Prompt 调试技巧
# ============================================================

print("=" * 60)
print("6. Prompt 调试技巧")
print("=" * 60)

print("""
Prompt 调试 ≈ 前端调试 CSS

常见问题和解决方案：

  问题                    │ 解决方案
  ────────────────────────┼──────────────────────────
  输出太长/太短            │ 明确指定长度："用 3 句话总结"
  格式不对                │ 给出格式示例 + "严格按此格式"
  答非所问                │ 重新组织 Prompt 结构，任务放最前面
  输出不稳定              │ 降低 temperature，增加示例
  幻觉（编造事实）         │ 加约束 "如果不确定请说不知道"
  忽略部分指令             │ 用编号列表，关键指令加粗或大写
  中英文混杂              │ 明确指定 "全部用中文回复"

调试流程：
  1. 先写一个简单的 Prompt
  2. 测试输出是否符合预期
  3. 逐步添加约束和示例
  4. 记录有效的 Prompt 模式（≈ 组件库）
  5. 版本管理你的 Prompt（≈ Git）
""")


# ============================================================
# 7. 实战：构建一个 Prompt 管理器
# ============================================================

print("=" * 60)
print("7. 实战：Prompt 管理器")
print("=" * 60)


class PromptManager:
    """
    Prompt 管理器 ≈ 前端的组件库
    统一管理和复用 Prompt 模板
    """
    
    def __init__(self):
        self._templates: dict[str, PromptTemplate] = {}
        self._system_prompts: dict[str, str] = {}
    
    def register_template(self, name: str, template: PromptTemplate):
        """注册模板 ≈ 注册组件"""
        self._templates[name] = template
    
    def register_system_prompt(self, name: str, prompt: str):
        """注册 System Prompt ≈ 注册 Theme"""
        self._system_prompts[name] = prompt
    
    def build_messages(
        self,
        system_name: str,
        template_name: str,
        history: Optional[list[Message]] = None,
        **kwargs,
    ) -> list[dict]:
        """
        构建完整的消息列表 ≈ 渲染完整的页面
        
        返回格式和 OpenAI / Claude API 兼容
        """
        messages = []
        
        # System Prompt
        if system_name in self._system_prompts:
            messages.append({
                "role": "system",
                "content": self._system_prompts[system_name],
            })
        
        # 历史消息
        if history:
            for msg in history:
                messages.append({"role": msg.role, "content": msg.content})
        
        # 当前用户消息
        if template_name in self._templates:
            content = self._templates[template_name].render(**kwargs)
            messages.append({"role": "user", "content": content})
        
        return messages
    
    def list_templates(self) -> list[str]:
        return list(self._templates.keys())
    
    def list_system_prompts(self) -> list[str]:
        return list(self._system_prompts.keys())


# 使用示例
pm = PromptManager()

# 注册 System Prompt
pm.register_system_prompt("code_reviewer", 
    "你是一个资深 Python 工程师，专注于代码审查。用中文回复。")
pm.register_system_prompt("translator",
    "你是一个专业翻译，擅长中英互译。保持原文的语气和风格。")

# 注册模板
pm.register_template("code_review", PromptTemplate(
    template="请审查以下 {language} 代码：\n\n```{language}\n{code}\n```\n\n重点关注：{focus}",
    variables=["language", "code", "focus"],
))
pm.register_template("translate", PromptTemplate(
    template="请将以下{source_lang}翻译成{target_lang}：\n\n{text}",
    variables=["source_lang", "target_lang", "text"],
))

# 构建消息
messages = pm.build_messages(
    system_name="code_reviewer",
    template_name="code_review",
    language="python",
    code='def add(a, b): return a + b',
    focus="类型提示、错误处理、文档",
)

print("构建的消息列表（可直接发给 LLM API）:")
for msg in messages:
    print(f"  [{msg['role']}]: {msg['content'][:80]}...")

print(f"\n已注册模板: {pm.list_templates()}")
print(f"已注册 System Prompt: {pm.list_system_prompts()}")


print("\n\n✅ Day 5 - Part 1 完成！")
print("下一步: 02_embeddings_and_vectors.py —— Embedding 和向量数据库")
