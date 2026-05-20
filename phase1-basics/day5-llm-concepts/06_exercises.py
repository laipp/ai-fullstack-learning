"""
Day 5 练习题 —— 动手巩固 LLM 工程概念

每道题都有提示和验证，写完后运行 python 06_exercises.py 验证。
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass, field
from typing import Optional

# ============================================================
# 练习 1: Prompt 模板
# ============================================================
# 实现一个 Prompt 模板类，支持变量替换和验证
#
# 要求：
# 1. 支持 {variable} 格式的变量
# 2. render() 时检查是否所有变量都提供了
# 3. 支持默认值

class PromptTemplate:
    """
    Prompt 模板
    
    用法：
      tpl = PromptTemplate(
          "你是{role}，请用{language}回答：{question}",
          defaults={"language": "中文"}
      )
      result = tpl.render(role="Python专家", question="什么是装饰器？")
    """
    
    def __init__(self, template: str, defaults: dict = None):
        self.template = template
        self.defaults = defaults or {}
        # 提取模板中的变量名
        import re
        self.variables = re.findall(r'\{(\w+)\}', template)
    
    def render(self, **kwargs) -> str:
        """渲染模板，替换变量"""
        # 合并默认值和传入的参数
        params = {**self.defaults, **kwargs}
        
        # 检查是否所有变量都有值
        missing = [v for v in self.variables if v not in params]
        if missing:
            raise ValueError(f"缺少变量: {missing}")
        
        return self.template.format(**params)
    
    def get_variables(self) -> list[str]:
        """返回所有变量名"""
        return self.variables


# 验证
tpl = PromptTemplate(
    "你是{role}，请用{language}回答：{question}",
    defaults={"language": "中文"}
)

# 测试 1: 正常渲染
result = tpl.render(role="Python专家", question="什么是装饰器？")
assert "Python专家" in result
assert "中文" in result
assert "什么是装饰器" in result

# 测试 2: 使用默认值
result2 = tpl.render(role="AI助手", question="你好")
assert "中文" in result2  # 使用默认值

# 测试 3: 覆盖默认值
result3 = tpl.render(role="翻译", language="英文", question="Hello")
assert "英文" in result3

# 测试 4: 缺少变量应报错
try:
    tpl.render(role="测试")  # 缺少 question
    assert False, "应该抛出 ValueError"
except ValueError as e:
    assert "question" in str(e)

# 测试 5: 获取变量列表
vars = tpl.get_variables()
assert "role" in vars
assert "language" in vars
assert "question" in vars

print("✅ 练习 1 通过")


# ============================================================
# 练习 2: 语义搜索引擎
# ============================================================
# 实现一个简单的语义搜索引擎
#
# 要求：
# 1. 支持添加文档（带 id 和 metadata）
# 2. 支持语义搜索，返回 top_k 个最相关的文档
# 3. 支持按 metadata 过滤

@dataclass
class Document:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)


class SemanticSearch:
    """语义搜索引擎"""
    
    def __init__(self):
        self.documents: list[Document] = []
        self.vectorizer = TfidfVectorizer()
        self._vectors = None
        self._is_indexed = False
    
    def add_documents(self, docs: list[Document]):
        """添加文档"""
        self.documents.extend(docs)
        self._is_indexed = False  # 需要重新索引
    
    def build_index(self):
        """建立索引"""
        if not self.documents:
            return
        texts = [doc.content for doc in self.documents]
        self._vectors = self.vectorizer.fit_transform(texts)
        self._is_indexed = True
    
    def search(
        self,
        query: str,
        top_k: int = 3,
        filter_metadata: dict = None,
    ) -> list[dict]:
        """
        语义搜索
        
        返回: [{"document": Document, "score": float}, ...]
        """
        if not self._is_indexed:
            self.build_index()
        
        if not self.documents:
            return []
        
        # 向量化查询
        query_vec = self.vectorizer.transform([query])
        
        # 计算相似度
        similarities = cosine_similarity(query_vec, self._vectors)[0]
        
        # 构建结果
        results = []
        for i, (doc, score) in enumerate(zip(self.documents, similarities)):
            # metadata 过滤
            if filter_metadata:
                match = all(
                    doc.metadata.get(k) == v
                    for k, v in filter_metadata.items()
                )
                if not match:
                    continue
            
            results.append({"document": doc, "score": float(score)})
        
        # 按相似度排序
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]


# 测试数据
docs = [
    Document("1", "Python 是一门优雅的编程语言，适合 AI 开发", {"category": "编程"}),
    Document("2", "JavaScript 是前端开发的核心语言", {"category": "编程"}),
    Document("3", "React 是流行的前端 UI 框架", {"category": "前端"}),
    Document("4", "FastAPI 是 Python 的 Web 框架", {"category": "编程"}),
    Document("5", "机器学习需要大量数据和算力", {"category": "AI"}),
    Document("6", "深度学习是 AI 的重要分支", {"category": "AI"}),
]

engine = SemanticSearch()
engine.add_documents(docs)
engine.build_index()

# 测试 1: 基本搜索
results = engine.search("Python 编程", top_k=3)
assert len(results) > 0
assert len(results) <= 3
# Python 相关的文档应该排在前面
assert any("Python" in r["document"].content for r in results)

# 测试 2: metadata 过滤
ai_results = engine.search("学习", top_k=10, filter_metadata={"category": "AI"})
assert all(r["document"].metadata["category"] == "AI" for r in ai_results)

# 测试 3: 空查询
empty_engine = SemanticSearch()
assert empty_engine.search("test") == []

print("✅ 练习 2 通过")


# ============================================================
# 练习 3: 对话管理器
# ============================================================
# 实现一个对话管理器，支持多轮对话和上下文窗口管理
#
# 要求：
# 1. 维护对话历史
# 2. 支持设置最大历史长度
# 3. 超过长度时自动裁剪（保留最近的消息）
# 4. 始终保留 system prompt

@dataclass
class ChatMessage:
    role: str
    content: str


class ConversationManager:
    """对话管理器"""
    
    def __init__(self, system_prompt: str = "", max_messages: int = 10):
        self.system_prompt = system_prompt
        self.max_messages = max_messages
        self.messages: list[ChatMessage] = []
    
    def add_message(self, role: str, content: str):
        """添加消息"""
        self.messages.append(ChatMessage(role=role, content=content))
        self._trim()
    
    def _trim(self):
        """裁剪历史，保留最近的消息"""
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_messages_for_api(self) -> list[dict]:
        """
        获取发送给 LLM API 的消息列表
        格式: [{"role": "system", "content": "..."}, {"role": "user", ...}, ...]
        """
        result = []
        if self.system_prompt:
            result.append({"role": "system", "content": self.system_prompt})
        for msg in self.messages:
            result.append({"role": msg.role, "content": msg.content})
        return result
    
    def get_last_message(self) -> Optional[ChatMessage]:
        """获取最后一条消息"""
        return self.messages[-1] if self.messages else None
    
    def clear(self):
        """清空对话历史"""
        self.messages = []
    
    def message_count(self) -> int:
        """返回消息数量（不含 system prompt）"""
        return len(self.messages)


# 测试
conv = ConversationManager(system_prompt="你是AI助手", max_messages=4)

# 测试 1: 添加消息
conv.add_message("user", "你好")
conv.add_message("assistant", "你好！有什么可以帮你的？")
assert conv.message_count() == 2

# 测试 2: API 格式
api_messages = conv.get_messages_for_api()
assert api_messages[0]["role"] == "system"  # system prompt 在最前面
assert api_messages[0]["content"] == "你是AI助手"
assert len(api_messages) == 3  # system + 2 messages

# 测试 3: 自动裁剪
for i in range(10):
    conv.add_message("user", f"消息 {i}")
    conv.add_message("assistant", f"回复 {i}")

assert conv.message_count() <= 4  # 不超过 max_messages

# 测试 4: system prompt 始终存在
api_messages = conv.get_messages_for_api()
assert api_messages[0]["role"] == "system"

# 测试 5: 清空
conv.clear()
assert conv.message_count() == 0
# 清空后 system prompt 仍然在
api_messages = conv.get_messages_for_api()
assert len(api_messages) == 1  # 只有 system prompt
assert api_messages[0]["role"] == "system"

# 测试 6: 最后一条消息
conv.add_message("user", "最后的消息")
last = conv.get_last_message()
assert last is not None
assert last.content == "最后的消息"

print("✅ 练习 3 通过")


# ============================================================
# 练习 4: RAG Pipeline
# ============================================================
# 把前面的组件组合起来，实现一个完整的 RAG 查询流程
#
# 要求：
# 1. 接收知识库文档列表
# 2. 建立向量索引
# 3. 根据用户问题检索相关文档
# 4. 构建包含上下文的 Prompt
# 5. 返回构建好的 Prompt 和引用来源

class SimpleRAG:
    """简单的 RAG 系统"""
    
    def __init__(self, system_prompt: str = ""):
        self.system_prompt = system_prompt
        self.search_engine = SemanticSearch()
        self._documents_added = False
    
    def add_knowledge(self, documents: list[Document]):
        """添加知识库文档"""
        self.search_engine.add_documents(documents)
        self.search_engine.build_index()
        self._documents_added = True
    
    def query(self, question: str, top_k: int = 3) -> dict:
        """
        RAG 查询
        
        返回:
        {
            "question": 用户问题,
            "prompt": 构建好的完整 Prompt,
            "sources": 引用的文档来源,
            "context": 检索到的上下文文本,
        }
        """
        # Step 1: 检索相关文档
        results = self.search_engine.search(question, top_k=top_k)
        
        # Step 2: 构建上下文
        context_parts = []
        sources = []
        for r in results:
            if r["score"] > 0:
                doc = r["document"]
                context_parts.append(doc.content)
                sources.append({
                    "id": doc.id,
                    "content_preview": doc.content[:50],
                    "score": round(r["score"], 3),
                })
        
        context = "\n\n".join(context_parts)
        
        # Step 3: 构建 Prompt
        prompt = f"""请根据以下参考资料回答用户的问题。
如果参考资料中没有相关信息，请说"我不确定"。

## 参考资料
{context}

## 用户问题
{question}

## 回答"""
        
        return {
            "question": question,
            "prompt": prompt,
            "sources": sources,
            "context": context,
        }


# 测试
rag = SimpleRAG(system_prompt="你是一个技术文档助手")

# 添加知识库
knowledge = [
    Document("k1", "FastAPI 使用 @app.get 装饰器定义 GET 路由", {"topic": "fastapi"}),
    Document("k2", "Pydantic 用于数据校验，类似 TypeScript 的 Zod", {"topic": "pydantic"}),
    Document("k3", "SQLAlchemy 是 Python 最流行的 ORM 框架", {"topic": "database"}),
    Document("k4", "Docker 用于容器化部署应用", {"topic": "devops"}),
    Document("k5", "uvicorn 是 FastAPI 推荐的 ASGI 服务器", {"topic": "fastapi"}),
]
rag.add_knowledge(knowledge)

# 测试 1: 基本查询
result = rag.query("FastAPI 怎么定义路由？")
assert "question" in result
assert "prompt" in result
assert "sources" in result
assert "context" in result
assert len(result["sources"]) > 0
assert "参考资料" in result["prompt"]
assert "用户问题" in result["prompt"]

# 测试 2: 来源包含相关信息
assert any(s["score"] > 0 for s in result["sources"])

# 测试 3: 不同问题返回不同来源
result2 = rag.query("Docker 怎么部署？")
assert result2["sources"] != result["sources"]  # 来源应该不同

print("✅ 练习 4 通过")


# ============================================================
# 练习 5: Agent 工具注册和执行
# ============================================================
# 实现一个简单的 Agent 工具系统
#
# 要求：
# 1. 支持注册工具（名称、描述、函数）
# 2. 支持列出所有工具
# 3. 支持按名称调用工具
# 4. 工具调用失败时返回错误信息

class ToolRegistry:
    """Agent 工具注册表"""
    
    def __init__(self):
        self._tools: dict[str, dict] = {}
    
    def register(self, name: str, description: str, func: callable):
        """注册工具"""
        self._tools[name] = {
            "name": name,
            "description": description,
            "func": func,
        }
    
    def list_tools(self) -> list[dict]:
        """列出所有工具（不含函数引用）"""
        return [
            {"name": t["name"], "description": t["description"]}
            for t in self._tools.values()
        ]
    
    def call(self, name: str, **kwargs) -> dict:
        """
        调用工具
        
        返回: {"success": bool, "result": any, "error": str|None}
        """
        if name not in self._tools:
            return {"success": False, "result": None, "error": f"工具 '{name}' 不存在"}
        
        try:
            result = self._tools[name]["func"](**kwargs)
            return {"success": True, "result": result, "error": None}
        except Exception as e:
            return {"success": False, "result": None, "error": str(e)}
    
    def has_tool(self, name: str) -> bool:
        """检查工具是否存在"""
        return name in self._tools


# 测试
registry = ToolRegistry()

# 注册工具
registry.register("add", "加法计算", lambda a, b: a + b)
registry.register("multiply", "乘法计算", lambda a, b: a * b)
registry.register("greet", "打招呼", lambda name: f"你好，{name}！")

# 测试 1: 列出工具
tools = registry.list_tools()
assert len(tools) == 3
assert all("name" in t and "description" in t for t in tools)

# 测试 2: 调用工具
result = registry.call("add", a=3, b=5)
assert result["success"] == True
assert result["result"] == 8
assert result["error"] is None

# 测试 3: 调用不存在的工具
result = registry.call("divide", a=10, b=2)
assert result["success"] == False
assert "不存在" in result["error"]

# 测试 4: 工具执行出错
registry.register("fail", "会失败的工具", lambda: 1 / 0)
result = registry.call("fail")
assert result["success"] == False
assert result["error"] is not None

# 测试 5: has_tool
assert registry.has_tool("add") == True
assert registry.has_tool("subtract") == False

print("✅ 练习 5 通过")


print("\n🎉 所有练习完成！你已经掌握了 LLM 工程的核心概念")
print("明天我们进入 Day 6，用 FastAPI + LLM 构建第一个 AI 应用！")
