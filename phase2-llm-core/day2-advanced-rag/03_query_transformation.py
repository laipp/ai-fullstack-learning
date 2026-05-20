"""
Phase 2 - Day 2: 查询改写 —— 让检索更准确

用户的问题往往不适合直接用来检索：
  - 太短："RAG 是什么" → 检索词太少
  - 太口语化："那个东西怎么用来着" → 缺乏关键词
  - 多意图："对比 LangChain 和 LlamaIndex 的优缺点" → 需要拆分

查询改写（Query Transformation）在检索前优化查询，提升召回率。

本文件内容：
  1. 为什么需要查询改写？
  2. HyDE（假设性文档嵌入）
  3. Multi-Query（多查询扩展）
  4. Step-Back Prompting（退一步提问）
  5. 查询分解（Sub-Question）
  6. 组合策略

运行方式: python 03_query_transformation.py
"""

# ============================================================
# 1. 查询改写的必要性
# ============================================================

print("=" * 60)
print("1. 为什么需要查询改写？")
print("=" * 60)

print("""
用户查询和文档之间存在"语义鸿沟"：

  用户问: "怎么让 AI 不瞎编？"
  文档写: "通过 RAG 技术减少 LLM 幻觉，结合检索增强生成..."
  
  直接用用户的问题去检索，可能匹配不到这个文档。
  但如果改写成: "如何减少 LLM 幻觉 RAG 检索增强"，就能匹配到。

查询改写的几种策略：

  策略              │ 思路                    │ 适用场景
  ─────────────────┼────────────────────────┼──────────────
  HyDE             │ 先生成假设答案，用答案检索│ 答案和文档更像
  Multi-Query      │ 生成多个变体查询         │ 提高召回率
  Step-Back        │ 问更通用的问题           │ 具体问题找不到答案
  Sub-Question     │ 拆成多个子问题           │ 复杂多意图问题
""")


# ============================================================
# 2. HyDE（Hypothetical Document Embeddings）
# ============================================================

print("=" * 60)
print("2. HyDE —— 假设性文档嵌入")
print("=" * 60)

print("""
核心思想：
  1. 让 LLM 先"猜"一个答案（不需要准确）
  2. 用这个假设答案去做向量检索
  3. 因为假设答案的"文风"和真实文档更接近，检索效果更好

  用户问题: "Python 怎么管理依赖？"
      ↓ LLM 生成假设答案
  假设答案: "Python 使用 pip 作为包管理工具，通过 requirements.txt
            或 pyproject.toml 管理项目依赖。Poetry 和 uv 是更现代的选择..."
      ↓ 用假设答案做向量检索
  检索结果: [真实文档1, 真实文档2, ...]

  为什么有效？
    - 用户问题是"问句"，文档是"陈述句"
    - 假设答案是"陈述句"，和文档的向量更接近
""")


class HyDETransformer:
    """
    HyDE 查询改写
    
    实际用 LLM 生成假设答案，这里用模板模拟
    """
    
    PROMPT = """请回答以下问题。不需要完全准确，给出一个合理的回答即可。
    
问题：{question}

回答："""
    
    def __init__(self, llm_fn=None):
        """
        llm_fn: 调用 LLM 的函数，签名 (prompt: str) -> str
        """
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_llm(self, prompt: str) -> str:
        """模拟 LLM 生成假设答案"""
        # 简单模拟：基于关键词生成
        if "包管理" in prompt or "依赖" in prompt:
            return "Python 的包管理工具主要有 pip、Poetry 和 uv。pip 是官方工具，通过 requirements.txt 管理依赖。Poetry 提供了更现代的依赖解析和虚拟环境管理。"
        elif "RAG" in prompt:
            return "RAG（检索增强生成）是一种结合信息检索和文本生成的技术。它先从知识库检索相关文档，然后将文档作为上下文输入 LLM 生成回答。"
        else:
            return f"关于这个问题，以下是相关的技术说明和最佳实践..."
    
    def transform(self, query: str) -> str:
        """生成假设答案作为新的检索查询"""
        prompt = self.PROMPT.format(question=query)
        hypothetical_answer = self.llm_fn(prompt)
        return hypothetical_answer


# 演示
hyde = HyDETransformer()

original_query = "Python 怎么管理依赖？"
hyde_query = hyde.transform(original_query)

print(f"原始查询: {original_query}")
print(f"HyDE 查询: {hyde_query[:100]}...")
print()
print("用 HyDE 查询去做向量检索，效果通常比原始查询好。")


# ============================================================
# 3. Multi-Query（多查询扩展）
# ============================================================

print("\n" + "=" * 60)
print("3. Multi-Query —— 一个问题，多个角度")
print("=" * 60)

print("""
核心思想：
  1. 让 LLM 把用户问题改写成 3-5 个不同表述
  2. 每个表述分别检索
  3. 合并所有结果（去重）

  用户问题: "LangChain 和 LlamaIndex 哪个好？"
      ↓ LLM 生成多个变体
  变体1: "LangChain vs LlamaIndex 对比"
  变体2: "LangChain 和 LlamaIndex 的优缺点"
  变体3: "选择 LangChain 还是 LlamaIndex"
  变体4: "LLM 框架对比评测"
      ↓ 每个变体分别检索
  合并结果，去重

  为什么有效？
    - 不同表述能匹配到不同的文档
    - 提高召回率（Recall）
""")


class MultiQueryTransformer:
    """
    多查询改写
    """
    
    PROMPT = """你是一个查询改写专家。请将以下用户问题改写成 {n} 个不同的表述，
用于搜索引擎检索。每个表述应该从不同角度描述同一个信息需求。

原始问题：{question}

请输出 {n} 个改写后的查询，每行一个："""
    
    def __init__(self, llm_fn=None, n_queries: int = 3):
        self.llm_fn = llm_fn or self._mock_llm
        self.n_queries = n_queries
    
    def _mock_llm(self, prompt: str) -> str:
        """模拟 LLM 生成多个查询"""
        if "LangChain" in prompt and "LlamaIndex" in prompt:
            return """LangChain vs LlamaIndex 框架对比
LangChain 和 LlamaIndex 各自的优势和劣势
如何选择 LLM 应用开发框架
RAG 框架选型 LangChain LlamaIndex"""
        elif "包管理" in prompt or "依赖" in prompt:
            return """Python 包管理工具有哪些
pip Poetry uv 对比
Python 项目依赖管理最佳实践"""
        else:
            return f"""关于这个问题的详细解释
{prompt.split('原始问题：')[1].split(chr(10))[0] if '原始问题：' in prompt else '相关技术文档'}
最佳实践和使用指南"""
    
    def transform(self, query: str) -> list[str]:
        """生成多个查询变体"""
        prompt = self.PROMPT.format(question=query, n=self.n_queries)
        response = self.llm_fn(prompt)
        
        # 解析多行输出
        queries = [q.strip() for q in response.strip().split("\n") if q.strip()]
        
        # 加上原始查询
        return [query] + queries


# 演示
multi_query = MultiQueryTransformer(n_queries=3)

original = "LangChain 和 LlamaIndex 哪个好？"
queries = multi_query.transform(original)

print(f"原始查询: {original}")
print(f"扩展为 {len(queries)} 个查询:")
for i, q in enumerate(queries):
    print(f"  {i+1}. {q}")


# ============================================================
# 4. Step-Back Prompting（退一步提问）
# ============================================================

print("\n" + "=" * 60)
print("4. Step-Back —— 退一步，问更通用的问题")
print("=" * 60)

print("""
核心思想：
  具体问题可能在知识库中找不到精确答案。
  退一步问更通用的问题，找到相关的背景知识。

  具体问题: "LangChain 0.2 的 LCEL 语法怎么写？"
      ↓ Step-Back
  通用问题: "LangChain 的 Chain 编排方式有哪些？"

  具体问题: "ChromaDB 的 HNSW 参数怎么调？"
      ↓ Step-Back  
  通用问题: "向量数据库的索引参数如何优化？"

  为什么有效？
    - 知识库可能没有精确到版本号的文档
    - 但通常有更通用的概念解释
    - 通用知识 + 具体问题 → LLM 能推理出答案
""")


class StepBackTransformer:
    """
    Step-Back 查询改写
    """
    
    PROMPT = """请将以下具体问题改写成一个更通用、更高层次的问题。
保留核心主题，但去掉过于具体的细节（版本号、特定参数等）。

具体问题：{question}

通用问题："""
    
    def __init__(self, llm_fn=None):
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_llm(self, prompt: str) -> str:
        if "LCEL" in prompt:
            return "LangChain 中如何编排和组合多个处理步骤？"
        elif "HNSW" in prompt:
            return "向量数据库的索引策略和参数优化方法有哪些？"
        elif "gpt-4o" in prompt.lower():
            return "大语言模型的选型和使用有哪些考虑因素？"
        else:
            return "这个技术领域的核心概念和最佳实践是什么？"
    
    def transform(self, query: str) -> tuple[str, str]:
        """返回 (原始查询, step-back 查询)"""
        prompt = self.PROMPT.format(question=query)
        step_back_query = self.llm_fn(prompt).strip()
        return query, step_back_query


# 演示
step_back = StepBackTransformer()

test_queries = [
    "LangChain 0.2 的 LCEL 语法怎么写？",
    "ChromaDB 的 HNSW 参数 ef_construction 设多少合适？",
]

for q in test_queries:
    original, general = step_back.transform(q)
    print(f"  具体: {original}")
    print(f"  通用: {general}")
    print()


# ============================================================
# 5. 查询分解（Sub-Question Decomposition）
# ============================================================

print("=" * 60)
print("5. 查询分解 —— 复杂问题拆成子问题")
print("=" * 60)

print("""
核心思想：
  复杂问题包含多个子意图，拆开分别检索效果更好。

  复杂问题: "对比 Python 和 Go 在 Web 开发和 AI 领域的优劣"
      ↓ 分解
  子问题1: "Python 在 Web 开发中的优势和劣势"
  子问题2: "Go 在 Web 开发中的优势和劣势"
  子问题3: "Python 在 AI 领域的优势"
  子问题4: "Go 在 AI 领域的应用情况"
      ↓ 分别检索
  合并所有检索结果 → 送入 LLM 综合回答
""")


class QueryDecomposer:
    """
    查询分解器
    """
    
    PROMPT = """请将以下复杂问题分解成 2-4 个简单的子问题。
每个子问题应该是独立的、可以单独回答的。

复杂问题：{question}

子问题列表："""
    
    def __init__(self, llm_fn=None):
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_llm(self, prompt: str) -> str:
        if "Python" in prompt and "Go" in prompt:
            return """1. Python 在 Web 开发中有哪些优势和劣势？
2. Go 在 Web 开发中有哪些优势和劣势？
3. Python 在 AI 和机器学习领域的生态如何？
4. Go 在 AI 领域有哪些应用？"""
        elif "LangChain" in prompt and "LlamaIndex" in prompt:
            return """1. LangChain 的核心功能和适用场景是什么？
2. LlamaIndex 的核心功能和适用场景是什么？
3. 两个框架在 RAG 实现上有什么区别？"""
        else:
            return f"""1. 这个问题的基本概念是什么？
2. 有哪些具体的实现方式？
3. 最佳实践和注意事项是什么？"""
    
    def decompose(self, query: str) -> list[str]:
        """分解复杂问题"""
        prompt = self.PROMPT.format(question=query)
        response = self.llm_fn(prompt)
        
        # 解析编号列表
        sub_questions = []
        for line in response.strip().split("\n"):
            line = line.strip()
            # 去掉编号
            if line and line[0].isdigit():
                line = line.lstrip("0123456789.、) ").strip()
            if line:
                sub_questions.append(line)
        
        return sub_questions


# 演示
decomposer = QueryDecomposer()

complex_query = "对比 Python 和 Go 在 Web 开发和 AI 领域的优劣"
sub_questions = decomposer.decompose(complex_query)

print(f"复杂问题: {complex_query}")
print(f"分解为 {len(sub_questions)} 个子问题:")
for i, sq in enumerate(sub_questions):
    print(f"  {i+1}. {sq}")


# ============================================================
# 6. 组合策略
# ============================================================

print("\n" + "=" * 60)
print("6. 组合策略 —— 实战中怎么选？")
print("=" * 60)

print("""
不同策略可以组合使用：

  推荐组合 1（通用场景）：
    Multi-Query + 混合检索 + Reranker
    适用：大多数 RAG 应用

  推荐组合 2（精确问答）：
    HyDE + 向量检索 + Reranker
    适用：文档和问题风格差异大的场景

  推荐组合 3（复杂问题）：
    Sub-Question + Multi-Query + 混合检索
    适用：多意图、对比类问题

  推荐组合 4（知识库覆盖不全）：
    Step-Back + 混合检索 + Reranker
    适用：用户问题太具体，知识库没有精确答案

选择建议：
  1. 先不做查询改写，看 baseline 效果
  2. 分析 bad case：
     - 检索不到 → 试 Multi-Query 或 HyDE
     - 问题太具体 → 试 Step-Back
     - 问题太复杂 → 试 Sub-Question
  3. 注意成本：每种改写都要额外调 LLM
  4. 延迟敏感场景：Multi-Query 可以并行，HyDE 是串行的
""")


class QueryTransformPipeline:
    """
    查询改写 Pipeline —— 组合多种策略
    """
    
    def __init__(self):
        self.hyde = HyDETransformer()
        self.multi_query = MultiQueryTransformer(n_queries=3)
        self.step_back = StepBackTransformer()
        self.decomposer = QueryDecomposer()
    
    def transform(
        self,
        query: str,
        strategy: str = "multi_query",
    ) -> list[str]:
        """
        根据策略生成检索查询列表
        
        返回的所有查询都会用于检索，结果合并去重
        """
        if strategy == "hyde":
            hyde_query = self.hyde.transform(query)
            return [query, hyde_query]
        
        elif strategy == "multi_query":
            return self.multi_query.transform(query)
        
        elif strategy == "step_back":
            original, general = self.step_back.transform(query)
            return [original, general]
        
        elif strategy == "decompose":
            sub_questions = self.decomposer.decompose(query)
            return [query] + sub_questions
        
        elif strategy == "all":
            # 组合所有策略（成本高，效果最好）
            queries = set()
            queries.add(query)
            queries.add(self.hyde.transform(query))
            queries.update(self.multi_query.transform(query))
            _, step_back_q = self.step_back.transform(query)
            queries.add(step_back_q)
            return list(queries)
        
        else:
            return [query]


# 演示
pipeline = QueryTransformPipeline()

query = "LangChain 和 LlamaIndex 哪个更适合做 RAG？"
print(f"原始查询: {query}\n")

for strategy in ["multi_query", "hyde", "step_back", "decompose"]:
    queries = pipeline.transform(query, strategy=strategy)
    print(f"策略 [{strategy}] → {len(queries)} 个查询:")
    for q in queries:
        print(f"  • {q[:60]}{'...' if len(q) > 60 else ''}")
    print()


print("\n✅ Day 2 - Part 3 完成！")
print("下一步: 04_context_compression.py —— 上下文压缩")
