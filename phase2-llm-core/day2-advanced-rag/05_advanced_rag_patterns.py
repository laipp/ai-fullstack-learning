"""
Phase 2 - Day 2: 高级 RAG 模式

基础 RAG 是线性的：检索 → 生成。
高级 RAG 加入了反馈循环和自适应机制。

本文件介绍三种前沿 RAG 模式：
  1. Self-RAG：LLM 自己判断是否需要检索
  2. Corrective RAG (CRAG)：检索后验证，不好就重来
  3. Adaptive RAG：根据问题复杂度选择策略

这些模式的共同思想：让系统更"智能"，而不是机械地执行固定流程。

运行方式: python 05_advanced_rag_patterns.py
"""

# ============================================================
# 1. 基础 RAG 的局限
# ============================================================

print("=" * 60)
print("1. 基础 RAG 的局限")
print("=" * 60)

print("""
基础 RAG 的问题：

  1. 不该检索时也检索
     问题: "1+1等于几？"
     基础 RAG: 去知识库搜索... 找到一堆无关文档... 回答可能反而变差
     正确做法: 这种简单问题直接回答就行

  2. 检索到垃圾也照用
     问题: "量子计算的原理"
     检索结果: [一篇关于量子力学的科普文，和问题不太相关]
     基础 RAG: 硬着头皮用这个上下文生成回答
     正确做法: 发现检索结果不好，换个策略或直接说不知道

  3. 一刀切的流程
     简单问题和复杂问题用同样的流程
     浪费资源，也不一定效果好

高级 RAG 模式就是解决这些问题的。
""")


# ============================================================
# 2. Self-RAG：自我判断是否需要检索
# ============================================================

print("=" * 60)
print("2. Self-RAG —— LLM 自己决定要不要检索")
print("=" * 60)

print("""
核心思想：
  在生成过程中，LLM 输出特殊 token 来控制流程：
  
  [Retrieve] = Yes/No     → 是否需要检索
  [IsRel] = Yes/No        → 检索结果是否相关
  [IsSup] = Yes/No        → 生成的回答是否有文档支持
  [IsUse] = 1-5           → 回答的有用程度

流程：
  1. LLM 看到问题，先判断是否需要检索
  2. 如果需要 → 检索 → 判断结果是否相关
  3. 如果相关 → 生成回答 → 判断回答是否有支持
  4. 如果不需要检索 → 直接回答
""")


class SelfRAG:
    """
    Self-RAG 实现（简化版）
    
    用规则模拟 LLM 的判断（实际用微调过的 LLM）
    """
    
    def __init__(self, retriever_fn=None, llm_fn=None):
        self.retriever_fn = retriever_fn or self._mock_retrieve
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_retrieve(self, query: str) -> list[str]:
        """模拟检索"""
        knowledge = {
            "RAG": ["RAG 是检索增强生成技术，结合检索和生成能力。"],
            "Python": ["Python 是高级编程语言，支持多种编程范式。"],
            "LangChain": ["LangChain 是构建 LLM 应用的开源框架。"],
        }
        for key, docs in knowledge.items():
            if key.lower() in query.lower():
                return docs
        return []
    
    def _mock_llm(self, prompt: str) -> str:
        """模拟 LLM"""
        if "1+1" in prompt or "简单" in prompt:
            return "1+1等于2。"
        elif "RAG" in prompt:
            return "RAG（检索增强生成）是一种结合信息检索和文本生成的技术。"
        else:
            return "根据我的知识，这个问题的答案是..."
    
    def _needs_retrieval(self, query: str) -> bool:
        """判断是否需要检索（模拟 [Retrieve] token）"""
        # 简单规则：短问题或计算题不需要检索
        simple_patterns = ["等于", "计算", "1+1", "你好", "谢谢"]
        if any(p in query for p in simple_patterns):
            return False
        if len(query) < 5:
            return False
        return True
    
    def _is_relevant(self, query: str, documents: list[str]) -> bool:
        """判断检索结果是否相关（模拟 [IsRel] token）"""
        if not documents:
            return False
        # 简单规则：检查关键词重叠
        query_words = set(query)
        for doc in documents:
            doc_words = set(doc)
            overlap = len(query_words & doc_words)
            if overlap > 3:
                return True
        return False
    
    def _is_supported(self, answer: str, documents: list[str]) -> bool:
        """判断回答是否有文档支持（模拟 [IsSup] token）"""
        if not documents:
            return False
        # 简单规则：回答中的关键词是否出现在文档中
        answer_words = set(answer)
        for doc in documents:
            doc_words = set(doc)
            overlap = len(answer_words & doc_words)
            if overlap > 5:
                return True
        return False
    
    def answer(self, query: str) -> dict:
        """Self-RAG 完整流程"""
        result = {
            "query": query,
            "needs_retrieval": False,
            "documents": [],
            "is_relevant": False,
            "answer": "",
            "is_supported": False,
            "strategy": "",
        }
        
        # Step 1: 判断是否需要检索
        if not self._needs_retrieval(query):
            result["strategy"] = "direct_answer"
            result["answer"] = self.llm_fn(f"直接回答：{query}")
            return result
        
        result["needs_retrieval"] = True
        
        # Step 2: 检索
        documents = self.retriever_fn(query)
        result["documents"] = documents
        
        # Step 3: 判断检索结果是否相关
        if not self._is_relevant(query, documents):
            result["strategy"] = "no_relevant_docs"
            result["answer"] = self.llm_fn(f"用自身知识回答：{query}")
            return result
        
        result["is_relevant"] = True
        
        # Step 4: 基于文档生成回答
        context = "\n".join(documents)
        answer = self.llm_fn(f"根据文档回答：{query}\n文档：{context}")
        result["answer"] = answer
        
        # Step 5: 验证回答是否有支持
        result["is_supported"] = self._is_supported(answer, documents)
        result["strategy"] = "rag_with_verification"
        
        return result


# 演示
self_rag = SelfRAG()

test_queries = [
    "1+1等于几？",
    "什么是 RAG？",
    "量子纠缠的数学描述",
]

print("Self-RAG 演示:\n")
for query in test_queries:
    result = self_rag.answer(query)
    print(f"问题: {query}")
    print(f"  策略: {result['strategy']}")
    print(f"  需要检索: {result['needs_retrieval']}")
    print(f"  文档相关: {result['is_relevant']}")
    print(f"  有支持: {result['is_supported']}")
    print(f"  回答: {result['answer'][:50]}...")
    print()


# ============================================================
# 3. Corrective RAG (CRAG)
# ============================================================

print("=" * 60)
print("3. Corrective RAG —— 检索不好就纠正")
print("=" * 60)

print("""
核心思想：
  检索后不直接用，先评估质量。
  如果质量不好，采取纠正措施。

流程：
  1. 检索文档
  2. 评估每个文档的相关性（Correct / Incorrect / Ambiguous）
  3. 根据评估结果：
     - Correct: 直接用
     - Incorrect: 丢弃，用 Web 搜索补充
     - Ambiguous: 提取相关部分，丢弃无关部分

  ┌─────────────────────────────────────────────┐
  │  检索结果                                    │
  │    ↓ 评估                                   │
  │  ┌─────┬──────────┬───────────┐             │
  │  │Correct│Ambiguous│Incorrect │             │
  │  │ 直接用 │提取相关部分│ 丢弃     │             │
  │  └─────┴──────────┴───────────┘             │
  │    ↓                    ↓                   │
  │  知识库文档          Web 搜索补充             │
  │    ↓                    ↓                   │
  │  合并 → LLM 生成回答                         │
  └─────────────────────────────────────────────┘
""")


class CorrectiveRAG:
    """
    Corrective RAG 实现
    """
    
    def __init__(self, retriever_fn=None, llm_fn=None):
        self.retriever_fn = retriever_fn or self._mock_retrieve
        self.llm_fn = llm_fn or self._mock_llm
    
    def _mock_retrieve(self, query: str) -> list[dict]:
        return [
            {"content": "RAG 结合了检索和生成技术", "score": 0.8},
            {"content": "今天天气很好", "score": 0.2},
            {"content": "LLM 可以通过 RAG 减少幻觉", "score": 0.5},
        ]
    
    def _mock_llm(self, prompt: str) -> str:
        return "RAG 是一种结合检索和生成的技术，通过检索相关文档来增强 LLM 的回答质量。"
    
    def _mock_web_search(self, query: str) -> list[str]:
        """模拟 Web 搜索"""
        return [f"[Web] 关于 '{query}' 的最新信息..."]
    
    def _evaluate_relevance(self, query: str, doc: dict) -> str:
        """
        评估文档相关性
        返回: "correct" / "incorrect" / "ambiguous"
        """
        score = doc.get("score", 0)
        if score >= 0.7:
            return "correct"
        elif score <= 0.3:
            return "incorrect"
        else:
            return "ambiguous"
    
    def answer(self, query: str) -> dict:
        """CRAG 完整流程"""
        # Step 1: 检索
        documents = self.retriever_fn(query)
        
        # Step 2: 评估每个文档
        correct_docs = []
        ambiguous_docs = []
        incorrect_count = 0
        
        for doc in documents:
            relevance = self._evaluate_relevance(query, doc)
            if relevance == "correct":
                correct_docs.append(doc["content"])
            elif relevance == "ambiguous":
                ambiguous_docs.append(doc["content"])
            else:
                incorrect_count += 1
        
        # Step 3: 根据评估结果决定策略
        context_parts = []
        strategy = ""
        
        if correct_docs:
            # 有高质量文档，直接用
            context_parts.extend(correct_docs)
            strategy = "use_correct_docs"
        
        if ambiguous_docs:
            # 模糊文档，提取相关部分（简化：直接用）
            context_parts.extend(ambiguous_docs)
            strategy = strategy or "use_ambiguous_docs"
        
        if not correct_docs and not ambiguous_docs:
            # 全部不相关，用 Web 搜索补充
            web_results = self._mock_web_search(query)
            context_parts.extend(web_results)
            strategy = "web_search_fallback"
        
        # Step 4: 生成回答
        context = "\n".join(context_parts)
        answer = self.llm_fn(f"根据以下信息回答：{query}\n\n{context}")
        
        return {
            "query": query,
            "strategy": strategy,
            "correct_docs": len(correct_docs),
            "ambiguous_docs": len(ambiguous_docs),
            "incorrect_docs": incorrect_count,
            "answer": answer,
        }


# 演示
crag = CorrectiveRAG()
result = crag.answer("什么是 RAG？")

print("CRAG 演示:")
print(f"  查询: {result['query']}")
print(f"  策略: {result['strategy']}")
print(f"  文档评估: {result['correct_docs']} correct, "
      f"{result['ambiguous_docs']} ambiguous, "
      f"{result['incorrect_docs']} incorrect")
print(f"  回答: {result['answer'][:80]}...")


# ============================================================
# 4. Adaptive RAG
# ============================================================

print("\n" + "=" * 60)
print("4. Adaptive RAG —— 根据问题选策略")
print("=" * 60)

print("""
核心思想：
  不同问题需要不同的处理策略。
  先分类问题，再选择最合适的 RAG 流程。

  ┌─────────────────────────────────────────────┐
  │  用户问题                                    │
  │    ↓ 问题分类                               │
  │  ┌─────────┬──────────┬──────────┐          │
  │  │ 简单问题  │ 知识问题  │ 复杂问题  │          │
  │  │          │          │          │          │
  │  │ 直接回答  │ 基础 RAG  │ 高级 RAG  │          │
  │  │ (无检索)  │ (单次检索) │ (多步检索) │          │
  │  └─────────┴──────────┴──────────┘          │
  └─────────────────────────────────────────────┘

问题分类：
  - 简单问题：常识、计算、闲聊 → 不需要检索
  - 知识问题：事实查询 → 基础 RAG
  - 复杂问题：多步推理、对比分析 → 高级 RAG（多次检索+推理）
""")


class AdaptiveRAG:
    """
    自适应 RAG
    """
    
    def __init__(self):
        self.self_rag = SelfRAG()
        self.crag = CorrectiveRAG()
    
    def _classify_query(self, query: str) -> str:
        """
        问题分类
        实际用 LLM 或分类模型，这里用规则模拟
        """
        # 简单问题
        simple_keywords = ["你好", "谢谢", "等于", "计算", "几点"]
        if any(kw in query for kw in simple_keywords) or len(query) < 5:
            return "simple"
        
        # 复杂问题
        complex_keywords = ["对比", "分析", "为什么", "如何设计", "最佳实践"]
        if any(kw in query for kw in complex_keywords):
            return "complex"
        
        # 默认：知识问题
        return "knowledge"
    
    def answer(self, query: str) -> dict:
        """自适应回答"""
        # Step 1: 分类
        query_type = self._classify_query(query)
        
        # Step 2: 根据分类选择策略
        if query_type == "simple":
            # 简单问题：直接回答
            return {
                "query": query,
                "type": "simple",
                "strategy": "direct",
                "answer": f"[直接回答] {query} 的答案是...",
            }
        
        elif query_type == "knowledge":
            # 知识问题：Self-RAG
            result = self.self_rag.answer(query)
            return {
                "query": query,
                "type": "knowledge",
                "strategy": f"self_rag ({result['strategy']})",
                "answer": result["answer"],
            }
        
        else:
            # 复杂问题：CRAG + 多步
            result = self.crag.answer(query)
            return {
                "query": query,
                "type": "complex",
                "strategy": f"crag ({result['strategy']})",
                "answer": result["answer"],
            }


# 演示
adaptive = AdaptiveRAG()

test_queries = [
    "你好",
    "什么是 RAG？",
    "对比 LangChain 和 LlamaIndex 的优缺点",
]

print("Adaptive RAG 演示:\n")
for query in test_queries:
    result = adaptive.answer(query)
    print(f"问题: {query}")
    print(f"  类型: {result['type']}")
    print(f"  策略: {result['strategy']}")
    print(f"  回答: {result['answer'][:60]}...")
    print()


# ============================================================
# 5. 总结与选型
# ============================================================

print("=" * 60)
print("5. 高级 RAG 模式总结")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────┐
│  模式          │ 核心思想          │ 适用场景              │
├───────────────┼──────────────────┼─────────────────────┤
│  基础 RAG     │ 检索 → 生成       │ 简单知识问答          │
│  Self-RAG     │ 自判断是否检索    │ 混合场景（有些不需要检索）│
│  CRAG         │ 检索后验证纠正    │ 知识库质量参差不齐     │
│  Adaptive RAG │ 按问题类型选策略  │ 问题类型多样          │
└──────────────────────────────────────────────────────────────┘

实战建议：
  1. 先做好基础 RAG（分块 + 混合检索 + Reranker）
  2. 分析 bad case，看是哪类问题
  3. 针对性地加入高级模式
  4. 不要一开始就上最复杂的方案

复杂度 vs 效果：
  基础 RAG → +20% 混合检索 → +10% Reranker → +5% 高级模式
  
  前两步的 ROI 最高，高级模式是锦上添花。
""")


print("\n\n✅ Day 2 - Part 5 完成！")
print("下一步: 06_exercises.py —— 练习")
