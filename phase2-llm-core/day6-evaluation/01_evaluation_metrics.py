"""
Phase 2 - Day 6: RAG 评估指标

你已经能构建 RAG 系统了，但怎么知道它好不好？
"感觉还行" 不够 —— 需要量化指标。

本文件内容：
  1. 为什么需要评估
  2. Faithfulness（忠实度）—— 回答是否基于检索内容
  3. Relevance（相关性）—— 检索内容是否相关
  4. Answer Correctness（答案正确性）
  5. Recall（召回率）—— 是否找到了所有相关信息
  6. LLM-as-Judge —— 用 LLM 评估 LLM
  7. 端到端评估流程

运行方式: python 01_evaluation_metrics.py
依赖安装: pip install numpy
"""

import json
from typing import Optional

# ============================================================
# 1. 为什么需要评估
# ============================================================

print("=" * 60)
print("1. 为什么需要评估")
print("=" * 60)

print("""
RAG 系统的质量取决于两个环节：

  ┌─────────────────────────────────────────────────────┐
  │           RAG 评估维度                               │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  用户问题 ──→ [检索] ──→ [生成] ──→ 最终回答        │
  │                 │           │                        │
  │                 ▼           ▼                        │
  │            检索质量      生成质量                     │
  │                                                     │
  │  检索质量指标：                                      │
  │    • Context Relevance（上下文相关性）               │
  │    • Context Recall（上下文召回率）                  │
  │    • Context Precision（上下文精确率）               │
  │                                                     │
  │  生成质量指标：                                      │
  │    • Faithfulness（忠实度）                          │
  │    • Answer Relevance（答案相关性）                  │
  │    • Answer Correctness（答案正确性）                │
  │                                                     │
  │  端到端指标：                                        │
  │    • 用户满意度                                      │
  │    • 任务完成率                                      │
  │                                                     │
  └─────────────────────────────────────────────────────┘

评估的目的：
  1. 量化系统质量（有数字才能比较）
  2. 定位问题（是检索差还是生成差？）
  3. 指导优化（改了之后是否变好？）
  4. 防止退化（新版本不能比旧版本差）
""")


# ============================================================
# 2. Faithfulness（忠实度）
# ============================================================

print("\n" + "=" * 60)
print("2. Faithfulness（忠实度）—— 回答是否基于检索内容")
print("=" * 60)

print("""
Faithfulness 衡量：回答中的每个声明是否都能在检索到的文档中找到依据。

公式：
  Faithfulness = 有依据的声明数 / 总声明数

示例：
  检索内容: "Python 由 Guido 在 1991 年创建"
  回答: "Python 由 Guido 在 1991 年创建，是最流行的语言"
  
  声明1: "Python 由 Guido 创建" → ✅ 有依据
  声明2: "在 1991 年" → ✅ 有依据  
  声明3: "是最流行的语言" → ❌ 无依据（幻觉！）
  
  Faithfulness = 2/3 = 0.67
""")


def calculate_faithfulness(
    answer_claims: list[str],
    context: str,
    supported_claims: list[bool],
) -> dict:
    """
    计算忠实度
    
    Args:
        answer_claims: 从回答中提取的声明列表
        context: 检索到的上下文
        supported_claims: 每个声明是否有依据
    
    Returns:
        包含分数和详情的字典
    """
    total = len(answer_claims)
    supported = sum(supported_claims)
    
    score = supported / total if total > 0 else 0.0
    
    details = []
    for claim, is_supported in zip(answer_claims, supported_claims):
        details.append({
            "claim": claim,
            "supported": is_supported,
            "status": "✅" if is_supported else "❌ 幻觉"
        })
    
    return {
        "score": round(score, 4),
        "total_claims": total,
        "supported_claims": supported,
        "unsupported_claims": total - supported,
        "details": details,
    }


# 示例
print("--- Faithfulness 计算示例 ---")

context = "Python 是由 Guido van Rossum 在 1991 年首次发布的编程语言。它强调代码可读性。"

answer_claims = [
    "Python 由 Guido van Rossum 创建",
    "Python 在 1991 年发布",
    "Python 强调代码可读性",
    "Python 是世界上最流行的编程语言",  # 幻觉
]

supported = [True, True, True, False]

result = calculate_faithfulness(answer_claims, context, supported)
print(f"  忠实度分数: {result['score']}")
print(f"  总声明数: {result['total_claims']}")
print(f"  有依据: {result['supported_claims']}, 无依据: {result['unsupported_claims']}")
for detail in result["details"]:
    print(f"    {detail['status']} {detail['claim']}")


# ============================================================
# 3. Relevance（相关性）
# ============================================================

print("\n" + "=" * 60)
print("3. Context Relevance（上下文相关性）")
print("=" * 60)

print("""
Context Relevance 衡量：检索到的内容是否与问题相关。

公式：
  Context Relevance = 相关句子数 / 检索到的总句子数

为什么重要？
  - 检索到无关内容 → 浪费 token → 增加成本
  - 无关内容可能误导 LLM → 降低回答质量

  ┌─────────────────────────────────────────────────────┐
  │  问题: "Python 的创建者是谁？"                       │
  │                                                     │
  │  检索到的内容:                                       │
  │    [1] "Python 由 Guido van Rossum 创建" → ✅ 相关  │
  │    [2] "Guido 是荷兰人" → ✅ 相关                   │
  │    [3] "Java 由 Sun 公司开发" → ❌ 不相关            │
  │    [4] "Python 支持多种编程范式" → ❌ 不相关          │
  │                                                     │
  │  Context Relevance = 2/4 = 0.5                      │
  └─────────────────────────────────────────────────────┘
""")


def calculate_context_relevance(
    question: str,
    retrieved_chunks: list[str],
    relevance_labels: list[bool],
) -> dict:
    """
    计算上下文相关性
    
    Args:
        question: 用户问题
        retrieved_chunks: 检索到的文本块
        relevance_labels: 每个块是否与问题相关
    """
    total = len(retrieved_chunks)
    relevant = sum(relevance_labels)
    
    score = relevant / total if total > 0 else 0.0
    
    return {
        "score": round(score, 4),
        "total_chunks": total,
        "relevant_chunks": relevant,
        "irrelevant_chunks": total - relevant,
        "details": [
            {"chunk": chunk[:50], "relevant": rel}
            for chunk, rel in zip(retrieved_chunks, relevance_labels)
        ],
    }


# 示例
print("--- Context Relevance 计算示例 ---")

question = "Python 的创建者是谁？"
chunks = [
    "Python 由 Guido van Rossum 在 1989 年圣诞节期间开始编写",
    "Guido van Rossum 是荷兰计算机程序员",
    "Java 是由 James Gosling 在 Sun Microsystems 开发的",
    "Python 支持面向对象、函数式和过程式编程",
]
relevance = [True, True, False, False]

result = calculate_context_relevance(question, chunks, relevance)
print(f"  相关性分数: {result['score']}")
print(f"  相关块: {result['relevant_chunks']}/{result['total_chunks']}")


# ============================================================
# 4. Answer Correctness（答案正确性）
# ============================================================

print("\n" + "=" * 60)
print("4. Answer Correctness（答案正确性）")
print("=" * 60)

print("""
Answer Correctness 衡量：回答与标准答案的匹配程度。

需要 Ground Truth（标准答案）来计算。

计算方式（结合语义相似度和事实重叠）：
  
  Correctness = w1 * F1_score + w2 * Semantic_Similarity

  其中 F1_score 基于声明级别的 TP/FP/FN：
    - TP (True Positive): 回答中正确的声明
    - FP (False Positive): 回答中错误的声明
    - FN (False Negative): 标准答案中遗漏的声明

  ┌─────────────────────────────────────────────────────┐
  │  标准答案: "Python 由 Guido 在 1991 年创建，         │
  │            是解释型语言，支持多种范式"                 │
  │                                                     │
  │  LLM 回答: "Python 由 Guido 创建，                   │
  │            是编译型语言，运行速度很快"                 │
  │                                                     │
  │  TP: "由 Guido 创建" ✅                              │
  │  FP: "是编译型语言" ❌（错误）                       │
  │  FP: "运行速度很快" ❌（无依据）                     │
  │  FN: "1991 年" ❌（遗漏）                           │
  │  FN: "解释型语言" ❌（遗漏）                         │
  │  FN: "支持多种范式" ❌（遗漏）                       │
  │                                                     │
  │  Precision = TP/(TP+FP) = 1/3 = 0.33               │
  │  Recall = TP/(TP+FN) = 1/4 = 0.25                  │
  │  F1 = 2*P*R/(P+R) = 0.286                          │
  └─────────────────────────────────────────────────────┘
""")


def calculate_answer_correctness(
    tp: int, fp: int, fn: int,
    semantic_similarity: float = 0.0,
    weight_f1: float = 0.75,
    weight_semantic: float = 0.25,
) -> dict:
    """
    计算答案正确性
    
    Args:
        tp: True Positive（正确声明数）
        fp: False Positive（错误声明数）
        fn: False Negative（遗漏声明数）
        semantic_similarity: 语义相似度 (0-1)
        weight_f1: F1 分数权重
        weight_semantic: 语义相似度权重
    """
    # 计算 Precision 和 Recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # 计算 F1
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # 综合分数
    correctness = weight_f1 * f1 + weight_semantic * semantic_similarity
    
    return {
        "correctness": round(correctness, 4),
        "f1_score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "semantic_similarity": semantic_similarity,
        "tp": tp, "fp": fp, "fn": fn,
    }


# 示例
print("--- Answer Correctness 计算示例 ---")

result = calculate_answer_correctness(
    tp=1, fp=2, fn=3,
    semantic_similarity=0.6,
)
print(f"  正确性分数: {result['correctness']}")
print(f"  F1: {result['f1_score']}")
print(f"  Precision: {result['precision']}")
print(f"  Recall: {result['recall']}")


# ============================================================
# 5. Recall（召回率）
# ============================================================

print("\n" + "=" * 60)
print("5. Context Recall（上下文召回率）")
print("=" * 60)

print("""
Context Recall 衡量：标准答案中的信息，有多少能在检索到的内容中找到。

公式：
  Context Recall = 能从检索内容推导出的标准答案声明数 / 标准答案总声明数

为什么重要？
  - 召回率低 → 检索遗漏了关键信息 → 回答不完整
  - 需要改进检索策略（更好的 embedding、更多的 chunks）

  ┌─────────────────────────────────────────────────────┐
  │  标准答案声明:                                       │
  │    [1] "Python 1991 年发布" → 检索内容中有 ✅        │
  │    [2] "创建者是 Guido" → 检索内容中有 ✅            │
  │    [3] "最新版本是 3.12" → 检索内容中没有 ❌         │
  │    [4] "支持类型提示" → 检索内容中没有 ❌             │
  │                                                     │
  │  Context Recall = 2/4 = 0.5                         │
  │  → 检索只覆盖了一半的必要信息                        │
  └─────────────────────────────────────────────────────┘
""")


def calculate_context_recall(
    ground_truth_claims: list[str],
    attributable_to_context: list[bool],
) -> dict:
    """
    计算上下文召回率
    
    Args:
        ground_truth_claims: 标准答案中的声明列表
        attributable_to_context: 每个声明是否能从检索内容中推导
    """
    total = len(ground_truth_claims)
    attributed = sum(attributable_to_context)
    
    score = attributed / total if total > 0 else 0.0
    
    return {
        "score": round(score, 4),
        "total_claims": total,
        "attributed_claims": attributed,
        "missing_claims": total - attributed,
        "details": [
            {"claim": claim, "found": found}
            for claim, found in zip(ground_truth_claims, attributable_to_context)
        ],
    }


# 示例
print("--- Context Recall 计算示例 ---")

ground_truth_claims = [
    "Python 在 1991 年首次发布",
    "创建者是 Guido van Rossum",
    "Python 3.12 是最新稳定版",
    "Python 支持类型提示（Type Hints）",
]
attributable = [True, True, False, False]

result = calculate_context_recall(ground_truth_claims, attributable)
print(f"  召回率: {result['score']}")
print(f"  覆盖: {result['attributed_claims']}/{result['total_claims']}")
for detail in result["details"]:
    status = "✅" if detail["found"] else "❌"
    print(f"    {status} {detail['claim']}")


# ============================================================
# 6. LLM-as-Judge —— 用 LLM 评估 LLM
# ============================================================

print("\n" + "=" * 60)
print("6. LLM-as-Judge —— 用 LLM 评估 LLM")
print("=" * 60)

print("""
人工评估太贵太慢，用 LLM 来自动评估：

  ┌─────────────────────────────────────────────────────┐
  │           LLM-as-Judge 流程                          │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  输入:                                              │
  │    - 问题 (Question)                                │
  │    - 检索内容 (Context)                             │
  │    - LLM 回答 (Answer)                              │
  │    - [可选] 标准答案 (Ground Truth)                  │
  │                                                     │
  │  评估 Prompt:                                       │
  │    "请评估以下回答的质量，从 1-5 打分..."            │
  │                                                     │
  │  Judge LLM 输出:                                    │
  │    - 分数 (1-5)                                     │
  │    - 理由                                           │
  │                                                     │
  │  注意事项:                                           │
  │    - Judge 模型要比被评估模型强                      │
  │    - 需要详细的评分标准（Rubric）                    │
  │    - 存在位置偏差、长度偏差                          │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


class LLMJudge:
    """LLM-as-Judge 评估器"""
    
    # 评估 Prompt 模板
    FAITHFULNESS_PROMPT = """请评估以下回答的忠实度。
忠实度指回答中的信息是否都能在给定的上下文中找到依据。

## 评分标准
5分: 所有信息都有依据
4分: 大部分信息有依据，少量推断合理
3分: 部分信息有依据，部分无依据
2分: 大部分信息无依据
1分: 完全编造

## 输入
问题: {question}
上下文: {context}
回答: {answer}

## 输出格式（JSON）
{{"score": <1-5>, "reason": "<评分理由>"}}
"""
    
    RELEVANCE_PROMPT = """请评估以下回答与问题的相关性。

## 评分标准
5分: 完全回答了问题
4分: 基本回答了问题，略有偏题
3分: 部分回答了问题
2分: 大部分内容与问题无关
1分: 完全没有回答问题

## 输入
问题: {question}
回答: {answer}

## 输出格式（JSON）
{{"score": <1-5>, "reason": "<评分理由>"}}
"""
    
    def __init__(self, mock_mode: bool = True):
        self.mock_mode = mock_mode
    
    def evaluate_faithfulness(
        self, question: str, context: str, answer: str
    ) -> dict:
        """评估忠实度"""
        if self.mock_mode:
            # 模拟评估结果
            return {"score": 4, "reason": "大部分信息有依据，'最流行的语言'缺少依据"}
        
        # 实际调用 LLM（略）
        prompt = self.FAITHFULNESS_PROMPT.format(
            question=question, context=context, answer=answer
        )
        # response = llm.invoke(prompt)
        # return json.loads(response)
    
    def evaluate_relevance(self, question: str, answer: str) -> dict:
        """评估相关性"""
        if self.mock_mode:
            return {"score": 5, "reason": "回答直接针对问题，内容完整"}
        
        prompt = self.RELEVANCE_PROMPT.format(question=question, answer=answer)
        # response = llm.invoke(prompt)
        # return json.loads(response)
    
    def evaluate_all(
        self, question: str, context: str, answer: str, ground_truth: str = None
    ) -> dict:
        """综合评估"""
        results = {
            "faithfulness": self.evaluate_faithfulness(question, context, answer),
            "relevance": self.evaluate_relevance(question, answer),
        }
        
        # 计算综合分数
        scores = [r["score"] for r in results.values()]
        results["overall_score"] = sum(scores) / len(scores)
        
        return results


# 使用示例
print("--- LLM-as-Judge 评估示例 ---")

judge = LLMJudge(mock_mode=True)

evaluation = judge.evaluate_all(
    question="Python 是什么时候创建的？",
    context="Python 由 Guido van Rossum 在 1991 年首次发布。",
    answer="Python 在 1991 年由 Guido 创建，是世界上最流行的编程语言。",
)

print(f"  忠实度: {evaluation['faithfulness']['score']}/5")
print(f"    理由: {evaluation['faithfulness']['reason']}")
print(f"  相关性: {evaluation['relevance']['score']}/5")
print(f"    理由: {evaluation['relevance']['reason']}")
print(f"  综合分: {evaluation['overall_score']:.1f}/5")


# ============================================================
# 7. 端到端评估流程
# ============================================================

print("\n" + "=" * 60)
print("7. 端到端评估流程")
print("=" * 60)

print("""
完整的 RAG 评估流程：

  ┌─────────────────────────────────────────────────────┐
  │           评估流程                                   │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  1. 准备评估数据集                                   │
  │     - 问题列表                                      │
  │     - 标准答案（Ground Truth）                      │
  │     - [可选] 相关文档标注                            │
  │                                                     │
  │  2. 运行 RAG 系统                                   │
  │     - 对每个问题执行检索 + 生成                      │
  │     - 记录检索到的文档和最终回答                     │
  │                                                     │
  │  3. 计算指标                                        │
  │     - Faithfulness                                  │
  │     - Context Relevance                             │
  │     - Context Recall                                │
  │     - Answer Correctness                            │
  │                                                     │
  │  4. 分析结果                                        │
  │     - 哪些问题表现差？                              │
  │     - 是检索问题还是生成问题？                       │
  │     - 和上一版本对比如何？                           │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


class RAGEvaluator:
    """RAG 系统评估器"""
    
    def __init__(self):
        self.judge = LLMJudge(mock_mode=True)
        self.results = []
    
    def evaluate_dataset(self, dataset: list[dict]) -> dict:
        """
        评估整个数据集
        
        dataset 格式:
        [
            {
                "question": "问题",
                "ground_truth": "标准答案",
                "retrieved_context": "检索到的内容",
                "generated_answer": "生成的回答",
            },
            ...
        ]
        """
        all_scores = {
            "faithfulness": [],
            "relevance": [],
        }
        
        for item in dataset:
            eval_result = self.judge.evaluate_all(
                question=item["question"],
                context=item["retrieved_context"],
                answer=item["generated_answer"],
                ground_truth=item.get("ground_truth"),
            )
            
            all_scores["faithfulness"].append(eval_result["faithfulness"]["score"])
            all_scores["relevance"].append(eval_result["relevance"]["score"])
            
            self.results.append({
                "question": item["question"],
                "scores": eval_result,
            })
        
        # 计算平均分
        summary = {}
        for metric, scores in all_scores.items():
            summary[metric] = {
                "mean": round(sum(scores) / len(scores), 2),
                "min": min(scores),
                "max": max(scores),
                "count": len(scores),
            }
        
        return summary
    
    def find_worst_cases(self, n: int = 3) -> list[dict]:
        """找出表现最差的案例"""
        sorted_results = sorted(
            self.results,
            key=lambda x: x["scores"]["overall_score"],
        )
        return sorted_results[:n]


# 模拟评估
print("--- 端到端评估示例 ---")

eval_dataset = [
    {
        "question": "Python 是什么时候创建的？",
        "ground_truth": "Python 由 Guido van Rossum 在 1991 年创建",
        "retrieved_context": "Python 由 Guido van Rossum 在 1991 年首次发布",
        "generated_answer": "Python 在 1991 年由 Guido 创建",
    },
    {
        "question": "FastAPI 的特点是什么？",
        "ground_truth": "FastAPI 是高性能的 Python Web 框架，支持异步，自动生成文档",
        "retrieved_context": "FastAPI 是一个现代、快速的 Web 框架",
        "generated_answer": "FastAPI 是一个快速的 Python Web 框架",
    },
    {
        "question": "什么是 RAG？",
        "ground_truth": "RAG 是检索增强生成，结合检索和生成来回答问题",
        "retrieved_context": "RAG (Retrieval-Augmented Generation) 通过检索外部知识来增强 LLM",
        "generated_answer": "RAG 是检索增强生成技术，通过检索外部知识来提高 LLM 回答质量",
    },
]

evaluator = RAGEvaluator()
summary = evaluator.evaluate_dataset(eval_dataset)

print(f"\n  评估结果汇总（{len(eval_dataset)} 个样本）:")
for metric, stats in summary.items():
    print(f"    {metric}: 平均 {stats['mean']}/5 (最低 {stats['min']}, 最高 {stats['max']})")


# ============================================================
# 8. 总结
# ============================================================

print("\n" + "=" * 60)
print("8. 总结")
print("=" * 60)

print("""
今天学了 RAG 评估的核心指标：

  指标                │ 衡量什么              │ 需要 Ground Truth?
  ───────────────────┼──────────────────────┼──────────────────
  Faithfulness       │ 回答是否基于检索内容   │ 不需要
  Context Relevance  │ 检索内容是否相关       │ 不需要
  Context Recall     │ 是否找到所有相关信息   │ 需要
  Answer Correctness │ 回答是否正确           │ 需要
  Answer Relevance   │ 回答是否切题           │ 不需要

关键理解：
  1. 没有评估 = 盲人摸象，改了不知道好坏
  2. 先定指标，再做优化
  3. LLM-as-Judge 是性价比最高的评估方式
  4. 评估数据集要覆盖各种场景（简单/复杂/边界）
  5. 定期回归测试，防止系统退化

工具推荐：
  - RAGAS: 开源 RAG 评估框架
  - LangSmith: LangChain 的追踪和评估平台
  - Phoenix (Arize): 可观测性平台
  - DeepEval: 另一个评估框架

Phase 1 回顾：
  - Day 5 RAG 基础 → 今天评估 RAG 质量
  - Day 4 ML 指标 → 今天的 Precision/Recall/F1

下一个文件: Day 7 LlamaIndex —— 另一个 RAG 框架
""")
