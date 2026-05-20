# Day 6 RAG 评估指标 速查表

## 核心指标一览

| 指标 | 衡量什么 | 需要 Ground Truth | 公式 |
|------|---------|:-:|------|
| Faithfulness | 回答是否基于检索内容 | ❌ | 有依据声明数 / 总声明数 |
| Context Relevance | 检索内容是否相关 | ❌ | 相关句子数 / 总句子数 |
| Context Recall | 是否找到所有相关信息 | ✅ | 可归因声明数 / GT总声明数 |
| Answer Correctness | 回答是否正确 | ✅ | F1 + 语义相似度 |
| Answer Relevance | 回答是否切题 | ❌ | LLM 评分 |

## 指标计算公式

### Faithfulness（忠实度）

```
Faithfulness = 有依据的声明数 / 回答中的总声明数

步骤:
1. 从回答中提取所有声明（claims）
2. 逐个检查是否能在 context 中找到依据
3. 计算比例
```

### Context Precision（上下文精确率）

```
Context Precision = 相关文档数 / 检索到的总文档数

高精确率 = 检索到的都是有用的
低精确率 = 检索了很多无关内容
```

### Context Recall（上下文召回率）

```
Context Recall = 能从context推导的GT声明数 / GT总声明数

高召回率 = 需要的信息都检索到了
低召回率 = 遗漏了关键信息
```

### Answer Correctness（答案正确性）

```
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 * P * R / (P + R)
Correctness = 0.75 * F1 + 0.25 * Semantic_Similarity

TP = 回答中正确的声明
FP = 回答中错误的声明
FN = 标准答案中遗漏的声明
```

## RAGAS 框架

```python
# 安装
# pip install ragas

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset

# 准备数据
eval_data = {
    "question": ["Python是什么？"],
    "answer": ["Python是编程语言"],
    "contexts": [["Python是一种编程语言..."]],
    "ground_truth": ["Python是解释型编程语言"],
}

dataset = Dataset.from_dict(eval_data)

# 评估
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
print(result)
```

## LLM-as-Judge

### 评估 Prompt 模板

```python
JUDGE_PROMPT = """请评估以下回答的质量。

## 评分标准
5分: 完美回答
4分: 基本正确，小瑕疵
3分: 部分正确
2分: 大部分错误
1分: 完全错误

## 输入
问题: {question}
参考资料: {context}
回答: {answer}

## 输出（JSON）
{{"score": <1-5>, "reason": "<理由>"}}
"""
```

### Judge 注意事项

- ✅ Judge 模型要比被评估模型强（GPT-4 评估 GPT-3.5）
- ✅ 提供详细的评分标准（Rubric）
- ✅ 多次评估取平均（减少随机性）
- ⚠️ 注意位置偏差（先出现的选项更容易被选）
- ⚠️ 注意长度偏差（更长的回答容易得高分）
- ⚠️ 注意自我偏好（GPT-4 倾向给 GPT-4 高分）

## 评估数据集构建

```python
# 评估数据集格式
eval_dataset = [
    {
        "question": "用户问题",
        "ground_truth": "标准答案",
        "retrieved_context": "检索到的内容",
        "generated_answer": "系统生成的回答",
        "metadata": {
            "category": "分类",
            "difficulty": "easy/medium/hard",
        }
    },
]

# 数据集来源
# 1. 人工标注（最准确，最贵）
# 2. LLM 生成 + 人工审核（性价比高）
# 3. 用户反馈收集（真实场景）
# 4. 从文档自动生成 QA 对
```

## 可观测性工具

### LangSmith

```python
# 设置环境变量
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=xxx

# 自动追踪所有 LangChain 调用
# 可视化 Chain 执行过程
# 记录延迟、token 用量、错误
```

### Phoenix (Arize)

```python
import phoenix as px

# 启动 Phoenix
session = px.launch_app()

# 自动追踪 LLM 调用
from phoenix.trace.openai import OpenAIInstrumentor
OpenAIInstrumentor().instrument()
```

### 自建监控

```python
import time
import logging

class RAGMonitor:
    def track_query(self, question, answer, latency, tokens):
        logging.info(json.dumps({
            "question": question,
            "answer_length": len(answer),
            "latency_ms": latency * 1000,
            "tokens_used": tokens,
            "timestamp": time.time(),
        }))
```

## 评估最佳实践

### 评估频率

- 🔄 每次模型/Prompt 变更后
- 📅 每周定期回归测试
- 🚀 上线前必须评估
- 📊 持续监控线上指标

### 评估数据集要求

- 至少 50-100 个样本
- 覆盖各种难度（简单/中等/困难）
- 覆盖各种类型（事实/推理/对比）
- 包含边界情况（无答案/多答案/模糊问题）

### 问题定位

```
忠实度低 → 生成问题 → 优化 Prompt / 降低 temperature
相关性低 → 检索问题 → 优化 embedding / 分块策略
召回率低 → 检索遗漏 → 增加 top_k / 改进查询
正确性低 → 综合问题 → 逐步排查检索和生成
```

## 快速对比表

| 工具 | 类型 | 特点 | 适用场景 |
|------|------|------|---------|
| RAGAS | 评估框架 | 开源、指标全面 | RAG 评估 |
| DeepEval | 评估框架 | 易用、CI 集成 | 自动化测试 |
| LangSmith | 平台 | 追踪+评估+数据集 | LangChain 生态 |
| Phoenix | 可观测性 | 开源、可视化好 | 调试分析 |
| Promptfoo | 测试工具 | Prompt 对比测试 | Prompt 优化 |
