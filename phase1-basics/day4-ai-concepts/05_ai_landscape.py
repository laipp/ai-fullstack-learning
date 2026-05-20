"""
Day 4: AI 技术全景图 —— 从传统 ML 到 LLM

作为即将成为 AI 全栈工程师的你，需要对整个 AI 领域有一个全局视角。
这个文件帮你建立"地图"，知道每个技术在什么位置、解决什么问题。

本文件内容：
  1. AI 技术发展时间线
  2. 主流 AI 技术分类与应用场景
  3. Transformer 架构简介（LLM 的基础）
  4. AI 工程师 vs AI 研究员的区别
  5. 你的学习路线图

运行方式: python 05_ai_landscape.py（本文件以概念讲解为主）
"""

# ============================================================
# 1. AI 技术发展时间线
# ============================================================

print("=" * 60)
print("1. AI 技术发展时间线")
print("=" * 60)

print("""
前端类比：
  jQuery(2006) → Angular(2010) → React(2013) → Next.js(2016) → RSC(2023)
  每一代解决上一代的痛点，但核心思想是连续的。

AI 也是一样：

  1950s-1980s: 符号 AI（手写规则）
    ≈ 手写 CSS，每个规则都要人定义
    
  1990s-2000s: 传统机器学习
    ≈ jQuery 时代，有了工具但还是很手动
    代表：SVM, 决策树, 随机森林
    
  2012: 深度学习爆发（AlexNet）
    ≈ React 出现，范式转变
    代表：CNN 在图像识别上碾压传统方法
    
  2017: Transformer 架构（"Attention Is All You Need"）
    ≈ Next.js 出现，统一了前后端
    代表：彻底改变了 NLP，后来扩展到所有领域
    
  2018-2020: 预训练模型时代
    ≈ 组件库时代（Ant Design, MUI）
    代表：BERT, GPT-2
    
  2022-now: 大语言模型 (LLM) 时代
    ≈ AI 驱动开发时代
    代表：ChatGPT, Claude, Gemini
    
  2024-now: 多模态 + Agent 时代
    ≈ 全栈 AI 应用
    代表：GPT-4V, Claude 3, AI Agent
""")


# ============================================================
# 2. 主流 AI 技术分类
# ============================================================

print("=" * 60)
print("2. 主流 AI 技术分类")
print("=" * 60)

print("""
┌─────────────────────────────────────────────────────────────────┐
│                        AI 技术全景图                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  计算机视觉 (CV)                                                │
│  ├── 图像分类: "这张图是猫还是狗？"                               │
│  ├── 目标检测: "图中有几个人？在哪里？"                            │
│  ├── 图像生成: Stable Diffusion, DALL-E, Midjourney              │
│  └── OCR: 文字识别                                              │
│      应用: 人脸识别、自动驾驶、医学影像                            │
│                                                                 │
│  自然语言处理 (NLP)                                              │
│  ├── 文本分类: 情感分析、垃圾邮件检测                              │
│  ├── 命名实体识别: 从文本中提取人名、地名                          │
│  ├── 机器翻译: Google Translate                                  │
│  ├── 文本生成: ChatGPT, Claude                                   │
│  └── 问答系统: RAG（检索增强生成）                                │
│      应用: 聊天机器人、内容生成、代码助手                          │
│                                                                 │
│  语音 (Speech)                                                   │
│  ├── 语音识别 (ASR): Whisper                                     │
│  ├── 语音合成 (TTS): 文字转语音                                   │
│  └── 语音克隆: 声音复制                                          │
│                                                                 │
│  推荐系统                                                        │
│  ├── 协同过滤: "买了 A 的人也买了 B"                               │
│  └── 内容推荐: 根据用户画像推荐                                   │
│      应用: 电商、短视频、音乐推荐                                  │
│                                                                 │
│  强化学习 (RL)                                                   │
│  ├── 游戏 AI: AlphaGo, OpenAI Five                               │
│  └── 机器人控制                                                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

对于 AI 全栈工程师，最重要的是 NLP（因为 LLM 属于 NLP）。
""")


# ============================================================
# 3. Transformer 架构简介
# ============================================================

print("=" * 60)
print("3. Transformer —— 现代 AI 的基石")
print("=" * 60)

print("""
Transformer 是 2017 年 Google 提出的架构，是 GPT、BERT、Claude 的基础。

前端类比：
  Transformer ≈ React 的虚拟 DOM + Diff 算法
  它解决了一个核心问题：如何高效处理序列数据中的长距离依赖

核心机制 —— 自注意力 (Self-Attention)：

  传统方法（RNN）：
    "我 → 喜欢 → 吃 → 苹果"
    像 for 循环，一个一个处理，后面的词要等前面处理完
    ≈ 同步渲染，一个组件渲染完才能渲染下一个
    
  Transformer：
    "我 喜欢 吃 苹果" → 同时看所有词之间的关系
    每个词都能直接"注意"到其他所有词
    ≈ 并发渲染，所有组件同时处理

  Self-Attention 的直觉：
    句子: "小明把苹果给了小红，因为她很饿"
    问题: "她"指的是谁？
    
    Attention 机制会计算"她"和每个词的相关性：
    - "她" ↔ "小红": 高相关（因为语义上"她"指代"小红"）
    - "她" ↔ "小明": 中等相关
    - "她" ↔ "苹果": 低相关

Transformer 的两种用法：

  1. Encoder（编码器）→ 理解文本
     代表: BERT
     用途: 文本分类、情感分析、搜索
     ≈ 前端的"读取"操作
     
  2. Decoder（解码器）→ 生成文本
     代表: GPT, Claude
     用途: 文本生成、对话、代码生成
     ≈ 前端的"渲染"操作
     
  3. Encoder-Decoder → 转换文本
     代表: T5, BART
     用途: 翻译、摘要
     ≈ 前端的"转换"操作
""")


# ============================================================
# 4. LLM 的工作原理（简化版）
# ============================================================

print("=" * 60)
print("4. LLM 的工作原理")
print("=" * 60)

print("""
LLM（大语言模型）本质上在做一件事：预测下一个词

  输入: "今天天气"
  模型: P("很好"|"今天天气") = 0.3
        P("不错"|"今天天气") = 0.25
        P("真热"|"今天天气") = 0.15
        ...
  输出: "很好"（概率最高的词）

  然后继续：
  输入: "今天天气很好"
  模型: P("，"|"今天天气很好") = 0.4
  输出: "，"

  如此循环，一个词一个词地生成。

前端类比：
  ≈ 自动补全（VS Code 的 IntelliSense）
  只不过 LLM 的"上下文窗口"更大，理解能力更强

为什么 LLM 这么强？
  1. 规模: 数千亿参数（≈ 超大型组件库）
  2. 数据: 用互联网上的海量文本训练
  3. 涌现能力: 规模大到一定程度，突然会做很多没训练过的事
     ≈ 组件足够多时，可以组合出任意 UI

LLM 的关键概念：

  Token（词元）：
    LLM 不是按"字"处理的，而是按 Token
    "Hello World" → ["Hello", " World"] (2 tokens)
    "你好世界" → ["你好", "世界"] (可能 2-4 tokens)
    ≈ 前端的虚拟 DOM 节点

  Context Window（上下文窗口）：
    模型一次能处理的最大 Token 数
    GPT-4: 128K tokens ≈ 一本小说
    Claude: 200K tokens ≈ 几本小说
    ≈ 浏览器的内存限制

  Temperature（温度）：
    控制输出的随机性
    temperature=0 → 确定性输出（每次一样）
    temperature=1 → 较随机（更有创意）
    ≈ CSS 的 random() 函数的种子

  Prompt（提示词）：
    给 LLM 的输入文本
    好的 Prompt ≈ 好的 Props，决定了输出质量
""")


# ============================================================
# 5. AI 工程师 vs AI 研究员
# ============================================================

print("=" * 60)
print("5. AI 工程师 vs AI 研究员")
print("=" * 60)

print("""
┌──────────────┬──────────────────────┬──────────────────────┐
│              │  AI 研究员            │  AI 工程师            │
├──────────────┼──────────────────────┼──────────────────────┤
│  目标         │  发明新算法           │  用 AI 解决业务问题   │
│  技能         │  数学、论文、实验      │  工程、API、部署      │
│  工具         │  PyTorch、论文        │  API、框架、云服务    │
│  类比         │  发明 React 的人      │  用 React 做产品的人  │
│  数学要求     │  很高                 │  理解概念即可         │
│  编程要求     │  中等                 │  很高                │
│  薪资         │  很高（但岗位少）      │  高（岗位多）         │
└──────────────┴──────────────────────┴──────────────────────┘

你的定位：AI 全栈工程师（AI Engineer）
  - 不需要发明新模型
  - 需要会调用模型 API
  - 需要会做 Prompt Engineering
  - 需要会构建 AI 应用（RAG、Agent、Workflow）
  - 需要会部署和监控 AI 服务
""")


# ============================================================
# 6. 用代码感受 Token 和概率
# ============================================================

print("=" * 60)
print("6. 用代码模拟 LLM 的工作方式")
print("=" * 60)

import random

# 模拟一个超简单的"语言模型"
# 基于统计的下一个词预测

# 训练数据（几个简单的句子）
corpus = [
    "我 喜欢 吃 苹果",
    "我 喜欢 吃 香蕉",
    "我 喜欢 写 代码",
    "他 喜欢 吃 苹果",
    "他 喜欢 写 代码",
    "她 喜欢 看 电影",
    "我 讨厌 写 文档",
]

# 构建 bigram 模型（根据当前词预测下一个词）
# ≈ 最简单的"语言模型"
bigram_counts: dict[str, dict[str, int]] = {}
for sentence in corpus:
    words = sentence.split()
    for i in range(len(words) - 1):
        current = words[i]
        next_word = words[i + 1]
        if current not in bigram_counts:
            bigram_counts[current] = {}
        bigram_counts[current][next_word] = bigram_counts[current].get(next_word, 0) + 1

# 转换为概率
bigram_probs: dict[str, dict[str, float]] = {}
for word, next_words in bigram_counts.items():
    total = sum(next_words.values())
    bigram_probs[word] = {w: c / total for w, c in next_words.items()}

print("Bigram 概率表（≈ 超简化版 LLM）:")
for word, probs in bigram_probs.items():
    prob_str = ", ".join([f'"{w}": {p:.0%}' for w, p in sorted(probs.items(), key=lambda x: -x[1])])
    print(f'  "{word}" → {{{prob_str}}}')


# 用这个"模型"生成文本
def generate(start_word: str, max_length: int = 6) -> str:
    """模拟 LLM 的文本生成过程"""
    words = [start_word]
    current = start_word

    for _ in range(max_length):
        if current not in bigram_probs:
            break
        # 根据概率分布采样下一个词（≈ LLM 的采样过程）
        next_words = list(bigram_probs[current].keys())
        probabilities = list(bigram_probs[current].values())
        next_word = random.choices(next_words, weights=probabilities, k=1)[0]
        words.append(next_word)
        current = next_word

    return " ".join(words)


print("\n生成文本（每次可能不同，因为是概率采样）:")
random.seed(None)  # 不固定种子，每次不同
for i in range(5):
    text = generate("我")
    print(f"  {i + 1}. {text}")

print("""
这就是 LLM 的核心思想！
真正的 LLM 和这个的区别：
  - 不是 bigram，而是看前面所有词（Transformer 的 attention）
  - 不是统计词频，而是用神经网络学习概率分布
  - 参数量从几十个 → 数千亿个
  - 训练数据从 7 句话 → 互联网上的万亿 token
""")


# ============================================================
# 7. 你的学习路线图
# ============================================================

print("=" * 60)
print("7. 接下来的学习路线")
print("=" * 60)

print("""
今天你学了：
  ✅ ML 基本概念（监督学习、分类、回归）
  ✅ 神经网络基础（层、权重、激活函数）
  ✅ 数据预处理（Pandas、特征工程）
  ✅ 完整 ML 项目流程
  ✅ AI 技术全景图

明天（Day 5: LLM 工程概念）你将学：
  📖 Prompt Engineering（提示词工程）
  📖 Embedding 和向量数据库
  📖 RAG（检索增强生成）
  📖 Fine-tuning 概念
  📖 LLM API 调用（OpenAI / Claude）

后天（Day 6: 第一个 AI 应用）你将做：
  🔨 用 FastAPI + LLM API 构建一个真实的 AI 应用
  🔨 实现 RAG 问答系统
  🔨 部署到 Docker

记住：作为 AI 工程师，你不需要从零训练模型，
你需要的是会用模型、会构建应用、会解决业务问题。
""")


print("\n✅ Day 4 - Part 5 完成！")
print("下一步: 06_exercises.py —— 动手练习巩固今天的知识")
