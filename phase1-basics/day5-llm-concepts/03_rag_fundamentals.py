"""
Day 5: RAG（检索增强生成）—— LLM 应用的核心架构

RAG 是目前最实用的 LLM 应用模式，几乎所有"企业级 AI 应用"都在用。

前端类比：
  你做过"搜索 + 展示"的功能吧？
  1. 用户输入关键词
  2. 从数据库搜索相关数据
  3. 把数据渲染到页面上

  RAG 也是一样：
  1. 用户提问
  2. 从知识库搜索相关文档（用 Embedding 语义搜索）
  3. 把文档 + 问题一起发给 LLM，让它生成回答

本文件内容：
  1. 为什么需要 RAG
  2. RAG 的完整流程
  3. 用 Python 实现一个简单的 RAG 系统
  4. RAG 的优化技巧
  5. RAG vs Fine-tuning

运行方式: python 03_rag_fundamentals.py
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass, field

# ============================================================
# 1. 为什么需要 RAG？
# ============================================================

print("=" * 60)
print("1. 为什么需要 RAG？")
print("=" * 60)

print("""
LLM 的局限性：

  1. 知识截止日期
     LLM 的训练数据有截止日期，不知道最新信息
     ≈ 你的 node_modules 不更新就没有新版本的 API
     
  2. 没有你的私有数据
     LLM 不知道你公司的内部文档、产品手册
     ≈ 公共 npm 包不知道你的业务逻辑
     
  3. 幻觉问题
     LLM 可能编造看起来合理但错误的信息
     ≈ TypeScript 的 any 类型，编译通过但运行出错

RAG 的解决方案：
  "不要让 LLM 凭记忆回答，给它参考资料！"
  
  ≈ 开卷考试 vs 闭卷考试
  - 闭卷（纯 LLM）：凭记忆回答，可能记错
  - 开卷（RAG）：带着参考书回答，更准确

RAG = Retrieval-Augmented Generation（检索增强生成）
  Retrieval = 检索相关文档
  Augmented = 用文档增强 Prompt
  Generation = LLM 生成回答
""")


# ============================================================
# 2. RAG 的完整流程
# ============================================================

print("=" * 60)
print("2. RAG 完整流程")
print("=" * 60)

print("""
┌─────────────────────────────────────────────────────────────┐
│                    RAG 流程图                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  离线阶段（建索引）≈ npm run build                             │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐               │
│  │ 原始文档  │ →  │ 文本分块  │ →  │ 生成向量  │ → 存入向量DB    │
│  │ PDF/MD/.. │    │ Chunking │    │ Embedding │              │
│  └──────────┘    └──────────┘    └──────────┘              │
│                                                             │
│  在线阶段（查询）≈ 用户访问页面                               │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │ 用户提问  │ →  │ 语义搜索  │ →  │ 构建Prompt│ → LLM 生成  │
│  │ "xxx?"   │    │ 向量DB   │    │ 文档+问题 │    回答      │
│  └──────────┘    └──────────┘    └──────────┘              │
│                                                             │
└─────────────────────────────────────────────────────────────┘

前端类比：
  离线阶段 ≈ SSG（静态生成）：提前处理好数据
  在线阶段 ≈ SSR（服务端渲染）：用户请求时实时处理
""")


# ============================================================
# 3. 实现一个简单的 RAG 系统
# ============================================================

print("=" * 60)
print("3. 实现简单的 RAG 系统")
print("=" * 60)

# --- Step 1: 准备知识库 ---
# 模拟一个"FastAPI 文档"知识库
knowledge_base = [
    {
        "title": "FastAPI 简介",
        "content": "FastAPI 是一个现代、快速的 Python Web 框架，用于构建 API。它基于 Python 类型提示，自动生成 API 文档，性能接近 Node.js 和 Go。",
    },
    {
        "title": "路径参数",
        "content": "FastAPI 使用 @app.get('/items/{item_id}') 定义路径参数。参数类型会自动校验，例如 item_id: int 会自动将字符串转为整数，如果转换失败返回 422 错误。",
    },
    {
        "title": "查询参数",
        "content": "函数参数中不属于路径参数的会被自动识别为查询参数。例如 def read_items(skip: int = 0, limit: int = 10) 对应 /items?skip=0&limit=10。",
    },
    {
        "title": "请求体和 Pydantic",
        "content": "FastAPI 使用 Pydantic 模型定义请求体。创建一个继承 BaseModel 的类，FastAPI 会自动校验请求数据、生成文档、序列化响应。类似 TypeScript 的 interface + Zod 校验。",
    },
    {
        "title": "依赖注入",
        "content": "FastAPI 的依赖注入系统使用 Depends() 函数。可以用于数据库连接、认证、权限检查等。类似 React 的 Context + Provider 模式。",
    },
    {
        "title": "中间件",
        "content": "FastAPI 支持 ASGI 中间件，可以在请求处理前后执行代码。常用于 CORS 配置、日志记录、请求计时。使用 @app.middleware('http') 装饰器定义。",
    },
    {
        "title": "异步支持",
        "content": "FastAPI 原生支持 async/await。路由函数可以定义为 async def，支持异步数据库操作、HTTP 请求等。不需要额外配置，和 JavaScript 的 async/await 用法类似。",
    },
    {
        "title": "错误处理",
        "content": "FastAPI 使用 HTTPException 抛出 HTTP 错误。raise HTTPException(status_code=404, detail='Item not found')。也可以自定义异常处理器。",
    },
    {
        "title": "数据库集成",
        "content": "FastAPI 通常配合 SQLAlchemy ORM 使用。通过依赖注入管理数据库会话，使用 Pydantic 模型做数据转换。支持同步和异步数据库驱动。",
    },
    {
        "title": "部署",
        "content": "FastAPI 应用使用 Uvicorn 作为 ASGI 服务器运行。生产环境推荐用 Docker 容器化部署，配合 Gunicorn 做进程管理。命令: uvicorn main:app --host 0.0.0.0 --port 8000。",
    },
]


# --- Step 2: 文本分块 (Chunking) ---
@dataclass
class TextChunk:
    """文本块 ≈ React 组件的最小渲染单元"""
    id: str
    content: str
    metadata: dict = field(default_factory=dict)


def chunk_documents(docs: list[dict]) -> list[TextChunk]:
    """
    文档分块
    
    实际项目中会用更复杂的分块策略：
    - 按段落分块
    - 按 token 数量分块（如每 500 tokens）
    - 重叠分块（相邻块有 10% 重叠，避免信息断裂）
    
    这里简化为每个文档一个块
    """
    chunks = []
    for i, doc in enumerate(docs):
        chunk = TextChunk(
            id=f"chunk_{i}",
            content=f"{doc['title']}: {doc['content']}",
            metadata={"title": doc["title"], "index": i},
        )
        chunks.append(chunk)
    return chunks


chunks = chunk_documents(knowledge_base)
print(f"文档分块完成: {len(chunks)} 个块")


# --- Step 3: 建立向量索引 ---
class VectorIndex:
    """
    向量索引 ≈ 搜索引擎的倒排索引
    
    实际项目中用 ChromaDB / Pinecone 等向量数据库
    这里用 TF-IDF + cosine_similarity 模拟
    """
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.chunks: list[TextChunk] = []
        self.vectors = None
    
    def build(self, chunks: list[TextChunk]):
        """建立索引 ≈ 建立搜索索引"""
        self.chunks = chunks
        texts = [chunk.content for chunk in chunks]
        self.vectors = self.vectorizer.fit_transform(texts)
        print(f"索引建立完成: {len(chunks)} 个块, {self.vectors.shape[1]} 维向量")
    
    def search(self, query: str, top_k: int = 3) -> list[tuple[TextChunk, float]]:
        """语义搜索 ≈ 前端的模糊搜索"""
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.vectors)[0]
        
        top_indices = similarities.argsort()[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # 过滤掉完全不相关的
                results.append((self.chunks[idx], float(similarities[idx])))
        
        return results


index = VectorIndex()
index.build(chunks)


# --- Step 4: RAG 查询引擎 ---
class RAGEngine:
    """
    RAG 查询引擎
    
    前端类比：
      ≈ 一个 API Gateway
      1. 接收用户请求
      2. 从后端获取数据
      3. 组装响应返回给前端
    """
    
    def __init__(self, vector_index: VectorIndex):
        self.index = vector_index
    
    def build_prompt(self, query: str, context_chunks: list[tuple[TextChunk, float]]) -> str:
        """
        构建 RAG Prompt
        
        核心思想：把检索到的文档作为"参考资料"放进 Prompt
        """
        # 组装上下文
        context_parts = []
        for chunk, score in context_chunks:
            context_parts.append(f"[相关度: {score:.2f}] {chunk.content}")
        
        context = "\n\n".join(context_parts)
        
        # 构建完整 Prompt
        prompt = f"""请根据以下参考资料回答用户的问题。
如果参考资料中没有相关信息，请说"根据现有资料无法回答"。
不要编造参考资料中没有的信息。

## 参考资料
{context}

## 用户问题
{query}

## 回答
"""
        return prompt
    
    def query(self, question: str, top_k: int = 3) -> dict:
        """
        完整的 RAG 查询流程
        
        返回：
          - prompt: 构建好的 Prompt（实际项目中发给 LLM）
          - sources: 引用的来源
          - context_chunks: 检索到的文档块
        """
        # Step 1: 检索相关文档
        relevant_chunks = self.index.search(question, top_k=top_k)
        
        # Step 2: 构建 Prompt
        prompt = self.build_prompt(question, relevant_chunks)
        
        # Step 3: 实际项目中这里调用 LLM API
        # response = openai.chat.completions.create(
        #     model="gpt-4",
        #     messages=[{"role": "user", "content": prompt}],
        # )
        # answer = response.choices[0].message.content
        
        return {
            "question": question,
            "prompt": prompt,
            "sources": [
                {"title": chunk.metadata["title"], "score": score}
                for chunk, score in relevant_chunks
            ],
            "num_sources": len(relevant_chunks),
        }


# --- 测试 RAG ---
rag = RAGEngine(index)

questions = [
    "FastAPI 怎么定义路径参数？",
    "如何在 FastAPI 中做数据校验？",
    "FastAPI 怎么部署到生产环境？",
    "FastAPI 支持异步吗？",
]

for q in questions:
    print(f"\n{'─' * 50}")
    print(f"❓ 问题: {q}")
    result = rag.query(q)
    print(f"📚 检索到 {result['num_sources']} 个相关文档:")
    for src in result["sources"]:
        print(f"   - {src['title']} (相关度: {src['score']:.3f})")
    print(f"\n📝 构建的 Prompt (前 200 字):")
    print(f"   {result['prompt'][:200]}...")


# ============================================================
# 4. RAG 优化技巧
# ============================================================

print("\n\n" + "=" * 60)
print("4. RAG 优化技巧")
print("=" * 60)

print("""
RAG 的效果取决于每个环节的质量，就像前端性能优化一样：

1. 分块策略 (Chunking)
   ≈ 前端的代码分割 (Code Splitting)
   
   - 块太大 → 噪声多，相关性低（≈ bundle 太大）
   - 块太小 → 上下文不完整（≈ 过度分割）
   - 推荐：200-500 tokens/块，相邻块重叠 10-20%

2. Embedding 模型选择
   ≈ 选择合适的搜索算法
   
   - OpenAI text-embedding-3-small: 便宜、够用
   - OpenAI text-embedding-3-large: 更精确、更贵
   - 本地模型 (sentence-transformers): 免费、隐私安全

3. 检索策略
   ≈ 前端的搜索优化
   
   - 语义搜索: 用 Embedding 相似度
   - 混合搜索: 语义 + 关键词（BM25）结合
   - 重排序 (Reranking): 先粗筛再精排

4. Prompt 优化
   ≈ 前端的 UI 优化
   
   - 明确指令："根据参考资料回答，不要编造"
   - 来源标注："请标注引用了哪个文档"
   - 格式控制："用 Markdown 格式回答"

5. 评估指标
   ≈ 前端的 Lighthouse 评分
   
   - 检索质量: 检索到的文档是否相关？
   - 生成质量: 回答是否准确、完整？
   - 忠实度: 回答是否基于检索到的文档？（不是编造的）
""")


# ============================================================
# 5. RAG vs Fine-tuning
# ============================================================

print("=" * 60)
print("5. RAG vs Fine-tuning")
print("=" * 60)

print("""
两种让 LLM "学会"新知识的方式：

┌──────────────┬──────────────────────┬──────────────────────┐
│              │  RAG                 │  Fine-tuning          │
├──────────────┼──────────────────────┼──────────────────────┤
│  原理         │  给 LLM 参考资料     │  在新数据上继续训练    │
│  前端类比     │  给组件传 Props      │  修改组件源码          │
│  成本         │  低（只需 API 费用） │  高（需要 GPU 训练）   │
│  更新知识     │  实时（更新文档即可） │  需要重新训练          │
│  适用场景     │  知识问答、文档搜索   │  改变模型风格/能力     │
│  数据需求     │  几十到几万条文档     │  几百到几万条训练样本  │
│  实现难度     │  中等                │  较高                 │
│  幻觉控制     │  好（有来源可追溯）   │  一般                 │
└──────────────┴──────────────────────┴──────────────────────┘

实际项目中的选择：
  - 90% 的场景用 RAG 就够了
  - 需要改变模型"风格"（如客服语气）→ Fine-tuning
  - 需要模型学会新"技能"（如特定格式输出）→ Fine-tuning
  - 两者可以结合使用

作为 AI 工程师，先掌握 RAG，它是你最常用的工具。
""")


print("\n✅ Day 5 - Part 3 完成！")
print("下一步: 04_llm_api_basics.py —— LLM API 调用实战")
