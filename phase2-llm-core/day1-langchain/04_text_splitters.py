"""
Phase 2 - Day 1: 文本分块策略 —— RAG 质量的第一道关

Phase 1 你实现了一个简单的 TextSplitter：按字符数切，带重叠。
但实际项目中，分块策略直接决定 RAG 的检索质量。

切得太大 → 噪声多，检索不精确
切得太小 → 上下文丢失，LLM 无法理解
切错位置 → 把一句话切成两半，语义断裂

本文件内容：
  1. 分块的核心原则
  2. RecursiveCharacterTextSplitter —— 最常用
  3. MarkdownTextSplitter —— 按文档结构切
  4. CodeTextSplitter —— 按代码结构切
  5. SemanticChunker —— 按语义切（高级）
  6. 分块策略选型指南

运行方式: python 04_text_splitters.py
依赖: pip install langchain langchain-text-splitters
"""

# ============================================================
# 1. 分块的核心原则
# ============================================================

print("=" * 60)
print("1. 分块的核心原则")
print("=" * 60)

print("""
分块的目标：让每个 chunk 包含一个完整的语义单元。

  ┌─────────────────────────────────────────────────────┐
  │  好的分块                                            │
  │  ─────────                                          │
  │  Chunk 1: "Python 是动态类型语言，支持多种编程范式"    │
  │  Chunk 2: "FastAPI 是基于 Starlette 的 Web 框架"     │
  │                                                     │
  │  坏的分块                                            │
  │  ─────────                                          │
  │  Chunk 1: "Python 是动态类型语言，支持多种编程"       │
  │  Chunk 2: "范式。FastAPI 是基于 Starlette 的"        │
  │           ↑ 语义被切断了！                            │
  └─────────────────────────────────────────────────────┘

三个关键参数：
  - chunk_size: 每块的最大长度
  - chunk_overlap: 相邻块的重叠长度（保持连续性）
  - separators: 切分优先级（在哪里切）
""")


# ============================================================
# 2. RecursiveCharacterTextSplitter —— 最常用
# ============================================================

print("=" * 60)
print("2. RecursiveCharacterTextSplitter")
print("=" * 60)

from langchain_text_splitters import RecursiveCharacterTextSplitter

print("""
"Recursive" 的含义：按优先级递归尝试不同的分隔符。

默认分隔符优先级：
  ["\\n\\n", "\\n", " ", ""]
  
  1. 先尝试按段落切（\\n\\n）
  2. 段落太长？按行切（\\n）
  3. 行太长？按空格切（" "）
  4. 还是太长？按字符切（""）

这保证了尽可能在语义边界切分。
""")

# 准备测试文本
sample_text = """# Python 基础

Python 是一门高级编程语言，由 Guido van Rossum 于 1991 年创建。
它的设计哲学强调代码的可读性和简洁性。

## 数据类型

Python 支持多种内置数据类型：
- 整数（int）：如 42, -7
- 浮点数（float）：如 3.14, -0.5
- 字符串（str）：如 "hello", 'world'
- 列表（list）：如 [1, 2, 3]
- 字典（dict）：如 {"key": "value"}

## 函数定义

Python 使用 def 关键字定义函数：

def greet(name: str) -> str:
    return f"Hello, {name}!"

函数支持默认参数、可变参数、关键字参数等高级特性。
装饰器可以在不修改函数代码的情况下扩展函数功能。

## 面向对象

Python 支持面向对象编程：
- 类（class）定义对象的模板
- 继承（inheritance）实现代码复用
- 多态（polymorphism）让接口统一
- 封装（encapsulation）隐藏实现细节
"""

# --- 基本用法 ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,       # 每块最大 200 字符
    chunk_overlap=30,     # 重叠 30 字符
    length_function=len,  # 用字符数计算长度
    separators=["\n\n", "\n", "。", "，", " ", ""],  # 中文友好的分隔符
)

chunks = splitter.split_text(sample_text)

print(f"原文长度: {len(sample_text)} 字符")
print(f"分成了 {len(chunks)} 块")
print(f"chunk_size=200, chunk_overlap=30\n")

for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ({len(chunk)} 字符) ---")
    print(chunk[:100] + ("..." if len(chunk) > 100 else ""))
    print()

# --- 对比不同参数 ---
print("=" * 40)
print("参数对比:")
print("=" * 40)

configs = [
    {"chunk_size": 100, "chunk_overlap": 0},
    {"chunk_size": 200, "chunk_overlap": 30},
    {"chunk_size": 500, "chunk_overlap": 50},
]

for config in configs:
    s = RecursiveCharacterTextSplitter(**config)
    chunks = s.split_text(sample_text)
    avg_len = sum(len(c) for c in chunks) / len(chunks)
    print(f"  size={config['chunk_size']:>3}, overlap={config['chunk_overlap']:>2} "
          f"→ {len(chunks):>2} 块, 平均 {avg_len:.0f} 字符/块")


# ============================================================
# 3. MarkdownTextSplitter —— 按文档结构切
# ============================================================

print("\n" + "=" * 60)
print("3. Markdown 分块 —— 保留文档结构")
print("=" * 60)

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

print("""
对于 Markdown 文档，最好按标题层级切分：
  - 每个 section 是一个 chunk
  - 标题信息保留在 metadata 里
  - 检索时可以知道 chunk 属于哪个章节
""")

# 按标题切分
headers_to_split_on = [
    ("#", "title"),
    ("##", "section"),
    ("###", "subsection"),
]

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,  # 保留标题在内容中
)

md_chunks = md_splitter.split_text(sample_text)

print(f"Markdown 按标题切分: {len(md_chunks)} 块\n")
for i, chunk in enumerate(md_chunks):
    print(f"--- Chunk {i+1} ---")
    print(f"  元数据: {chunk.metadata}")
    print(f"  内容: {chunk.page_content[:80]}...")
    print()

# --- 两步切分：先按标题，再按大小 ---
print("--- 两步切分（推荐）---")
print("先按标题切 → 如果某个 section 太长 → 再按字符切\n")

# Step 1: 按标题切
md_chunks = md_splitter.split_text(sample_text)

# Step 2: 对过长的 chunk 再切
char_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20,
)

final_chunks = char_splitter.split_documents(md_chunks)
print(f"两步切分后: {len(final_chunks)} 块")
for i, chunk in enumerate(final_chunks[:5]):
    print(f"  Chunk {i+1}: {len(chunk.page_content)} 字符, 元数据={chunk.metadata}")


# ============================================================
# 4. 代码分块 —— 按语法结构切
# ============================================================

print("\n" + "=" * 60)
print("4. 代码分块 —— 尊重代码结构")
print("=" * 60)

from langchain_text_splitters import Language

print("""
代码不能随便切！要在函数/类的边界切分。

LangChain 支持的语言：
  Python, JavaScript, TypeScript, Java, Go, Rust, 
  C, C++, Ruby, PHP, Scala, Swift, Markdown, HTML, LaTeX...
""")

python_code = '''
import os
from typing import Optional

class UserService:
    """用户服务类"""
    
    def __init__(self, db_url: str):
        self.db_url = db_url
        self.connection = None
    
    def connect(self):
        """建立数据库连接"""
        self.connection = create_connection(self.db_url)
        return self
    
    def get_user(self, user_id: int) -> Optional[dict]:
        """获取用户信息"""
        query = "SELECT * FROM users WHERE id = ?"
        result = self.connection.execute(query, (user_id,))
        return result.fetchone()
    
    def create_user(self, name: str, email: str) -> dict:
        """创建新用户"""
        query = "INSERT INTO users (name, email) VALUES (?, ?)"
        self.connection.execute(query, (name, email))
        self.connection.commit()
        return {"name": name, "email": email}


def main():
    """主函数"""
    service = UserService("sqlite:///users.db")
    service.connect()
    
    user = service.get_user(1)
    print(f"User: {user}")


if __name__ == "__main__":
    main()
'''

# Python 代码分块
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=200,
    chunk_overlap=30,
)

code_chunks = code_splitter.split_text(python_code)

print(f"Python 代码分成 {len(code_chunks)} 块:\n")
for i, chunk in enumerate(code_chunks):
    # 显示每块的第一行（通常是函数/类定义）
    first_line = chunk.strip().split("\n")[0]
    print(f"  Chunk {i+1} ({len(chunk)} 字符): {first_line}")

print("""
\n注意：代码分块器会优先在以下位置切分：
  Python: class, def, if, for, while 等关键字前
  JS/TS:  function, class, if, for 等关键字前
  
这保证了每个 chunk 是一个完整的代码单元。
""")


# ============================================================
# 5. 语义分块（Semantic Chunking）
# ============================================================

print("=" * 60)
print("5. 语义分块 —— 最智能但最贵")
print("=" * 60)

print("""
前面的方法都是基于规则的（字符数、标题、语法）。
语义分块用 Embedding 判断哪里该切：

  原理：
    1. 把文本按句子切分
    2. 计算相邻句子的 Embedding 相似度
    3. 相似度突然下降的地方 = 话题转换 = 切分点

  ┌────────────────────────────────────────────┐
  │  句子1  句子2  句子3 │ 句子4  句子5 │ 句子6  │
  │  ───── 相似 ─────  │  ── 相似 ──  │        │
  │         chunk 1     │   chunk 2    │chunk 3 │
  │                     ↑              ↑        │
  │              相似度下降       相似度下降      │
  └────────────────────────────────────────────┘

  优点：切分最准确，语义完整
  缺点：需要调 Embedding API（成本 + 延迟）
  适用：对质量要求高、文档量不大的场景
""")

# 语义分块的伪代码实现
class SimpleSemanticChunker:
    """
    简化版语义分块器
    
    实际生产中用 langchain_experimental.text_splitter.SemanticChunker
    这里用余弦相似度模拟，帮助理解原理。
    """
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
    
    def _split_sentences(self, text: str) -> list[str]:
        """按句子切分"""
        import re
        # 中文句号、英文句号、换行
        sentences = re.split(r'(?<=[。！？.!?\n])', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _fake_similarity(self, sent1: str, sent2: str) -> float:
        """
        模拟语义相似度（实际用 Embedding 计算）
        这里用简单的字符重叠率模拟
        """
        words1 = set(sent1)
        words2 = set(sent2)
        if not words1 or not words2:
            return 0.0
        overlap = len(words1 & words2)
        return overlap / max(len(words1), len(words2))
    
    def split_text(self, text: str) -> list[str]:
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [text]
        
        chunks = []
        current_chunk = [sentences[0]]
        
        for i in range(1, len(sentences)):
            similarity = self._fake_similarity(sentences[i-1], sentences[i])
            
            if similarity < self.threshold:
                # 相似度低 → 话题转换 → 切分
                chunks.append("".join(current_chunk))
                current_chunk = [sentences[i]]
            else:
                current_chunk.append(sentences[i])
        
        if current_chunk:
            chunks.append("".join(current_chunk))
        
        return chunks


# 演示
semantic_text = """Python 是一门优雅的编程语言。它支持面向对象和函数式编程。Python 的语法简洁易读。
今天天气很好，适合出去散步。公园里的花开了，很漂亮。
机器学习是人工智能的一个分支。深度学习使用神经网络处理数据。"""

chunker = SimpleSemanticChunker(threshold=0.3)
semantic_chunks = chunker.split_text(semantic_text)

print(f"语义分块结果 ({len(semantic_chunks)} 块):")
for i, chunk in enumerate(semantic_chunks):
    print(f"  Chunk {i+1}: {chunk[:60]}...")

print("""
\n实际使用 LangChain 的语义分块器：

  from langchain_experimental.text_splitter import SemanticChunker
  from langchain_openai import OpenAIEmbeddings
  
  chunker = SemanticChunker(
      embeddings=OpenAIEmbeddings(),
      breakpoint_threshold_type="percentile",  # 或 "standard_deviation"
  )
  chunks = chunker.split_text(text)
""")


# ============================================================
# 6. 分块策略选型指南
# ============================================================

print("=" * 60)
print("6. 分块策略选型指南")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────┐
│  数据类型        │ 推荐分块器              │ chunk_size      │
├─────────────────┼────────────────────────┼────────────────┤
│  通用文本        │ RecursiveCharacter      │ 500-1000 字符   │
│  Markdown 文档   │ MarkdownHeader + Char   │ 按标题 + 500   │
│  代码文件        │ Language-specific       │ 200-500 字符    │
│  PDF 文档        │ RecursiveCharacter      │ 500-1000 字符   │
│  FAQ / QA 对     │ 不切（每条就是一个chunk）│ -              │
│  高质量要求      │ SemanticChunker         │ 自动           │
│  表格数据        │ 每行一个 chunk          │ -              │
└──────────────────────────────────────────────────────────────┘

chunk_size 经验值：
  - 太小（<100）：上下文不够，LLM 无法理解
  - 适中（200-500）：适合精确检索
  - 较大（500-1000）：适合需要上下文的场景
  - 太大（>1000）：噪声多，检索不精确

chunk_overlap 经验值：
  - 通常是 chunk_size 的 10-20%
  - 太小：边界信息丢失
  - 太大：重复内容多，浪费 token

实战建议：
  1. 先用 RecursiveCharacter（chunk_size=500, overlap=50）跑起来
  2. 看检索效果，如果不好再调参数
  3. 对于结构化文档（Markdown/代码），用专门的分块器
  4. 对质量要求极高的场景，考虑语义分块
  5. 分块后检查：随机抽几个 chunk 看看是否语义完整
""")


# ============================================================
# 7. 实战：构建一个智能分块 Pipeline
# ============================================================

print("=" * 60)
print("7. 实战：智能分块 Pipeline")
print("=" * 60)

from langchain_core.documents import Document


class SmartChunker:
    """
    智能分块器：根据文件类型自动选择分块策略
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # 通用分块器
        self.default_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""],
        )
        
        # Markdown 分块器
        self.md_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        )
        
        # 代码分块器
        self.code_splitters = {
            ".py": RecursiveCharacterTextSplitter.from_language(
                Language.PYTHON, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ),
            ".js": RecursiveCharacterTextSplitter.from_language(
                Language.JS, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ),
            ".ts": RecursiveCharacterTextSplitter.from_language(
                Language.TS, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ),
        }
    
    def chunk_document(self, doc: Document) -> list[Document]:
        """根据文档类型选择分块策略"""
        source = doc.metadata.get("source", "")
        file_ext = os.path.splitext(source)[1].lower() if source else ""
        
        # 代码文件
        if file_ext in self.code_splitters:
            splitter = self.code_splitters[file_ext]
            chunks = splitter.split_documents([doc])
            return self._add_chunk_metadata(chunks, "code")
        
        # Markdown 文件
        if file_ext in (".md", ".markdown"):
            # 先按标题切
            md_chunks = self.md_header_splitter.split_text(doc.page_content)
            # 再按大小切
            final_chunks = self.default_splitter.split_documents(md_chunks)
            return self._add_chunk_metadata(final_chunks, "markdown")
        
        # 默认：通用分块
        chunks = self.default_splitter.split_documents([doc])
        return self._add_chunk_metadata(chunks, "text")
    
    def _add_chunk_metadata(self, chunks: list[Document], doc_type: str) -> list[Document]:
        """给每个 chunk 添加元数据"""
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(chunks)
            chunk.metadata["doc_type"] = doc_type
        return chunks
    
    def chunk_documents(self, docs: list[Document]) -> list[Document]:
        """批量分块"""
        all_chunks = []
        for doc in docs:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks


# 演示
chunker = SmartChunker(chunk_size=200, chunk_overlap=30)

test_docs = [
    Document(
        page_content=sample_text,
        metadata={"source": "notes.md"},
    ),
    Document(
        page_content=python_code,
        metadata={"source": "service.py"},
    ),
    Document(
        page_content="这是一段普通文本，没有特殊格式。" * 10,
        metadata={"source": "plain.txt"},
    ),
]

all_chunks = chunker.chunk_documents(test_docs)

print(f"3 个文档 → {len(all_chunks)} 个 chunks\n")

# 按来源统计
from collections import Counter
source_counts = Counter(c.metadata["source"] for c in all_chunks)
for source, count in source_counts.items():
    doc_type = next(c.metadata["doc_type"] for c in all_chunks if c.metadata["source"] == source)
    print(f"  {source} ({doc_type}): {count} chunks")


print("\n\n✅ Day 1 - Part 4 完成！")
print("下一步: 05_chains_deep_dive.py —— LCEL 深入")
