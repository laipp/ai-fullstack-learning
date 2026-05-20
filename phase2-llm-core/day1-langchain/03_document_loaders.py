"""
Phase 2 - Day 1: 文档加载器 —— 把各种格式的数据喂给 LLM

Phase 1 你的 RAG 只支持纯文本输入。
实际项目中，数据来源五花八门：PDF、网页、Notion、数据库、代码仓库...

LangChain 提供了 100+ 种 Document Loader，统一输出 Document 对象。

本文件内容：
  1. Document 对象结构
  2. 文本文件加载
  3. PDF 加载
  4. 网页加载
  5. Markdown / 代码加载
  6. 自定义 Loader
  7. 批量加载 + 目录加载

运行方式: python 03_document_loaders.py
额外依赖: pip install pypdf beautifulsoup4 unstructured
"""

# ============================================================
# 1. Document 对象 —— 统一的数据结构
# ============================================================

print("=" * 60)
print("1. Document 对象 —— LangChain 的数据单元")
print("=" * 60)

from langchain_core.documents import Document

print("""
所有 Loader 的输出都是 Document 对象列表：

  class Document:
      page_content: str      # 文本内容
      metadata: dict         # 元数据（来源、页码、标题等）

这就像 Phase 1 你定义的：
  @dataclass
  class TextChunk:
      content: str
      metadata: dict

统一的数据结构让后续的分块、向量化、检索都不用关心数据来源。
""")

# 手动创建 Document
doc = Document(
    page_content="LangChain 是一个用于构建 LLM 应用的框架。",
    metadata={
        "source": "langchain_docs",
        "page": 1,
        "author": "Harrison Chase",
        "created_at": "2024-01-01",
    },
)

print(f"内容: {doc.page_content}")
print(f"元数据: {doc.metadata}")
print(f"来源: {doc.metadata['source']}")


# ============================================================
# 2. 文本文件加载
# ============================================================

print("\n" + "=" * 60)
print("2. 文本文件加载")
print("=" * 60)

from langchain_community.document_loaders import TextLoader
import tempfile
import os

# 创建一个临时文件用于演示
sample_text = """# LangChain 学习笔记

## 第一章：基础概念

LangChain 是一个开源框架，帮助开发者构建基于 LLM 的应用。
核心组件包括：Model、Prompt、Chain、Memory、Agent。

## 第二章：实战

用 LangChain 可以快速构建 RAG、Chatbot、Agent 等应用。
"""

# 写入临时文件
temp_dir = tempfile.mkdtemp()
temp_file = os.path.join(temp_dir, "notes.txt")
with open(temp_file, "w", encoding="utf-8") as f:
    f.write(sample_text)

# 加载
loader = TextLoader(temp_file, encoding="utf-8")
docs = loader.load()

print(f"加载了 {len(docs)} 个文档")
print(f"内容预览: {docs[0].page_content[:100]}...")
print(f"元数据: {docs[0].metadata}")


# ============================================================
# 3. PDF 加载
# ============================================================

print("\n" + "=" * 60)
print("3. PDF 加载")
print("=" * 60)

print("""
PDF 是最常见的文档格式。LangChain 支持多种 PDF 加载器：

  加载器                    │ 特点
  ─────────────────────────┼──────────────────────
  PyPDFLoader              │ 最基础，按页分割
  PyMuPDFLoader            │ 更快，支持图片提取
  UnstructuredPDFLoader    │ 最强，支持表格/图片
  PDFPlumberLoader         │ 表格提取最好

安装: pip install pypdf  (最基础的)

示例代码（需要实际 PDF 文件）：
""")

# PDF 加载示例代码（注释形式，因为需要实际文件）
pdf_loader_example = """
from langchain_community.document_loaders import PyPDFLoader

# 基本用法
loader = PyPDFLoader("path/to/document.pdf")
pages = loader.load()  # 每页一个 Document

for page in pages:
    print(f"第 {page.metadata['page']} 页:")
    print(f"  内容: {page.page_content[:100]}...")

# 如果需要更好的表格支持
from langchain_community.document_loaders import PDFPlumberLoader
loader = PDFPlumberLoader("path/to/document.pdf")
docs = loader.load()
"""
print(pdf_loader_example)


# ============================================================
# 4. 网页加载
# ============================================================

print("=" * 60)
print("4. 网页加载")
print("=" * 60)

print("""
从网页抓取内容，常用于：
  - 爬取文档站点
  - 抓取新闻/博客
  - 构建实时知识库

常用加载器：
  WebBaseLoader      │ 基础 HTTP + BeautifulSoup
  RecursiveUrlLoader │ 递归爬取整个站点
  SeleniumLoader     │ 需要 JS 渲染的页面
""")

# WebBaseLoader 示例
web_loader_example = """
from langchain_community.document_loaders import WebBaseLoader

# 加载单个网页
loader = WebBaseLoader("https://docs.python.org/3/tutorial/index.html")
docs = loader.load()
print(f"内容长度: {len(docs[0].page_content)} 字符")

# 加载多个网页
loader = WebBaseLoader([
    "https://python.langchain.com/docs/get_started/introduction",
    "https://python.langchain.com/docs/get_started/quickstart",
])
docs = loader.load()
print(f"加载了 {len(docs)} 个页面")

# 递归爬取（注意：会发很多请求，谨慎使用）
from langchain_community.document_loaders import RecursiveUrlLoader
loader = RecursiveUrlLoader(
    url="https://docs.example.com",
    max_depth=2,  # 最多爬 2 层
)
docs = loader.load()
"""
print(web_loader_example)


# ============================================================
# 5. Markdown 和代码加载
# ============================================================

print("=" * 60)
print("5. Markdown 和代码加载")
print("=" * 60)

print("""
对于技术文档和代码仓库，有专门的加载器：
""")

# --- Markdown 加载 ---
# UnstructuredMarkdownLoader 会解析 Markdown 结构
md_content = """# API 文档

## 用户接口

### POST /users
创建新用户。

**参数：**
- name: 用户名（必填）
- email: 邮箱（必填）

### GET /users/{id}
获取用户信息。

## 订单接口

### POST /orders
创建订单。
"""

# 写入临时文件
md_file = os.path.join(temp_dir, "api_docs.md")
with open(md_file, "w", encoding="utf-8") as f:
    f.write(md_content)

# 用 TextLoader 加载（最简单）
loader = TextLoader(md_file, encoding="utf-8")
docs = loader.load()
print(f"TextLoader 加载 Markdown: {len(docs)} 个文档")
print(f"  全部内容在一个文档里，长度: {len(docs[0].page_content)} 字符")

# --- 按标题分割的 Markdown 加载 ---
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
md_docs = md_splitter.split_text(md_content)

print(f"\nMarkdownHeaderTextSplitter: {len(md_docs)} 个文档")
for doc in md_docs[:3]:
    print(f"  元数据: {doc.metadata}")
    print(f"  内容: {doc.page_content[:60]}...")
    print()


# ============================================================
# 6. 自定义 Loader
# ============================================================

print("=" * 60)
print("6. 自定义 Loader —— 加载任意数据源")
print("=" * 60)

print("""
当内置 Loader 不满足需求时，自己写一个很简单。
只需要实现 load() 方法，返回 Document 列表。
""")

from langchain_core.document_loaders import BaseLoader
from typing import Iterator
import json


class JSONLLoader(BaseLoader):
    """
    加载 JSONL 文件（每行一个 JSON 对象）
    
    常见场景：日志文件、数据导出、训练数据
    """
    
    def __init__(self, file_path: str, content_key: str = "content"):
        self.file_path = file_path
        self.content_key = content_key
    
    def lazy_load(self) -> Iterator[Document]:
        """
        懒加载：逐行读取，不会一次性加载整个文件到内存。
        对于大文件很重要。
        """
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    content = data.pop(self.content_key, "")
                    yield Document(
                        page_content=content,
                        metadata={
                            "source": self.file_path,
                            "line": line_number,
                            **data,  # 其余字段作为元数据
                        },
                    )
                except json.JSONDecodeError:
                    continue  # 跳过无效行


class APILoader(BaseLoader):
    """
    从 API 加载数据
    
    常见场景：从内部系统拉取知识库内容
    """
    
    def __init__(self, base_url: str, endpoints: list[str]):
        self.base_url = base_url
        self.endpoints = endpoints
    
    def lazy_load(self) -> Iterator[Document]:
        """实际项目中用 httpx 请求 API"""
        # 模拟 API 响应
        fake_responses = [
            {"title": "FAQ 1", "content": "如何重置密码？请访问设置页面..."},
            {"title": "FAQ 2", "content": "如何联系客服？请拨打 400-xxx..."},
        ]
        
        for i, resp in enumerate(fake_responses):
            yield Document(
                page_content=resp["content"],
                metadata={
                    "source": f"{self.base_url}/{self.endpoints[i] if i < len(self.endpoints) else 'unknown'}",
                    "title": resp["title"],
                },
            )


# 演示 JSONL Loader
jsonl_data = [
    {"content": "Python 是动态类型语言", "category": "python", "level": "beginner"},
    {"content": "FastAPI 基于 Starlette 和 Pydantic", "category": "web", "level": "intermediate"},
    {"content": "LangChain 用于构建 LLM 应用", "category": "ai", "level": "intermediate"},
]

jsonl_file = os.path.join(temp_dir, "data.jsonl")
with open(jsonl_file, "w", encoding="utf-8") as f:
    for item in jsonl_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

loader = JSONLLoader(jsonl_file, content_key="content")
docs = list(loader.lazy_load())

print(f"JSONL Loader 加载了 {len(docs)} 个文档:")
for doc in docs:
    print(f"  [{doc.metadata.get('category')}] {doc.page_content}")

# 演示 API Loader
print("\nAPI Loader:")
api_loader = APILoader("https://api.example.com", ["faq/1", "faq/2"])
api_docs = list(api_loader.lazy_load())
for doc in api_docs:
    print(f"  [{doc.metadata['title']}] {doc.page_content[:40]}...")


# ============================================================
# 7. 批量加载 + 目录加载
# ============================================================

print("\n" + "=" * 60)
print("7. 批量加载 + 目录加载")
print("=" * 60)

print("""
实际项目中，通常需要加载整个目录的文件。
LangChain 提供了 DirectoryLoader。
""")

from langchain_community.document_loaders import DirectoryLoader

# 创建一些测试文件
for i in range(3):
    with open(os.path.join(temp_dir, f"doc_{i}.txt"), "w", encoding="utf-8") as f:
        f.write(f"这是第 {i+1} 个文档的内容。\n主题：LangChain 学习笔记第 {i+1} 章。")

# 加载整个目录
loader = DirectoryLoader(
    temp_dir,
    glob="**/*.txt",  # 只加载 .txt 文件
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=False,
)

docs = loader.load()
print(f"目录加载了 {len(docs)} 个文档:")
for doc in docs:
    filename = os.path.basename(doc.metadata["source"])
    print(f"  {filename}: {doc.page_content[:40]}...")

# --- 多格式加载策略 ---
print("""
\n生产环境的多格式加载策略：

  文件类型    │ Loader                    │ 注意事项
  ───────────┼──────────────────────────┼──────────────
  .txt       │ TextLoader               │ 注意编码
  .md        │ UnstructuredMarkdownLoader│ 保留结构
  .pdf       │ PyPDFLoader              │ 表格可能丢失
  .docx      │ Docx2txtLoader           │ 格式可能丢失
  .html      │ BSHTMLLoader             │ 去除标签
  .csv       │ CSVLoader                │ 每行一个 Document
  .json      │ JSONLoader               │ 指定 content_key
  代码文件    │ TextLoader + 语言标记     │ 保留完整代码

推荐做法：
  1. 按文件类型分发到不同 Loader
  2. 统一输出 Document，带上 source 和 file_type 元数据
  3. 加载失败的文件记录日志，不要中断整个流程
""")


# 清理临时文件
import shutil
shutil.rmtree(temp_dir, ignore_errors=True)


print("\n\n✅ Day 1 - Part 3 完成！")
print("下一步: 04_text_splitters.py —— 文本分块策略")
