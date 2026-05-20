"""
Phase 2 - Day 3: pgvector —— SQL + 向量的完美结合

pgvector 是 PostgreSQL 的向量扩展。
如果你的项目已经用了 PostgreSQL，pgvector 是最自然的选择：
  - 不需要额外的数据库
  - 向量和业务数据在同一个库，可以 JOIN
  - 用 SQL 做复杂过滤
  - 支持事务
  - 运维成本低（就是 PostgreSQL）

适用场景：
  - 已有 PostgreSQL 的项目
  - 需要向量 + 关系数据联合查询
  - 中等规模（<500万向量）
  - 需要 ACID 事务保证

本文件内容：
  1. pgvector 安装与配置
  2. 基本操作（CRUD）
  3. 索引类型与性能
  4. 与 SQLAlchemy 集成
  5. 高级查询（JOIN + 向量搜索）
  6. 生产部署建议

运行方式: python 02_pgvector.py
依赖: pip install pgvector psycopg2-binary sqlalchemy
注意: 需要 PostgreSQL + pgvector 扩展（可用 Docker）
"""

# ============================================================
# 1. pgvector 安装与配置
# ============================================================

print("=" * 60)
print("1. pgvector 安装与配置")
print("=" * 60)

print("""
安装 pgvector：

  方式 1: Docker（推荐开发用）
  ─────────────────────────────
  docker run -d \\
    --name pgvector \\
    -e POSTGRES_PASSWORD=postgres \\
    -p 5432:5432 \\
    pgvector/pgvector:pg16

  方式 2: 在已有 PostgreSQL 上安装
  ─────────────────────────────────
  # Ubuntu
  sudo apt install postgresql-16-pgvector
  
  # macOS (Homebrew)
  brew install pgvector

  方式 3: 云服务（自带 pgvector）
  ─────────────────────────────────
  - AWS RDS PostgreSQL 15+
  - Supabase
  - Neon
  - Railway

启用扩展：
  CREATE EXTENSION IF NOT EXISTS vector;
""")


# ============================================================
# 2. 基本 SQL 操作
# ============================================================

print("=" * 60)
print("2. pgvector 基本 SQL 操作")
print("=" * 60)

print("""
-- 创建表（带向量列）
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1536),      -- 1536 维向量（OpenAI）
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP DEFAULT NOW()
);

-- 插入数据
INSERT INTO documents (content, embedding, metadata)
VALUES (
    'Python 是一门编程语言',
    '[0.1, 0.2, 0.3, ...]'::vector,  -- 向量字面量
    '{"category": "language", "level": "beginner"}'
);

-- 向量搜索（余弦相似度）
SELECT content, 1 - (embedding <=> query_vector) AS similarity
FROM documents
ORDER BY embedding <=> query_vector  -- <=> 是余弦距离
LIMIT 5;

-- 向量搜索 + 条件过滤
SELECT content, 1 - (embedding <=> query_vector) AS similarity
FROM documents
WHERE metadata->>'category' = 'language'
  AND created_at > '2024-01-01'
ORDER BY embedding <=> query_vector
LIMIT 5;

距离运算符：
  <->  L2 距离（欧几里得）
  <=>  余弦距离（最常用）
  <#>  内积距离（负内积）
""")


# ============================================================
# 3. SQLAlchemy + pgvector
# ============================================================

print("=" * 60)
print("3. SQLAlchemy + pgvector 集成")
print("=" * 60)

print("""
用 SQLAlchemy ORM 操作 pgvector，代码更 Pythonic。
""")

# 以下代码展示完整的 SQLAlchemy 集成
# 需要实际的 PostgreSQL 连接才能运行

sqlalchemy_example = '''
from sqlalchemy import create_engine, Column, Integer, String, DateTime, text
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector
from datetime import datetime
import numpy as np

# 连接数据库
DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/vectordb"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


# 定义模型
class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(String, nullable=False)
    embedding = Column(Vector(1536))  # 1536 维向量
    metadata_ = Column("metadata", JSONB, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<Document(id={self.id}, content='{self.content[:30]}...')>"


# 创建表
Base.metadata.create_all(engine)

# 启用 pgvector 扩展
with engine.connect() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    conn.commit()


# --- CRUD 操作 ---

def add_document(content: str, embedding: list[float], metadata: dict = None):
    """添加文档"""
    with SessionLocal() as session:
        doc = Document(
            content=content,
            embedding=embedding,
            metadata_=metadata or {},
        )
        session.add(doc)
        session.commit()
        return doc.id


def search_similar(
    query_embedding: list[float],
    top_k: int = 5,
    category: str = None,
) -> list[dict]:
    """向量搜索"""
    with SessionLocal() as session:
        # 基本查询
        query = session.query(
            Document,
            Document.embedding.cosine_distance(query_embedding).label("distance"),
        )
        
        # 条件过滤
        if category:
            query = query.filter(
                Document.metadata_["category"].astext == category
            )
        
        # 排序 + 限制
        results = query.order_by(
            Document.embedding.cosine_distance(query_embedding)
        ).limit(top_k).all()
        
        return [
            {
                "id": doc.id,
                "content": doc.content,
                "metadata": doc.metadata_,
                "similarity": 1 - distance,
            }
            for doc, distance in results
        ]


def batch_add(documents: list[dict]):
    """批量添加"""
    with SessionLocal() as session:
        for doc_data in documents:
            doc = Document(
                content=doc_data["content"],
                embedding=doc_data["embedding"],
                metadata_=doc_data.get("metadata", {}),
            )
            session.add(doc)
        session.commit()


# --- 使用示例 ---

# 添加文档（假设已有 Embedding）
embedding = np.random.randn(1536).tolist()  # 实际用 OpenAI Embedding
add_document(
    content="Python 是最流行的编程语言",
    embedding=embedding,
    metadata={"category": "language", "level": "beginner"},
)

# 搜索
query_embedding = np.random.randn(1536).tolist()
results = search_similar(query_embedding, top_k=3, category="language")
for r in results:
    print(f"  [{r['similarity']:.3f}] {r['content']}")
'''

print(sqlalchemy_example)


# ============================================================
# 4. 索引类型与性能
# ============================================================

print("\n" + "=" * 60)
print("4. 索引类型与性能优化")
print("=" * 60)

print("""
pgvector 支持两种索引：

  1. IVFFlat（倒排文件 + 平面量化）
  ─────────────────────────────────
  CREATE INDEX ON documents 
  USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);
  
  - 构建快，查询较快
  - 需要先有数据才能建索引
  - lists 参数：sqrt(行数) 到 行数/1000
  - 适合：数据量中等，更新频繁

  2. HNSW（层次可导航小世界图）
  ─────────────────────────────────
  CREATE INDEX ON documents 
  USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
  
  - 构建慢，查询更快
  - 可以边插入边建索引
  - m: 每层连接数（16-64）
  - ef_construction: 构建时搜索宽度（64-200）
  - 适合：查询性能要求高，数据相对稳定

性能对比（100万向量，1536维）：
  ┌──────────────────────────────────────────────┐
  │  指标          │ 无索引    │ IVFFlat  │ HNSW   │
  ├───────────────┼──────────┼─────────┼───────┤
  │  查询延迟      │ 500ms    │ 5ms     │ 2ms   │
  │  召回率        │ 100%     │ 95%     │ 99%   │
  │  构建时间      │ -        │ 30s     │ 5min  │
  │  内存占用      │ 基础     │ +10%    │ +30%  │
  └──────────────────────────────────────────────┘

推荐：
  - < 10万行：不建索引也够快
  - 10万-100万：用 HNSW
  - > 100万：考虑 Milvus 或分区

索引参数调优：
  -- HNSW 查询时的搜索宽度（越大越准但越慢）
  SET hnsw.ef_search = 100;  -- 默认 40
  
  -- IVFFlat 查询时探测的列表数
  SET ivfflat.probes = 10;   -- 默认 1
""")


# ============================================================
# 5. 高级查询模式
# ============================================================

print("=" * 60)
print("5. 高级查询：向量 + SQL 的威力")
print("=" * 60)

print("""
pgvector 最大的优势：向量搜索可以和 SQL 无缝结合。

-- 示例 1: 向量搜索 + JOIN（关联用户信息）
SELECT d.content, u.name, 1 - (d.embedding <=> $1) AS similarity
FROM documents d
JOIN users u ON d.user_id = u.id
WHERE u.is_active = true
ORDER BY d.embedding <=> $1
LIMIT 5;

-- 示例 2: 向量搜索 + 全文搜索（混合检索）
SELECT content,
       1 - (embedding <=> $1) AS vector_score,
       ts_rank(to_tsvector('chinese', content), query) AS text_score
FROM documents,
     to_tsquery('chinese', 'Python & 包管理') AS query
WHERE to_tsvector('chinese', content) @@ query
ORDER BY vector_score * 0.7 + text_score * 0.3 DESC
LIMIT 5;

-- 示例 3: 按时间范围 + 向量搜索
SELECT content, created_at, 1 - (embedding <=> $1) AS similarity
FROM documents
WHERE created_at > NOW() - INTERVAL '7 days'
  AND metadata->>'category' = 'ai'
ORDER BY embedding <=> $1
LIMIT 10;

-- 示例 4: 分组聚合 + 向量搜索
SELECT metadata->>'category' AS category,
       COUNT(*) AS doc_count,
       AVG(1 - (embedding <=> $1)) AS avg_similarity
FROM documents
GROUP BY metadata->>'category'
HAVING AVG(1 - (embedding <=> $1)) > 0.5
ORDER BY avg_similarity DESC;
""")


# ============================================================
# 6. 完整的知识库服务（pgvector 版）
# ============================================================

print("=" * 60)
print("6. 完整的知识库服务")
print("=" * 60)

knowledge_base_service = '''
"""
基于 pgvector 的知识库服务
可以直接用在 FastAPI 项目中
"""

from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.dialects.postgresql import JSONB, ARRAY
from pgvector.sqlalchemy import Vector
from datetime import datetime
from typing import Optional
import numpy as np


Base = declarative_base()


class KnowledgeDocument(Base):
    """知识库文档模型"""
    __tablename__ = "knowledge_documents"
    
    id = Column(Integer, primary_key=True)
    title = Column(String(500))
    content = Column(String, nullable=False)
    embedding = Column(Vector(1536))
    chunk_index = Column(Integer, default=0)
    source = Column(String(500))
    category = Column(String(100))
    metadata_ = Column("metadata", JSONB, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PgVectorKnowledgeBase:
    """pgvector 知识库服务"""
    
    def __init__(self, database_url: str, embedding_fn=None):
        self.engine = create_engine(database_url)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self.embedding_fn = embedding_fn or self._default_embedding
        
        # 初始化
        self._init_db()
    
    def _init_db(self):
        """初始化数据库"""
        with self.engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
        Base.metadata.create_all(self.engine)
    
    def _default_embedding(self, text: str) -> list[float]:
        """默认 Embedding（随机，实际用 OpenAI）"""
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(1536).tolist()
    
    def add_document(
        self,
        content: str,
        title: str = "",
        source: str = "",
        category: str = "",
        metadata: dict = None,
    ) -> int:
        """添加单个文档"""
        embedding = self.embedding_fn(content)
        
        with self.SessionLocal() as session:
            doc = KnowledgeDocument(
                title=title,
                content=content,
                embedding=embedding,
                source=source,
                category=category,
                metadata_=metadata or {},
            )
            session.add(doc)
            session.commit()
            return doc.id
    
    def batch_add(self, documents: list[dict]) -> int:
        """批量添加"""
        with self.SessionLocal() as session:
            for doc_data in documents:
                embedding = self.embedding_fn(doc_data["content"])
                doc = KnowledgeDocument(
                    content=doc_data["content"],
                    embedding=embedding,
                    title=doc_data.get("title", ""),
                    source=doc_data.get("source", ""),
                    category=doc_data.get("category", ""),
                    metadata_=doc_data.get("metadata", {}),
                )
                session.add(doc)
            session.commit()
        return len(documents)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """向量搜索"""
        query_embedding = self.embedding_fn(query)
        
        with self.SessionLocal() as session:
            q = session.query(
                KnowledgeDocument,
                (1 - KnowledgeDocument.embedding.cosine_distance(query_embedding)).label("similarity"),
            )
            
            if category:
                q = q.filter(KnowledgeDocument.category == category)
            
            results = q.order_by(
                KnowledgeDocument.embedding.cosine_distance(query_embedding)
            ).limit(top_k).all()
            
            return [
                {
                    "id": doc.id,
                    "title": doc.title,
                    "content": doc.content,
                    "category": doc.category,
                    "source": doc.source,
                    "similarity": float(similarity),
                }
                for doc, similarity in results
                if similarity >= min_similarity
            ]
    
    def delete(self, doc_id: int):
        """删除文档"""
        with self.SessionLocal() as session:
            session.query(KnowledgeDocument).filter(
                KnowledgeDocument.id == doc_id
            ).delete()
            session.commit()
    
    def count(self) -> int:
        """文档总数"""
        with self.SessionLocal() as session:
            return session.query(KnowledgeDocument).count()


# 使用示例
# kb = PgVectorKnowledgeBase(
#     database_url="postgresql://postgres:postgres@localhost:5432/vectordb",
#     embedding_fn=openai_embedding,  # 传入你的 Embedding 函数
# )
# kb.add_document("Python 是编程语言", category="language")
# results = kb.search("编程语言", top_k=3)
'''

print(knowledge_base_service)


# ============================================================
# 7. pgvector vs ChromaDB 对比
# ============================================================

print("\n" + "=" * 60)
print("7. pgvector vs ChromaDB 选型")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────────┐
│  维度          │ ChromaDB           │ pgvector              │
├───────────────┼───────────────────┼─────────────────────┤
│  安装          │ pip install        │ 需要 PostgreSQL       │
│  学习成本      │ 低                 │ 中（需要会 SQL）      │
│  查询语言      │ Python API         │ SQL                  │
│  过滤能力      │ 基本               │ 强（完整 SQL）        │
│  JOIN          │ ❌                 │ ✅                   │
│  事务          │ ❌                 │ ✅ ACID              │
│  规模          │ <100万             │ <500万               │
│  运维          │ 简单               │ 需要 DBA 经验        │
│  生态          │ LangChain 集成好   │ 所有 SQL 工具        │
│  适合          │ 快速原型、小项目    │ 已有 PG 的项目       │
└──────────────────────────────────────────────────────────────┘

选择建议：
  - 新项目、快速验证 → ChromaDB
  - 已有 PostgreSQL → pgvector（不用加新组件）
  - 需要复杂查询（JOIN、聚合）→ pgvector
  - 超大规模（>500万）→ Milvus / Pinecone
""")


print("\n\n✅ Day 3 - Part 2 完成！")
print("下一步: 03_milvus_basics.py —— Milvus 大规模向量检索")
