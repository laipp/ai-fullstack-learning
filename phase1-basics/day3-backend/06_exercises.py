"""
Day 3 练习题 —— 动手巩固数据库 + Docker

每道题都有提示，写完后运行 python 06_exercises.py 验证。
"""

import sqlite3
import os
from datetime import datetime


# ============================================================
# 练习 1: 原生 SQL —— 建表 + CRUD
# ============================================================
# 场景：创建一个简单的笔记应用数据库
# 要求：
# - 创建 notes 表：id, title, content, category, created_at
# - 插入 3 条测试数据
# - 查询所有笔记
# - 按 category 过滤
# - 更新一条笔记的 title
# - 删除一条笔记

DB_PATH = "exercise_notes.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# 建表
cursor.execute("""
    CREATE TABLE notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'general',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

# 插入数据
notes_data = [
    ("Python 学习笔记", "今天学了 SQLAlchemy ORM...", "tech"),
    ("买菜清单", "西红柿、鸡蛋、青菜", "life"),
    ("Docker 笔记", "Dockerfile 的基本结构...", "tech"),
]
cursor.executemany(
    "INSERT INTO notes (title, content, category) VALUES (?, ?, ?)",
    notes_data,
)
conn.commit()

# 查询所有
cursor.execute("SELECT * FROM notes")
all_notes = cursor.fetchall()
assert len(all_notes) == 3, f"应该有 3 条笔记，实际 {len(all_notes)}"

# 按 category 过滤
cursor.execute("SELECT * FROM notes WHERE category = ?", ("tech",))
tech_notes = cursor.fetchall()
assert len(tech_notes) == 2, f"tech 分类应该有 2 条，实际 {len(tech_notes)}"

# 更新
cursor.execute(
    "UPDATE notes SET title = ? WHERE id = ?",
    ("Python + SQLAlchemy 学习笔记", 1),
)
conn.commit()
cursor.execute("SELECT title FROM notes WHERE id = 1")
assert cursor.fetchone()["title"] == "Python + SQLAlchemy 学习笔记"

# 删除
cursor.execute("DELETE FROM notes WHERE id = ?", (2,))
conn.commit()
cursor.execute("SELECT COUNT(*) as total FROM notes")
assert cursor.fetchone()["total"] == 2

conn.close()
os.remove(DB_PATH)
print("✅ 练习 1 通过 - 原生 SQL CRUD")


# ============================================================
# 练习 2: SQLAlchemy ORM 模型设计
# ============================================================
# 设计一个博客系统的 ORM 模型：
# - User: id, username, email, created_at
# - Post: id, title, content, author_id (外键), created_at
# - 一个用户可以有多篇文章（一对多）

from sqlalchemy import create_engine, select, func, ForeignKey, String, Text
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    Mapped,
    mapped_column,
    relationship,
)
from typing import Optional

DB_PATH = "exercise_blog.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

engine = create_engine(f"sqlite:///{DB_PATH}")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    email: Mapped[str] = mapped_column(String(200), unique=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    posts: Mapped[list["Post"]] = relationship(back_populates="author")

    def __repr__(self) -> str:
        return f"User(id={self.id}, username={self.username})"


class Post(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    author: Mapped["User"] = relationship(back_populates="posts")

    def __repr__(self) -> str:
        return f"Post(id={self.id}, title={self.title})"


Base.metadata.create_all(engine)

# 验证：创建数据并测试关联
with Session(engine) as session:
    user = User(username="alice", email="alice@example.com")
    session.add(user)
    session.commit()

    post1 = Post(title="第一篇", content="Hello World!", author_id=user.id)
    post2 = Post(title="第二篇", content="学习 SQLAlchemy", author_id=user.id)
    session.add_all([post1, post2])
    session.commit()

    # 测试关联查询
    alice = session.execute(
        select(User).where(User.username == "alice")
    ).scalars().first()
    assert len(alice.posts) == 2, f"Alice 应该有 2 篇文章，实际 {len(alice.posts)}"
    assert alice.posts[0].author.username == "alice"

os.remove(DB_PATH)
print("✅ 练习 2 通过 - SQLAlchemy ORM 模型设计")


# ============================================================
# 练习 3: 复杂查询
# ============================================================
# 使用 SQLAlchemy 实现以下查询：
# - 查询发表文章数最多的用户
# - 查询每个用户的文章数
# - 模糊搜索文章标题

DB_PATH = "exercise_query.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

engine2 = create_engine(f"sqlite:///{DB_PATH}")
Base.metadata.create_all(engine2)

with Session(engine2) as session:
    # 准备测试数据
    users = [
        User(username="alice", email="alice@test.com"),
        User(username="bob", email="bob@test.com"),
        User(username="charlie", email="charlie@test.com"),
    ]
    session.add_all(users)
    session.commit()

    posts = [
        Post(title="Python 入门", content="...", author_id=1),
        Post(title="Python 进阶", content="...", author_id=1),
        Post(title="Python 高级", content="...", author_id=1),
        Post(title="JavaScript 入门", content="...", author_id=2),
        Post(title="Docker 教程", content="...", author_id=2),
    ]
    session.add_all(posts)
    session.commit()

    # 查询 1: 每个用户的文章数
    user_post_counts = session.execute(
        select(User.username, func.count(Post.id).label("post_count"))
        .join(Post, User.id == Post.author_id, isouter=True)
        .group_by(User.id)
        .order_by(func.count(Post.id).desc())
    ).all()

    assert user_post_counts[0][0] == "alice"  # alice 文章最多
    assert user_post_counts[0][1] == 3
    assert user_post_counts[1][1] == 2  # bob 2 篇
    assert user_post_counts[2][1] == 0  # charlie 0 篇

    # 查询 2: 模糊搜索标题包含 "Python" 的文章
    python_posts = session.execute(
        select(Post).where(Post.title.like("%Python%"))
    ).scalars().all()
    assert len(python_posts) == 3

    # 查询 3: 查询发表文章数最多的用户
    top_author = session.execute(
        select(User.username, func.count(Post.id).label("cnt"))
        .join(Post, User.id == Post.author_id)
        .group_by(User.id)
        .order_by(func.count(Post.id).desc())
        .limit(1)
    ).first()
    assert top_author[0] == "alice"

os.remove(DB_PATH)
print("✅ 练习 3 通过 - 复杂查询")


# ============================================================
# 练习 4: 事务处理
# ============================================================
# 场景：模拟转账操作
# - accounts 表：id, name, balance
# - 从 Alice 转 100 给 Bob
# - 如果余额不足，整个事务回滚

DB_PATH = "exercise_transaction.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE accounts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        balance REAL NOT NULL DEFAULT 0
    )
""")
cursor.executemany(
    "INSERT INTO accounts (name, balance) VALUES (?, ?)",
    [("Alice", 500.0), ("Bob", 300.0)],
)
conn.commit()


def transfer(conn, from_id: int, to_id: int, amount: float) -> bool:
    """
    转账函数 —— 使用事务保证数据一致性
    成功返回 True，余额不足返回 False
    """
    try:
        conn.execute("BEGIN")

        # 检查余额
        cursor = conn.execute(
            "SELECT balance FROM accounts WHERE id = ?", (from_id,)
        )
        from_balance = cursor.fetchone()["balance"]

        if from_balance < amount:
            conn.rollback()
            return False

        # 扣款
        conn.execute(
            "UPDATE accounts SET balance = balance - ? WHERE id = ?",
            (amount, from_id),
        )
        # 入账
        conn.execute(
            "UPDATE accounts SET balance = balance + ? WHERE id = ?",
            (amount, to_id),
        )

        conn.commit()
        return True

    except Exception:
        conn.rollback()
        return False


# 测试正常转账
assert transfer(conn, 1, 2, 100.0) == True
cursor.execute("SELECT balance FROM accounts WHERE id = 1")
assert cursor.fetchone()["balance"] == 400.0
cursor.execute("SELECT balance FROM accounts WHERE id = 2")
assert cursor.fetchone()["balance"] == 400.0

# 测试余额不足
assert transfer(conn, 1, 2, 9999.0) == False
cursor.execute("SELECT balance FROM accounts WHERE id = 1")
assert cursor.fetchone()["balance"] == 400.0  # 余额不变

conn.close()
os.remove(DB_PATH)
print("✅ 练习 4 通过 - 事务处理")


# ============================================================
# 练习 5: FastAPI + 数据库集成测试
# ============================================================
# 用 TestClient 测试一个带数据库的 API
# 要求：
# - 创建笔记 API（POST /notes）
# - 获取笔记列表 API（GET /notes）
# - 用 TestClient 测试完整流程

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from pydantic import BaseModel as PydanticBaseModel, Field
from sqlalchemy.orm import sessionmaker as sm

DB_PATH = "exercise_api_test.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

test_engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
TestSession = sm(bind=test_engine)


class TestBase(DeclarativeBase):
    pass


class NoteModel(TestBase):
    __tablename__ = "notes"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)


TestBase.metadata.create_all(test_engine)


class NoteCreate(PydanticBaseModel):
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class NoteResponse(PydanticBaseModel):
    id: int
    title: str
    content: str
    created_at: datetime
    model_config = {"from_attributes": True}


note_app = FastAPI()


def get_test_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


@note_app.post("/notes", response_model=NoteResponse, status_code=201)
def create_note(note: NoteCreate, db: Session = Depends(get_test_db)):
    db_note = NoteModel(title=note.title, content=note.content)
    db.add(db_note)
    db.commit()
    db.refresh(db_note)
    return db_note


@note_app.get("/notes", response_model=list[NoteResponse])
def list_notes(db: Session = Depends(get_test_db)):
    return db.execute(select(NoteModel)).scalars().all()


# 用 TestClient 测试
client = TestClient(note_app)

# 创建笔记
resp = client.post("/notes", json={"title": "测试笔记", "content": "这是内容"})
assert resp.status_code == 201
note = resp.json()
assert note["title"] == "测试笔记"
assert note["id"] == 1

# 再创建一条
resp = client.post("/notes", json={"title": "第二条", "content": "更多内容"})
assert resp.status_code == 201

# 获取列表
resp = client.get("/notes")
assert resp.status_code == 200
notes = resp.json()
assert len(notes) == 2

# 校验失败
resp = client.post("/notes", json={"title": "", "content": "内容"})
assert resp.status_code == 422  # Pydantic 校验失败

os.remove(DB_PATH)
print("✅ 练习 5 通过 - FastAPI + 数据库集成测试")


print("\n🎉 所有练习完成！Day 3 数据库 + Docker 搞定")
print("明天进入 Day 4: AI/ML 核心概念")
