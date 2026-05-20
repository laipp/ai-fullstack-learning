"""
Day 3: SQLAlchemy ORM —— Python 版的 Prisma / Drizzle

你用过 Prisma 定义 schema、自动生成类型、操作数据库，
SQLAlchemy 做的事情一模一样，只是 API 风格不同。

本文件内容：
  1. 模型定义（≈ Prisma schema）
  2. CRUD 操作（≈ prisma.user.create / findMany / update / delete）
  3. 关联关系（≈ @relation）
  4. 查询进阶（过滤、排序、分页、聚合）

运行方式: python 02_sqlalchemy_orm.py
依赖安装: uv add sqlalchemy
"""

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    Float,
    ForeignKey,
    func,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    relationship,
    Mapped,
    mapped_column,
    sessionmaker,
)
from datetime import datetime
from typing import Optional
import os


# ============================================================
# 1. 数据库连接（≈ Prisma 的 datasource db）
# ============================================================

# Prisma:
# datasource db {
#   provider = "sqlite"
#   url      = "file:./dev.db"
# }

DB_PATH = "day3_orm_demo.db"
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

# SQLite 连接字符串，生产环境换成 PostgreSQL:
# "postgresql://user:password@localhost:5432/mydb"
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)

# Session 工厂（≈ Prisma Client 实例）
SessionLocal = sessionmaker(bind=engine)


# ============================================================
# 2. 模型定义（≈ Prisma schema 的 model）
# ============================================================

# 基类（所有模型继承它）
class Base(DeclarativeBase):
    pass


# Prisma 对照:
# model User {
#   id        Int      @id @default(autoincrement())
#   name      String
#   email     String   @unique
#   age       Int?
#   posts     Post[]
#   createdAt DateTime @default(now())
# }

class User(Base):
    __tablename__ = "users"  # 表名

    # mapped_column 是 SQLAlchemy 2.0 的新写法，类型安全
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(200), unique=True)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now
    )

    # 关联关系（≈ Prisma 的 Post[]）
    # back_populates 建立双向关联
    posts: Mapped[list["Post"]] = relationship(back_populates="author")

    def __repr__(self) -> str:
        return f"User(id={self.id}, name={self.name}, email={self.email})"


# Prisma 对照:
# model Post {
#   id        Int      @id @default(autoincrement())
#   title     String
#   content   String
#   author    User     @relation(fields: [authorId], references: [id])
#   authorId  Int
#   createdAt DateTime @default(now())
# }

class Post(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now
    )

    # 关联关系（≈ Prisma 的 author User @relation）
    author: Mapped["User"] = relationship(back_populates="posts")

    def __repr__(self) -> str:
        return f"Post(id={self.id}, title={self.title})"


# 创建所有表（≈ prisma db push / prisma migrate dev）
Base.metadata.create_all(engine)
print("✅ ORM 模型创建成功")


# ============================================================
# 3. CRUD 操作
# ============================================================

# --- Create（创建）---
print("\n--- 创建数据 ---")

with Session(engine) as session:
    # Prisma: await prisma.user.create({ data: { name: "Alice", ... } })
    alice = User(name="Alice", email="alice@example.com", age=30)
    bob = User(name="Bob", email="bob@example.com", age=25)
    charlie = User(name="Charlie", email="charlie@example.com", age=35)

    # 添加到 session（≈ 暂存区）
    session.add_all([alice, bob, charlie])
    # 提交到数据库
    session.commit()

    # commit 后可以访问自动生成的 id
    print(f"  创建了: {alice} (id={alice.id})")
    print(f"  创建了: {bob} (id={bob.id})")
    print(f"  创建了: {charlie} (id={charlie.id})")

    # 创建关联数据（文章）
    posts = [
        Post(title="Python 入门", content="Python 是一门优雅的语言...", author_id=alice.id),
        Post(title="FastAPI 教程", content="FastAPI 是现代 Web 框架...", author_id=alice.id),
        Post(title="前端转后端", content="从 React 到 Python 的旅程...", author_id=bob.id),
    ]
    session.add_all(posts)
    session.commit()
    print(f"  创建了 {len(posts)} 篇文章")


# --- Read（查询）---
print("\n--- 查询数据 ---")

with Session(engine) as session:
    # 查询所有（≈ prisma.user.findMany()）
    users = session.execute(select(User)).scalars().all()
    print(f"  所有用户: {users}")

    # 条件查询（≈ prisma.user.findMany({ where: { age: { gte: 30 } } })）
    adults = session.execute(
        select(User).where(User.age >= 30)
    ).scalars().all()
    print(f"  年龄>=30: {[u.name for u in adults]}")

    # 查询单个（≈ prisma.user.findUnique({ where: { email: "..." } })）
    alice = session.execute(
        select(User).where(User.email == "alice@example.com")
    ).scalars().first()
    print(f"  找到 Alice: {alice}")

    # 模糊查询（≈ prisma.user.findMany({ where: { name: { contains: "li" } } })）
    results = session.execute(
        select(User).where(User.name.like("%li%"))
    ).scalars().all()
    print(f"  名字包含 'li': {[u.name for u in results]}")

    # 排序 + 分页（≈ prisma.user.findMany({ orderBy: { age: "desc" }, skip: 0, take: 2 })）
    page_results = session.execute(
        select(User)
        .order_by(User.age.desc())
        .offset(0)
        .limit(2)
    ).scalars().all()
    print(f"  按年龄降序前2: {[(u.name, u.age) for u in page_results]}")

    # 聚合查询
    count = session.execute(select(func.count(User.id))).scalar()
    avg_age = session.execute(select(func.avg(User.age))).scalar()
    print(f"  总数: {count}, 平均年龄: {avg_age:.1f}")


# --- 关联查询（≈ include）---
print("\n--- 关联查询 ---")

with Session(engine) as session:
    # Prisma: await prisma.user.findUnique({
    #   where: { id: 1 },
    #   include: { posts: true }
    # })
    alice = session.execute(
        select(User).where(User.id == 1)
    ).scalars().first()

    # 通过 relationship 直接访问关联数据（懒加载）
    print(f"  {alice.name} 的文章:")
    for post in alice.posts:
        print(f"    - {post.title}")

    # 反向关联：从文章找作者
    post = session.execute(
        select(Post).where(Post.id == 1)
    ).scalars().first()
    print(f"  文章 '{post.title}' 的作者: {post.author.name}")


# --- Update（更新）---
print("\n--- 更新数据 ---")

with Session(engine) as session:
    # Prisma: await prisma.user.update({ where: { id: 1 }, data: { age: 31 } })
    alice = session.execute(
        select(User).where(User.id == 1)
    ).scalars().first()

    alice.age = 31  # 直接修改属性
    alice.name = "Alice Updated"
    session.commit()
    print(f"  更新后: {alice}")

    # 批量更新
    # Prisma: await prisma.user.updateMany({ where: { age: { lt: 30 } }, data: { age: 30 } })
    from sqlalchemy import update
    result = session.execute(
        update(User).where(User.age < 30).values(age=30)
    )
    session.commit()
    print(f"  批量更新了 {result.rowcount} 条记录")


# --- Delete（删除）---
print("\n--- 删除数据 ---")

with Session(engine) as session:
    # Prisma: await prisma.user.delete({ where: { id: 3 } })
    charlie = session.execute(
        select(User).where(User.id == 3)
    ).scalars().first()

    if charlie:
        session.delete(charlie)
        session.commit()
        print(f"  删除了: {charlie}")

    remaining = session.execute(select(func.count(User.id))).scalar()
    print(f"  剩余用户数: {remaining}")


# ============================================================
# 4. 实用模式：Base Model（通用基类）
# ============================================================
#
# 实际项目中，每个模型都有 id / created_at / updated_at，
# 可以抽出一个基类：
#
# class BaseModel(Base):
#     __abstract__ = True  # 不会创建表
#
#     id: Mapped[int] = mapped_column(primary_key=True)
#     created_at: Mapped[datetime] = mapped_column(default=datetime.now)
#     updated_at: Mapped[datetime] = mapped_column(
#         default=datetime.now, onupdate=datetime.now
#     )
#
# class User(BaseModel):
#     __tablename__ = "users"
#     name: Mapped[str] = mapped_column(String(100))
#     email: Mapped[str] = mapped_column(String(200), unique=True)


# ============================================================
# 5. SQLAlchemy vs Prisma 对照表
# ============================================================
#
# Prisma (TS)                          | SQLAlchemy (Python)
# -------------------------------------|------------------------------------
# prisma.user.create({ data })         | session.add(User(**data)); session.commit()
# prisma.user.findMany()               | session.execute(select(User)).scalars().all()
# prisma.user.findUnique({ where })    | session.execute(select(User).where(...)).scalars().first()
# prisma.user.findMany({ where })      | select(User).where(User.age > 30)
# prisma.user.update({ where, data })  | user.name = "new"; session.commit()
# prisma.user.delete({ where })        | session.delete(user); session.commit()
# include: { posts: true }             | relationship() + 直接访问 user.posts
# orderBy: { age: "desc" }             | .order_by(User.age.desc())
# skip: 10, take: 5                    | .offset(10).limit(5)
# prisma migrate dev                   | alembic revision --autogenerate
# prisma db push                       | Base.metadata.create_all(engine)
# prisma.$transaction()                | with session.begin(): ...

# 清理
print(f"\n✅ Day 3 - Part 2 完成！ORM 数据库文件: {DB_PATH}")
print("下一步: 03_fastapi_with_db.py —— 把数据库接入 FastAPI")
