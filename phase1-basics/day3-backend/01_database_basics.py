"""
Day 3: 数据库基础 —— 对照前端的 localStorage / IndexedDB

作为前端工程师，你用过 localStorage 存数据、用过 Prisma / Drizzle 操作数据库，
后端数据库的核心概念你已经懂了，这里帮你建立 SQL + Python ORM 的映射关系。

本文件内容：
  1. SQLite 快速上手（Python 内置，零配置）
  2. SQL 基础 CRUD
  3. SQLAlchemy ORM（≈ Prisma / Drizzle）
  4. 异步数据库操作

运行方式: python 01_database_basics.py
"""

import sqlite3
import os

# ============================================================
# 1. SQLite —— 零配置的嵌入式数据库
# ============================================================
# 
# 前端类比：
# - localStorage → 简单键值存储
# - IndexedDB → 浏览器端结构化存储
# - SQLite → 文件级关系型数据库（一个 .db 文件就是一个数据库）
#
# 为什么先学 SQLite？
# - Python 内置，不需要安装任何东西
# - 语法和 MySQL / PostgreSQL 几乎一样
# - 开发、测试阶段用 SQLite，生产环境换 PostgreSQL，代码改动很小

DB_PATH = "day3_demo.db"

# 清理旧数据库（每次运行从头开始）
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

# 连接数据库（文件不存在会自动创建）
conn = sqlite3.connect(DB_PATH)
# 让查询结果可以用列名访问（≈ 返回对象而不是数组）
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

print("✅ SQLite 数据库连接成功")


# ============================================================
# 2. 建表 —— CREATE TABLE（≈ Prisma schema / Drizzle schema）
# ============================================================

# Prisma 对照:
# model User {
#   id        Int      @id @default(autoincrement())
#   name      String
#   email     String   @unique
#   age       Int?
#   createdAt DateTime @default(now())
# }

cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        age INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

# 再建一个关联表（一对多关系）
# Prisma 对照:
# model Post {
#   id       Int    @id @default(autoincrement())
#   title    String
#   content  String
#   authorId Int
#   author   User   @relation(fields: [authorId], references: [id])
# }

cursor.execute("""
    CREATE TABLE IF NOT EXISTS posts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        author_id INTEGER NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (author_id) REFERENCES users(id)
    )
""")

conn.commit()
print("✅ 表创建成功")


# ============================================================
# 3. 插入数据 —— INSERT（≈ prisma.user.create()）
# ============================================================

# Prisma: await prisma.user.create({ data: { name: "Alice", email: "alice@example.com", age: 30 } })

# ⚠️ 永远用参数化查询（? 占位符），防止 SQL 注入！
# 这和前端用 Prisma 的 parameterized query 是一个道理
cursor.execute(
    "INSERT INTO users (name, email, age) VALUES (?, ?, ?)",
    ("Alice", "alice@example.com", 30),
)

# 批量插入（≈ prisma.user.createMany()）
users_data = [
    ("Bob", "bob@example.com", 25),
    ("Charlie", "charlie@example.com", 35),
    ("Diana", "diana@example.com", 28),
    ("Eve", "eve@example.com", 32),
]
cursor.executemany(
    "INSERT INTO users (name, email, age) VALUES (?, ?, ?)",
    users_data,
)

conn.commit()
print(f"✅ 插入了 {cursor.rowcount + 1} 个用户")


# 插入文章
posts_data = [
    ("Python 入门", "Python 是一门优雅的语言...", 1),
    ("FastAPI 教程", "FastAPI 是现代 Python Web 框架...", 1),
    ("前端转后端", "作为前端工程师转后端的经验...", 2),
    ("Docker 入门", "Docker 让部署变得简单...", 3),
]
cursor.executemany(
    "INSERT INTO posts (title, content, author_id) VALUES (?, ?, ?)",
    posts_data,
)
conn.commit()


# ============================================================
# 4. 查询数据 —— SELECT（≈ prisma.user.findMany()）
# ============================================================

print("\n--- 查询所有用户 ---")
# Prisma: await prisma.user.findMany()
cursor.execute("SELECT * FROM users")
rows = cursor.fetchall()
for row in rows:
    print(f"  {row['id']}: {row['name']} ({row['email']}), 年龄: {row['age']}")


print("\n--- 条件查询 ---")
# Prisma: await prisma.user.findMany({ where: { age: { gte: 30 } } })
cursor.execute("SELECT * FROM users WHERE age >= ?", (30,))
rows = cursor.fetchall()
for row in rows:
    print(f"  {row['name']}, 年龄: {row['age']}")


print("\n--- 查询单个 ---")
# Prisma: await prisma.user.findUnique({ where: { email: "alice@example.com" } })
cursor.execute("SELECT * FROM users WHERE email = ?", ("alice@example.com",))
user = cursor.fetchone()
print(f"  找到: {user['name']}")


print("\n--- 排序 + 分页 ---")
# Prisma: await prisma.user.findMany({ orderBy: { age: "desc" }, skip: 0, take: 3 })
page = 1
page_size = 3
offset = (page - 1) * page_size
cursor.execute(
    "SELECT * FROM users ORDER BY age DESC LIMIT ? OFFSET ?",
    (page_size, offset),
)
rows = cursor.fetchall()
for row in rows:
    print(f"  {row['name']}, 年龄: {row['age']}")


print("\n--- 聚合查询 ---")
# Prisma: await prisma.user.count()
# Prisma: await prisma.user.aggregate({ _avg: { age: true } })
cursor.execute("SELECT COUNT(*) as total, AVG(age) as avg_age FROM users")
stats = cursor.fetchone()
print(f"  总用户数: {stats['total']}, 平均年龄: {stats['avg_age']:.1f}")


print("\n--- JOIN 查询（关联查询）---")
# Prisma: await prisma.user.findMany({ include: { posts: true } })
# SQL 的 JOIN ≈ Prisma 的 include
cursor.execute("""
    SELECT users.name, posts.title, posts.created_at
    FROM posts
    JOIN users ON posts.author_id = users.id
    ORDER BY posts.created_at DESC
""")
rows = cursor.fetchall()
for row in rows:
    print(f"  {row['name']} 写了: {row['title']}")


# ============================================================
# 5. 更新数据 —— UPDATE（≈ prisma.user.update()）
# ============================================================

print("\n--- 更新数据 ---")
# Prisma: await prisma.user.update({ where: { id: 1 }, data: { age: 31 } })
cursor.execute(
    "UPDATE users SET age = ? WHERE id = ?",
    (31, 1),
)
conn.commit()
print(f"  更新了 {cursor.rowcount} 条记录")

# 验证
cursor.execute("SELECT name, age FROM users WHERE id = 1")
user = cursor.fetchone()
print(f"  Alice 的年龄更新为: {user['age']}")


# ============================================================
# 6. 删除数据 —— DELETE（≈ prisma.user.delete()）
# ============================================================

print("\n--- 删除数据 ---")
# Prisma: await prisma.user.delete({ where: { id: 5 } })
cursor.execute("DELETE FROM users WHERE id = ?", (5,))
conn.commit()
print(f"  删除了 {cursor.rowcount} 条记录")

cursor.execute("SELECT COUNT(*) as total FROM users")
print(f"  剩余用户数: {cursor.fetchone()['total']}")


# ============================================================
# 7. 事务 —— Transaction（数据一致性保证）
# ============================================================
# 
# 前端类比：想象你在做一个转账操作
# - A 账户扣钱 + B 账户加钱，必须同时成功或同时失败
# - 如果扣了 A 的钱但 B 没加上，数据就不一致了
#
# 事务就是保证"要么全做，要么全不做"

print("\n--- 事务示例 ---")

try:
    # 开始事务
    conn.execute("BEGIN")

    # 操作 1: 创建新用户
    conn.execute(
        "INSERT INTO users (name, email, age) VALUES (?, ?, ?)",
        ("Frank", "frank@example.com", 29),
    )

    # 操作 2: 为新用户创建文章
    conn.execute(
        "INSERT INTO posts (title, content, author_id) VALUES (?, ?, ?)",
        ("Frank 的第一篇", "Hello World!", 6),
    )

    # 全部成功，提交
    conn.commit()
    print("  ✅ 事务提交成功")

except Exception as e:
    # 任何一步失败，全部回滚
    conn.rollback()
    print(f"  ❌ 事务回滚: {e}")


# ============================================================
# 8. SQL vs ORM 对照表
# ============================================================
#
# 操作          | 原生 SQL                          | Prisma (TS)                    | SQLAlchemy (Python)
# -------------|-----------------------------------|-------------------------------|--------------------
# 查询全部      | SELECT * FROM users               | prisma.user.findMany()        | session.query(User).all()
# 条件查询      | WHERE age > 30                    | where: { age: { gt: 30 } }    | filter(User.age > 30)
# 创建          | INSERT INTO users ...             | prisma.user.create()          | session.add(user)
# 更新          | UPDATE users SET ...              | prisma.user.update()          | user.name = "new"
# 删除          | DELETE FROM users WHERE ...       | prisma.user.delete()          | session.delete(user)
# 关联查询      | JOIN                              | include: { posts: true }      | relationship()
# 事务          | BEGIN / COMMIT / ROLLBACK         | prisma.$transaction()         | with session.begin()
# 分页          | LIMIT 10 OFFSET 20               | skip: 20, take: 10            | .offset(20).limit(10)

# 清理
conn.close()
print(f"\n✅ Day 3 - Part 1 完成！数据库文件: {DB_PATH}")
print("下一步: 02_sqlalchemy_orm.py —— 用 ORM 替代原生 SQL")
