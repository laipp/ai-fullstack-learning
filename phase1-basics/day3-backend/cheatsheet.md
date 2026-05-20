# 数据库 + Docker 速查表

随时查阅，不用死记。

## SQL vs Prisma 对照

| 操作 | SQL | Prisma (TS) |
|------|-----|-------------|
| 查询全部 | `SELECT * FROM users` | `prisma.user.findMany()` |
| 条件查询 | `WHERE age > 30` | `where: { age: { gt: 30 } }` |
| 模糊搜索 | `WHERE name LIKE '%ali%'` | `where: { name: { contains: "ali" } }` |
| 排序 | `ORDER BY age DESC` | `orderBy: { age: "desc" }` |
| 分页 | `LIMIT 10 OFFSET 20` | `skip: 20, take: 10` |
| 计数 | `SELECT COUNT(*) FROM users` | `prisma.user.count()` |
| 平均值 | `SELECT AVG(age) FROM users` | `prisma.user.aggregate({ _avg: { age: true } })` |
| 创建 | `INSERT INTO users (name) VALUES ('Alice')` | `prisma.user.create({ data: { name: "Alice" } })` |
| 更新 | `UPDATE users SET age=31 WHERE id=1` | `prisma.user.update({ where: { id: 1 }, data: { age: 31 } })` |
| 删除 | `DELETE FROM users WHERE id=1` | `prisma.user.delete({ where: { id: 1 } })` |
| 关联查询 | `JOIN posts ON users.id = posts.author_id` | `include: { posts: true }` |
| 分组 | `GROUP BY role` | `groupBy: { role: true }` |

## SQLAlchemy vs Prisma 对照

| Prisma (TS) | SQLAlchemy (Python) |
|-------------|---------------------|
| `prisma.user.create({ data })` | `session.add(User(**data)); session.commit()` |
| `prisma.user.findMany()` | `session.execute(select(User)).scalars().all()` |
| `prisma.user.findUnique({ where })` | `select(User).where(User.id == 1).first()` |
| `prisma.user.findMany({ where: { age: { gt: 30 } } })` | `select(User).where(User.age > 30)` |
| `prisma.user.update({ where, data })` | `user.name = "new"; session.commit()` |
| `prisma.user.delete({ where })` | `session.delete(user); session.commit()` |
| `include: { posts: true }` | `relationship()` + `user.posts` |
| `orderBy: { age: "desc" }` | `.order_by(User.age.desc())` |
| `skip: 10, take: 5` | `.offset(10).limit(5)` |
| `prisma migrate dev` | `alembic revision --autogenerate` |
| `prisma db push` | `Base.metadata.create_all(engine)` |
| `prisma.$transaction()` | `with session.begin(): ...` |

## SQLAlchemy 常用操作

```python
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import Session, Mapped, mapped_column, relationship

# 连接数据库
engine = create_engine("sqlite:///app.db")
# PostgreSQL: create_engine("postgresql://user:pass@localhost:5432/db")

# 定义模型
class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    posts: Mapped[list["Post"]] = relationship(back_populates="author")

# CRUD
with Session(engine) as session:
    # Create
    user = User(name="Alice")
    session.add(user)
    session.commit()

    # Read
    users = session.execute(select(User)).scalars().all()
    user = session.execute(select(User).where(User.id == 1)).scalars().first()

    # Update
    user.name = "Alice Updated"
    session.commit()

    # Delete
    session.delete(user)
    session.commit()

    # 聚合
    count = session.execute(select(func.count(User.id))).scalar()
    avg = session.execute(select(func.avg(User.age))).scalar()
```

## SQLAlchemy 查询技巧

```python
# 条件查询
select(User).where(User.age > 30)
select(User).where(User.name.like("%ali%"))        # 模糊搜索
select(User).where(User.age.in_([25, 30, 35]))     # IN 查询
select(User).where(User.age.between(20, 30))       # BETWEEN
select(User).where(User.email.is_(None))            # IS NULL

# 多条件
from sqlalchemy import and_, or_
select(User).where(and_(User.age > 20, User.age < 40))
select(User).where(or_(User.role == "admin", User.role == "superadmin"))

# 排序 + 分页
select(User).order_by(User.age.desc()).offset(0).limit(10)

# JOIN
select(User, Post).join(Post, User.id == Post.author_id)

# GROUP BY + 聚合
select(User.role, func.count(User.id)).group_by(User.role)
```

## FastAPI + 数据库模式

```python
from fastapi import Depends
from sqlalchemy.orm import Session

# 依赖注入
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# 路由中使用
@app.get("/users")
def list_users(db: Session = Depends(get_db)):
    return db.execute(select(User)).scalars().all()
```

## Docker 命令速查

| 操作 | 命令 |
|------|------|
| 构建镜像 | `docker build -t name .` |
| 运行容器 | `docker run -p 8000:8000 name` |
| 后台运行 | `docker run -d -p 8000:8000 --name c name` |
| 查看容器 | `docker ps` |
| 查看所有容器 | `docker ps -a` |
| 查看日志 | `docker logs container_name` |
| 实时日志 | `docker logs -f container_name` |
| 停止容器 | `docker stop container_name` |
| 删除容器 | `docker rm container_name` |
| 进入容器 | `docker exec -it container_name bash` |
| 查看镜像 | `docker images` |
| 删除镜像 | `docker rmi image_name` |
| 清理全部 | `docker system prune -a` |

## Docker Compose 命令速查

| 操作 | 命令 |
|------|------|
| 启动所有服务 | `docker compose up` |
| 后台启动 | `docker compose up -d` |
| 重新构建并启动 | `docker compose up --build` |
| 查看状态 | `docker compose ps` |
| 查看日志 | `docker compose logs service_name` |
| 停止所有 | `docker compose down` |
| 停止并删除数据 | `docker compose down -v` |

## Dockerfile 模板

```dockerfile
FROM python:3.12-slim
WORKDIR /app

# 先装依赖（利用缓存）
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen --no-dev

# 再复制代码
COPY . .

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## docker-compose.yml 模板

```yaml
version: "3.8"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://postgres:password@db:5432/myapp
    depends_on:
      - db

  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: password
      POSTGRES_DB: myapp
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

## 常见陷阱

1. **SQLite 线程安全**：`connect_args={"check_same_thread": False}` 在 FastAPI 中必须加
2. **Session 泄漏**：用完 session 一定要 close，推荐用 `with Session(engine)` 或依赖注入
3. **N+1 查询**：访问 `user.posts` 会触发额外查询，大量数据时用 `joinedload` 优化
4. **忘记 commit**：`session.add()` 后必须 `session.commit()` 才会写入数据库
5. **Docker 端口冲突**：本机已有 PostgreSQL 运行时，5432 端口会冲突，换个端口映射
6. **数据卷**：`docker compose down -v` 会删除数据卷，生产环境慎用
7. **from_attributes**：Pydantic 模型要加 `model_config = {"from_attributes": True}` 才能从 ORM 对象转换
