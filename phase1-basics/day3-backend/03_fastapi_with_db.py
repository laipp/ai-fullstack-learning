"""
Day 3: FastAPI + SQLAlchemy —— 完整的后端 API

Day 2 的 Todo API 用内存存储，重启就丢数据。
现在接入真正的数据库，这才是生产级后端的样子。

≈ Next.js API Routes + Prisma 的 Python 版本

本文件内容：
  1. 数据库连接管理（连接池 + 依赖注入）
  2. 完整的 CRUD API + 数据库
  3. 数据库迁移概念

运行方式:
  uv run uvicorn 03_fastapi_with_db:app --reload
  打开 http://127.0.0.1:8000/docs 测试

依赖安装: uv add fastapi sqlalchemy uvicorn
"""

from fastapi import FastAPI, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)
from typing import Optional
from datetime import datetime
from enum import Enum
import os


# ============================================================
# 1. 数据库配置
# ============================================================

DB_PATH = "day3_api.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

# 创建引擎（连接池）
# - pool_pre_ping: 自动检测断开的连接
# - echo: True 会打印所有 SQL（调试用）
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # SQLite 特有
    echo=False,
)

# Session 工厂
SessionLocal = sessionmaker(bind=engine)


# ============================================================
# 2. ORM 模型（数据库层）
# ============================================================

class Base(DeclarativeBase):
    pass


class TodoModel(Base):
    """数据库模型 —— 对应数据库表结构"""
    __tablename__ = "todos"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(nullable=False)
    description: Mapped[Optional[str]] = mapped_column(nullable=True)
    status: Mapped[str] = mapped_column(default="pending")
    priority: Mapped[int] = mapped_column(default=1)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now, onupdate=datetime.now
    )


# 建表
Base.metadata.create_all(engine)


# ============================================================
# 3. Pydantic 模型（API 层）
# ============================================================
#
# 重要概念：ORM 模型 vs Pydantic 模型
# - ORM 模型（TodoModel）：定义数据库表结构，和数据库交互
# - Pydantic 模型（TodoCreate 等）：定义 API 请求/响应格式，和前端交互
#
# 这和前端的分层类似：
# - Prisma schema → 数据库层
# - Zod schema → API 校验层
# - TypeScript interface → 前端展示层

class TodoStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"


class TodoCreate(BaseModel):
    """创建请求"""
    title: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    priority: int = Field(1, ge=1, le=5)


class TodoUpdate(BaseModel):
    """更新请求（所有字段可选）"""
    title: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    status: Optional[TodoStatus] = None
    priority: Optional[int] = Field(None, ge=1, le=5)


class TodoResponse(BaseModel):
    """响应模型"""
    id: int
    title: str
    description: Optional[str] = None
    status: str
    priority: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}  # 允许从 ORM 对象转换


class TodoListResponse(BaseModel):
    """列表响应"""
    items: list[TodoResponse]
    total: int
    page: int
    size: int


# ============================================================
# 4. 依赖注入 —— 数据库 Session 管理
# ============================================================

def get_db():
    """
    数据库 Session 依赖
    
    ≈ Next.js 里的:
    const prisma = new PrismaClient()
    // 用完自动断开
    
    yield 的作用：
    - yield 之前：创建 session（请求开始）
    - yield db：把 session 给路由函数用
    - yield 之后（finally）：关闭 session（请求结束）
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ============================================================
# 5. API 路由
# ============================================================

app = FastAPI(
    title="Todo API (with Database)",
    description="Day 3 —— FastAPI + SQLAlchemy 完整示例",
    version="1.0.0",
)


@app.post("/todos", response_model=TodoResponse, status_code=201)
def create_todo(todo: TodoCreate, db: Session = Depends(get_db)):
    """创建待办"""
    db_todo = TodoModel(
        title=todo.title,
        description=todo.description,
        priority=todo.priority,
    )
    db.add(db_todo)
    db.commit()
    db.refresh(db_todo)  # 刷新获取自动生成的 id 和时间戳
    return db_todo


@app.get("/todos", response_model=TodoListResponse)
def list_todos(
    status: Optional[TodoStatus] = Query(None, description="按状态过滤"),
    priority: Optional[int] = Query(None, ge=1, le=5, description="按优先级过滤"),
    q: Optional[str] = Query(None, description="搜索标题"),
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """获取待办列表（支持过滤、搜索、分页）"""
    # 构建查询
    query = select(TodoModel)

    # 动态过滤（≈ Prisma 的 where 条件拼接）
    if status:
        query = query.where(TodoModel.status == status.value)
    if priority:
        query = query.where(TodoModel.priority == priority)
    if q:
        query = query.where(TodoModel.title.contains(q))

    # 总数
    count_query = select(func.count()).select_from(query.subquery())
    total = db.execute(count_query).scalar()

    # 排序 + 分页
    query = (
        query
        .order_by(TodoModel.priority.desc(), TodoModel.created_at.desc())
        .offset((page - 1) * size)
        .limit(size)
    )

    items = db.execute(query).scalars().all()
    return TodoListResponse(items=items, total=total, page=page, size=size)


@app.get("/todos/{todo_id}", response_model=TodoResponse)
def get_todo(todo_id: int, db: Session = Depends(get_db)):
    """获取单个待办"""
    todo = db.execute(
        select(TodoModel).where(TodoModel.id == todo_id)
    ).scalars().first()

    if not todo:
        raise HTTPException(status_code=404, detail="待办不存在")
    return todo


@app.patch("/todos/{todo_id}", response_model=TodoResponse)
def update_todo(
    todo_id: int,
    todo_update: TodoUpdate,
    db: Session = Depends(get_db),
):
    """更新待办（部分更新）"""
    todo = db.execute(
        select(TodoModel).where(TodoModel.id == todo_id)
    ).scalars().first()

    if not todo:
        raise HTTPException(status_code=404, detail="待办不存在")

    # 只更新传了的字段（≈ Prisma 的 update）
    update_data = todo_update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(todo, key, value)

    todo.updated_at = datetime.now()
    db.commit()
    db.refresh(todo)
    return todo


@app.delete("/todos/{todo_id}")
def delete_todo(todo_id: int, db: Session = Depends(get_db)):
    """删除待办"""
    todo = db.execute(
        select(TodoModel).where(TodoModel.id == todo_id)
    ).scalars().first()

    if not todo:
        raise HTTPException(status_code=404, detail="待办不存在")

    db.delete(todo)
    db.commit()
    return {"message": "删除成功", "id": todo_id}


@app.get("/todos/stats/summary")
def get_stats(db: Session = Depends(get_db)):
    """统计信息"""
    total = db.execute(select(func.count(TodoModel.id))).scalar()
    avg_priority = db.execute(select(func.avg(TodoModel.priority))).scalar()

    # 按状态分组统计
    status_counts = {}
    for status in TodoStatus:
        count = db.execute(
            select(func.count(TodoModel.id)).where(
                TodoModel.status == status.value
            )
        ).scalar()
        status_counts[status.value] = count

    return {
        "total": total,
        "avg_priority": round(avg_priority, 1) if avg_priority else 0,
        "by_status": status_counts,
    }


@app.get("/health")
def health_check():
    """健康检查"""
    return {"status": "healthy", "database": "connected"}


# ============================================================
# 小结
# ============================================================
#
# 对比 Day 2 的内存版 Todo API：
#
# Day 2（内存）                    Day 3（数据库）
# ─────────────────────────────────────────────
# list[dict] 存储                 SQLAlchemy ORM + SQLite
# 重启丢数据                      数据持久化
# 手动管理 ID                     数据库自增 ID
# 手动过滤/排序                   SQL 查询（高效）
# 无事务支持                      完整事务支持
# 无并发安全                      数据库级别锁
#
# 这就是从"玩具"到"生产"的差距。
# 下一步学 Docker，把这个 API 容器化部署。
