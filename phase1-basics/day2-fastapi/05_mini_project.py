"""
Day 2: 迷你项目 —— Todo API（完整 CRUD）

把今天学的 FastAPI + Pydantic + 依赖注入串起来，
做一个完整的 Todo API，≈ 你用 Express 写的第一个 REST API。

运行方式:
  uv run uvicorn 05_mini_project:app --reload
  打开 http://127.0.0.1:8000/docs 测试所有接口
"""

from fastapi import FastAPI, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum


# ============================================================
# 1. 数据模型定义
# ============================================================

class TodoStatus(str, Enum):
    """待办状态枚举"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"


class TodoCreate(BaseModel):
    """创建待办 —— 请求体模型"""
    title: str = Field(..., min_length=1, max_length=200, description="待办标题")
    description: Optional[str] = Field(None, max_length=1000, description="详细描述")
    priority: int = Field(1, ge=1, le=5, description="优先级 1-5")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "title": "学习 FastAPI",
                    "description": "完成 Day 2 的所有示例",
                    "priority": 3,
                }
            ]
        }
    }


class TodoUpdate(BaseModel):
    """更新待办 —— 所有字段可选"""
    title: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    status: Optional[TodoStatus] = None
    priority: Optional[int] = Field(None, ge=1, le=5)


class TodoResponse(BaseModel):
    """待办响应模型"""
    id: int
    title: str
    description: Optional[str] = None
    status: TodoStatus
    priority: int
    created_at: str
    updated_at: str


class TodoListResponse(BaseModel):
    """待办列表响应"""
    items: list[TodoResponse]
    total: int
    page: int
    size: int


# ============================================================
# 2. 模拟数据库（内存存储）
# ============================================================

class TodoDB:
    """模拟数据库 —— 实际项目会用 SQLAlchemy / Tortoise ORM"""

    def __init__(self):
        self._todos: dict[int, dict] = {}
        self._next_id = 1
        # 预置一些数据
        self._seed_data()

    def _seed_data(self):
        """预置测试数据"""
        seeds = [
            {"title": "学习 Python 基础", "description": "Day 1 内容", "priority": 5},
            {"title": "学习 FastAPI", "description": "Day 2 内容", "priority": 4},
            {"title": "学习数据库", "description": "Day 3 内容", "priority": 3},
        ]
        for seed in seeds:
            self.create(seed)

    def create(self, data: dict) -> dict:
        now = datetime.now().isoformat()
        todo = {
            "id": self._next_id,
            "title": data["title"],
            "description": data.get("description"),
            "status": TodoStatus.PENDING,
            "priority": data.get("priority", 1),
            "created_at": now,
            "updated_at": now,
        }
        self._todos[self._next_id] = todo
        self._next_id += 1
        return todo

    def get(self, todo_id: int) -> Optional[dict]:
        return self._todos.get(todo_id)

    def list(
        self,
        status: Optional[TodoStatus] = None,
        priority: Optional[int] = None,
        page: int = 1,
        size: int = 10,
    ) -> tuple[list[dict], int]:
        items = list(self._todos.values())

        # 过滤
        if status:
            items = [t for t in items if t["status"] == status]
        if priority:
            items = [t for t in items if t["priority"] == priority]

        # 按优先级降序 + 创建时间降序排序
        items.sort(key=lambda t: (-t["priority"], t["created_at"]), reverse=False)

        total = len(items)
        start = (page - 1) * size
        return items[start : start + size], total

    def update(self, todo_id: int, data: dict) -> Optional[dict]:
        todo = self._todos.get(todo_id)
        if not todo:
            return None
        for key, value in data.items():
            if value is not None:
                todo[key] = value
        todo["updated_at"] = datetime.now().isoformat()
        return todo

    def delete(self, todo_id: int) -> bool:
        return self._todos.pop(todo_id, None) is not None

    def get_stats(self) -> dict:
        todos = list(self._todos.values())
        return {
            "total": len(todos),
            "by_status": {
                status.value: len([t for t in todos if t["status"] == status])
                for status in TodoStatus
            },
            "avg_priority": (
                sum(t["priority"] for t in todos) / len(todos) if todos else 0
            ),
        }


# ============================================================
# 3. 依赖注入
# ============================================================

# 全局数据库实例（实际项目用连接池）
todo_db = TodoDB()


def get_todo_db() -> TodoDB:
    """数据库依赖 —— 方便测试时替换"""
    return todo_db


# ============================================================
# 4. API 路由
# ============================================================

app = FastAPI(
    title="Todo API",
    description="Day 2 迷你项目 —— 完整的 Todo CRUD API",
    version="1.0.0",
)


@app.post("/todos", response_model=TodoResponse, status_code=201)
async def create_todo(
    todo: TodoCreate,
    db: TodoDB = Depends(get_todo_db),
):
    """创建待办事项"""
    return db.create(todo.model_dump())


@app.get("/todos", response_model=TodoListResponse)
async def list_todos(
    status: Optional[TodoStatus] = Query(None, description="按状态过滤"),
    priority: Optional[int] = Query(None, ge=1, le=5, description="按优先级过滤"),
    page: int = Query(1, ge=1, description="页码"),
    size: int = Query(10, ge=1, le=100, description="每页数量"),
    db: TodoDB = Depends(get_todo_db),
):
    """
    获取待办列表
    
    支持按状态和优先级过滤，支持分页。
    试试: /todos?status=pending&priority=5&page=1&size=10
    """
    items, total = db.list(status=status, priority=priority, page=page, size=size)
    return TodoListResponse(items=items, total=total, page=page, size=size)


@app.get("/todos/{todo_id}", response_model=TodoResponse)
async def get_todo(
    todo_id: int,
    db: TodoDB = Depends(get_todo_db),
):
    """获取单个待办"""
    todo = db.get(todo_id)
    if not todo:
        raise HTTPException(status_code=404, detail="待办不存在")
    return todo


@app.patch("/todos/{todo_id}", response_model=TodoResponse)
async def update_todo(
    todo_id: int,
    todo: TodoUpdate,
    db: TodoDB = Depends(get_todo_db),
):
    """
    更新待办（部分更新）
    
    只传需要更新的字段，例如:
    - 标记完成: {"status": "done"}
    - 修改标题: {"title": "新标题"}
    """
    update_data = todo.model_dump(exclude_unset=True)
    if not update_data:
        raise HTTPException(status_code=400, detail="没有要更新的字段")

    updated = db.update(todo_id, update_data)
    if not updated:
        raise HTTPException(status_code=404, detail="待办不存在")
    return updated


@app.delete("/todos/{todo_id}")
async def delete_todo(
    todo_id: int,
    db: TodoDB = Depends(get_todo_db),
):
    """删除待办"""
    if not db.delete(todo_id):
        raise HTTPException(status_code=404, detail="待办不存在")
    return {"message": "删除成功", "id": todo_id}


@app.get("/todos/stats/summary")
async def get_stats(
    db: TodoDB = Depends(get_todo_db),
):
    """获取待办统计信息"""
    return db.get_stats()


# ============================================================
# 5. 健康检查（生产环境必备）
# ============================================================

@app.get("/health")
async def health_check():
    """
    健康检查端点 —— K8s / 负载均衡器用来检测服务是否存活
    ≈ Express 里的 app.get("/health", (req, res) => res.json({ status: "ok" }))
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
    }


# ============================================================
# 小结：完整的 API 结构
# ============================================================
#
# POST   /todos              创建待办
# GET    /todos              获取列表（支持过滤 + 分页）
# GET    /todos/{id}         获取单个
# PATCH  /todos/{id}         部分更新
# DELETE /todos/{id}         删除
# GET    /todos/stats/summary 统计信息
# GET    /health             健康检查
#
# 这就是一个标准的 RESTful API 结构，
# 和你用 Express 写的没什么区别，但多了：
# - 自动参数校验（Pydantic）
# - 自动 API 文档（/docs）
# - 类型安全（IDE 自动补全）
# - 异步支持（async/await）
