"""
Day 2: FastAPI 入门 —— 对照 Express/Next.js API Routes

你写过 Express 路由或 Next.js API Routes，FastAPI 几乎一样，
但自带类型校验、自动文档、异步支持，体验更像 TS + Zod + Swagger 全家桶。

运行方式: 
  cd day2-fastapi
  uv run uvicorn 01_fastapi_basics:app --reload
  然后打开 http://127.0.0.1:8000/docs 看自动生成的 Swagger 文档
"""

from fastapi import FastAPI, HTTPException, Query, Path
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

# ============================================================
# 1. 创建应用 —— ≈ const app = express()
# ============================================================

app = FastAPI(
    title="Day 2 学习 API",
    description="FastAPI 入门示例",
    version="0.1.0",
)


# ============================================================
# 2. 基础路由 —— ≈ app.get("/", (req, res) => ...)
# ============================================================

# Express:
# app.get("/", (req, res) => {
#   res.json({ message: "Hello World" })
# })

@app.get("/")
async def root():
    """根路由 —— 直接返回 dict，FastAPI 自动转 JSON"""
    return {"message": "Hello World", "timestamp": datetime.now().isoformat()}


# ============================================================
# 3. 路径参数 —— ≈ app.get("/users/:id", ...)
# ============================================================

# Express:
# app.get("/users/:id", (req, res) => {
#   const id = parseInt(req.params.id)
#   res.json({ id })
# })

@app.get("/users/{user_id}")
async def get_user(
    user_id: int = Path(..., description="用户 ID", ge=1)
):
    """
    路径参数自带类型校验！
    - user_id: int → 自动转换 + 校验，传 "abc" 会返回 422 错误
    - ge=1 → 必须 >= 1（greater than or equal）
    """
    # 模拟数据库查询
    fake_db = {
        1: {"id": 1, "name": "Alice", "role": "admin"},
        2: {"id": 2, "name": "Bob", "role": "user"},
    }

    user = fake_db.get(user_id)
    if not user:
        # ≈ res.status(404).json({ detail: "User not found" })
        raise HTTPException(status_code=404, detail="用户不存在")

    return user


# ============================================================
# 4. 查询参数 —— ≈ req.query
# ============================================================

# Express:
# app.get("/items", (req, res) => {
#   const { page = 1, size = 10, q } = req.query
# })

# 模拟数据
fake_items = [
    {"id": i, "name": f"Item {i}", "price": i * 10.5}
    for i in range(1, 51)
]

@app.get("/items")
async def list_items(
    page: int = Query(1, ge=1, description="页码"),
    size: int = Query(10, ge=1, le=100, description="每页数量"),
    q: Optional[str] = Query(None, description="搜索关键词"),
):
    """
    查询参数 —— 函数参数就是查询参数，自带校验
    - 默认值 = 可选参数
    - Query() 可以加校验规则和文档描述
    
    试试: /items?page=2&size=5&q=Item 1
    """
    items = fake_items

    # 搜索过滤
    if q:
        items = [item for item in items if q.lower() in item["name"].lower()]

    # 分页
    start = (page - 1) * size
    end = start + size
    paginated = items[start:end]

    return {
        "items": paginated,
        "total": len(items),
        "page": page,
        "size": size,
    }


# ============================================================
# 5. 请求体 + Pydantic 模型 —— ≈ Zod schema + req.body
# ============================================================

# TS + Zod:
# const CreateUserSchema = z.object({
#   name: z.string().min(2).max(50),
#   email: z.string().email(),
#   age: z.number().int().min(0).max(150).optional(),
# })

class CreateUserRequest(BaseModel):
    """
    Pydantic 模型 ≈ Zod schema + TypeScript interface
    自动校验、自动生成文档、自动序列化
    """
    name: str = Field(..., min_length=2, max_length=50, description="用户名")
    email: str = Field(..., description="邮箱地址")
    age: Optional[int] = Field(None, ge=0, le=150, description="年龄")

    # Pydantic v2 用 model_config 替代 Config 类
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "name": "Alice",
                    "email": "alice@example.com",
                    "age": 30,
                }
            ]
        }
    }


class UserResponse(BaseModel):
    """响应模型 —— 控制返回给前端的字段"""
    id: int
    name: str
    email: str
    age: Optional[int] = None
    created_at: str


# 模拟数据库
users_db: list[dict] = []
next_id = 1


# Express:
# app.post("/users", (req, res) => {
#   const body = CreateUserSchema.parse(req.body)  // Zod 校验
#   // ... 保存到数据库
#   res.status(201).json(user)
# })

@app.post("/users", response_model=UserResponse, status_code=201)
async def create_user(user: CreateUserRequest):
    """
    创建用户
    - 请求体自动用 Pydantic 校验（≈ Zod parse）
    - response_model 控制响应格式（不会泄露多余字段）
    - status_code=201 ≈ res.status(201)
    """
    global next_id

    new_user = {
        "id": next_id,
        "name": user.name,
        "email": user.email,
        "age": user.age,
        "created_at": datetime.now().isoformat(),
    }
    users_db.append(new_user)
    next_id += 1

    return new_user


# ============================================================
# 6. PUT / PATCH / DELETE —— 完整 CRUD
# ============================================================

class UpdateUserRequest(BaseModel):
    """部分更新模型 —— 所有字段可选"""
    name: Optional[str] = Field(None, min_length=2, max_length=50)
    email: Optional[str] = None
    age: Optional[int] = Field(None, ge=0, le=150)


@app.put("/users/{user_id}", response_model=UserResponse)
async def update_user(user_id: int, user: CreateUserRequest):
    """全量更新（PUT）"""
    for i, u in enumerate(users_db):
        if u["id"] == user_id:
            users_db[i].update(user.model_dump())
            return users_db[i]
    raise HTTPException(status_code=404, detail="用户不存在")


@app.patch("/users/{user_id}", response_model=UserResponse)
async def partial_update_user(user_id: int, user: UpdateUserRequest):
    """部分更新（PATCH）—— 只更新传了的字段"""
    for i, u in enumerate(users_db):
        if u["id"] == user_id:
            # exclude_unset=True → 只取前端实际传了的字段
            update_data = user.model_dump(exclude_unset=True)
            users_db[i].update(update_data)
            return users_db[i]
    raise HTTPException(status_code=404, detail="用户不存在")


@app.delete("/users/{user_id}")
async def delete_user(user_id: int):
    """删除用户"""
    for i, u in enumerate(users_db):
        if u["id"] == user_id:
            users_db.pop(i)
            return {"message": "删除成功"}
    raise HTTPException(status_code=404, detail="用户不存在")


# ============================================================
# 7. 获取用户列表
# ============================================================

@app.get("/users", response_model=list[UserResponse])
async def list_users():
    """获取所有用户"""
    return users_db


# ============================================================
# 小结
# ============================================================
# 
# Express / Next.js API Routes    →    FastAPI
# ─────────────────────────────────────────────
# app.get("/path", handler)       →    @app.get("/path")
# req.params.id                   →    路径参数 user_id: int
# req.query.page                  →    查询参数 page: int = 1
# req.body + Zod                  →    Pydantic BaseModel
# res.json(data)                  →    直接 return dict
# res.status(404)                 →    raise HTTPException(404)
# Swagger 手动配                   →    自动生成 /docs
#
# 打开 http://127.0.0.1:8000/docs 体验自动文档！
