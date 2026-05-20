# FastAPI + 常用库速查表

随时查阅，不用死记。

## FastAPI vs Express 对照

| 概念 | Express / Next.js | FastAPI |
|------|------------------|---------|
| 创建应用 | `const app = express()` | `app = FastAPI()` |
| GET 路由 | `app.get("/path", handler)` | `@app.get("/path")` |
| POST 路由 | `app.post("/path", handler)` | `@app.post("/path")` |
| 路径参数 | `req.params.id` | `user_id: int` (函数参数) |
| 查询参数 | `req.query.page` | `page: int = 1` (函数参数) |
| 请求体 | `req.body` + Zod | `user: UserModel` (Pydantic) |
| 返回 JSON | `res.json(data)` | `return data` (直接返回 dict) |
| 状态码 | `res.status(404)` | `raise HTTPException(404)` |
| 中间件 | `app.use(middleware)` | `@app.middleware("http")` |
| CORS | `app.use(cors())` | `app.add_middleware(CORSMiddleware)` |
| 路由分组 | `express.Router()` | `APIRouter()` |
| 依赖注入 | 无原生支持 | `Depends(get_db)` |
| API 文档 | 手动配 Swagger | 自动生成 `/docs` |
| 启动 | `app.listen(3000)` | `uvicorn app:app --reload` |

## Pydantic vs Zod 对照

| 概念 | Zod (TS) | Pydantic (Python) |
|------|----------|-------------------|
| 定义 schema | `z.object({...})` | `class Model(BaseModel):` |
| 必填字段 | `z.string()` | `name: str` |
| 可选字段 | `z.string().optional()` | `name: Optional[str] = None` |
| 默认值 | `z.string().default("hi")` | `name: str = "hi"` |
| 最小长度 | `z.string().min(2)` | `Field(..., min_length=2)` |
| 数值范围 | `z.number().min(0).max(100)` | `Field(..., ge=0, le=100)` |
| 枚举 | `z.enum(["a", "b"])` | `class E(str, Enum)` |
| 嵌套 | `z.object({ addr: AddressSchema })` | `address: Address` |
| 自定义校验 | `.refine(val => ...)` | `@field_validator` |
| 跨字段校验 | `.refine((data) => ...)` | `@model_validator` |
| 转换 | `.transform(val => ...)` | `@field_validator` |
| 解析 | `schema.parse(data)` | `Model(**data)` 或 `Model.model_validate(data)` |
| 导出类型 | `z.infer<typeof schema>` | 模型本身就是类型 |
| JSON Schema | `zodToJsonSchema(schema)` | `Model.model_json_schema()` |

## 常用库映射

| JS/TS 库 | Python 库 | 用途 |
|----------|----------|------|
| axios / fetch | `httpx` | HTTP 客户端 |
| path | `pathlib` | 路径操作 |
| dotenv | `python-dotenv` | 环境变量 |
| dayjs / date-fns | `datetime` (内置) | 日期时间 |
| winston / pino | `logging` (内置) | 日志 |
| zod | `pydantic` | 数据校验 |
| lodash | 内置函数 + 列表推导 | 工具函数 |
| jest / vitest | `pytest` | 测试 |
| uuid | `uuid` (内置) | UUID 生成 |
| bcrypt | `passlib` / `bcrypt` | 密码哈希 |
| jsonwebtoken | `python-jose` / `PyJWT` | JWT |

## httpx 常用操作

```python
import httpx

# 异步请求（推荐）
async with httpx.AsyncClient() as client:
    # GET
    resp = await client.get("/api/users", params={"page": 1})
    
    # POST JSON
    resp = await client.post("/api/users", json={"name": "Alice"})
    
    # POST 表单
    resp = await client.post("/api/login", data={"username": "alice"})
    
    # 带 Header
    resp = await client.get("/api/me", headers={"Authorization": "Bearer xxx"})
    
    # 响应处理
    resp.status_code      # 200
    resp.json()           # 解析 JSON
    resp.text             # 原始文本
    resp.headers          # 响应头

# 同步请求（简单脚本）
resp = httpx.get("https://api.example.com/data")
```

## Pydantic 常用操作

```python
from pydantic import BaseModel, Field

class User(BaseModel):
    name: str = Field(..., min_length=2)
    age: int = Field(0, ge=0)

# 创建
user = User(name="Alice", age=30)
user = User.model_validate({"name": "Alice", "age": 30})
user = User.model_validate_json('{"name": "Alice", "age": 30}')

# 导出
user.model_dump()                    # → dict
user.model_dump(exclude={"age"})     # 排除字段
user.model_dump(exclude_unset=True)  # 只包含显式设置的字段
user.model_dump_json()               # → JSON 字符串
User.model_json_schema()             # → JSON Schema
```

## FastAPI 依赖注入

```python
from fastapi import Depends, Header

# 简单依赖
def get_db():
    db = Database()
    try:
        yield db        # yield = 请求期间使用
    finally:
        db.close()      # finally = 请求结束后清理

# 认证依赖
async def get_user(token: str = Header(...)):
    user = verify_token(token)
    if not user:
        raise HTTPException(401)
    return user

# 使用
@app.get("/items")
async def list_items(
    db = Depends(get_db),
    user = Depends(get_user),
):
    return db.query("SELECT * FROM items")
```

## 启动命令

```bash
# 开发模式（自动重载）
uv run uvicorn main:app --reload

# 指定端口
uv run uvicorn main:app --reload --port 3000

# 生产模式
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4

# 查看自动文档
# Swagger UI: http://127.0.0.1:8000/docs
# ReDoc:      http://127.0.0.1:8000/redoc
```

## 项目结构（推荐）

```
my-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI 应用入口
│   ├── config.py         # 配置（pydantic-settings）
│   ├── models/           # Pydantic 模型
│   │   ├── user.py
│   │   └── todo.py
│   ├── routes/           # 路由（≈ Express Router）
│   │   ├── users.py
│   │   └── todos.py
│   ├── services/         # 业务逻辑
│   │   └── user_service.py
│   ├── dependencies/     # 依赖注入
│   │   ├── auth.py
│   │   └── database.py
│   └── middleware/       # 中间件
│       └── logging.py
├── tests/
├── pyproject.toml
└── .env
```
