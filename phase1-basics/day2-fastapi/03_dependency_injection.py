"""
Day 2: FastAPI 依赖注入 + 中间件 —— 对照 Express middleware

Express 用 middleware 处理认证、日志等横切关注点，
FastAPI 用依赖注入（Depends）实现同样的事，但更灵活、可测试。

运行方式: uv run uvicorn 03_dependency_injection:app --reload
"""

from fastapi import FastAPI, Depends, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Annotated
import time
import logging

app = FastAPI(title="依赖注入示例")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# 1. 基础依赖注入 —— ≈ Express middleware 但更精确
# ============================================================

# Express middleware（全局，所有路由都执行）:
# app.use((req, res, next) => {
#   const page = parseInt(req.query.page) || 1
#   req.pagination = { page, size: 10 }
#   next()
# })

# FastAPI Depends（按需注入，只在需要的路由执行）:

class PaginationParams(BaseModel):
    page: int = 1
    size: int = 10
    offset: int = 0


def get_pagination(page: int = 1, size: int = 10) -> PaginationParams:
    """分页参数依赖 —— 可复用的参数解析逻辑"""
    return PaginationParams(page=page, size=size, offset=(page - 1) * size)


@app.get("/items")
async def list_items(
    pagination: PaginationParams = Depends(get_pagination),
):
    """使用分页依赖 —— 不用每个路由都写分页逻辑"""
    fake_items = [{"id": i, "name": f"Item {i}"} for i in range(1, 101)]
    items = fake_items[pagination.offset : pagination.offset + pagination.size]
    return {"items": items, "page": pagination.page, "total": 100}


@app.get("/products")
async def list_products(
    pagination: PaginationParams = Depends(get_pagination),
):
    """另一个路由也能复用同样的分页逻辑"""
    fake_products = [{"id": i, "name": f"Product {i}"} for i in range(1, 51)]
    products = fake_products[pagination.offset : pagination.offset + pagination.size]
    return {"products": products, "page": pagination.page, "total": 50}


# ============================================================
# 2. 认证依赖 —— ≈ Express auth middleware
# ============================================================

# Express:
# const authMiddleware = (req, res, next) => {
#   const token = req.headers.authorization?.replace("Bearer ", "")
#   if (!token) return res.status(401).json({ error: "Unauthorized" })
#   req.user = verifyToken(token)
#   next()
# }
# app.get("/profile", authMiddleware, (req, res) => { ... })

# 模拟用户数据库
fake_users_db = {
    "token_alice": {"id": 1, "name": "Alice", "role": "admin"},
    "token_bob": {"id": 2, "name": "Bob", "role": "user"},
}


class CurrentUser(BaseModel):
    id: int
    name: str
    role: str


async def get_current_user(
    authorization: Annotated[Optional[str], Header()] = None,
) -> CurrentUser:
    """
    认证依赖 —— 从 Header 提取 token，验证用户
    ≈ Express auth middleware，但只在需要的路由生效
    """
    if not authorization:
        raise HTTPException(status_code=401, detail="缺少 Authorization 头")

    token = authorization.replace("Bearer ", "")
    user_data = fake_users_db.get(token)

    if not user_data:
        raise HTTPException(status_code=401, detail="无效的 token")

    return CurrentUser(**user_data)


async def require_admin(
    user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    """
    权限依赖 —— 依赖可以嵌套！
    先执行 get_current_user，再检查是否是 admin
    """
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


# 需要登录的路由
@app.get("/profile")
async def get_profile(
    user: CurrentUser = Depends(get_current_user),
):
    """获取当前用户信息 —— 需要认证"""
    return {"user": user.model_dump(), "message": f"你好, {user.name}!"}


# 需要管理员权限的路由
@app.get("/admin/dashboard")
async def admin_dashboard(
    user: CurrentUser = Depends(require_admin),
):
    """管理后台 —— 需要 admin 权限"""
    return {"message": f"欢迎管理员 {user.name}", "stats": {"users": 100, "orders": 50}}


# ============================================================
# 3. 数据库连接依赖 —— ≈ 连接池管理
# ============================================================

# 模拟数据库连接
class FakeDB:
    """模拟数据库连接"""
    def __init__(self):
        self.connected = True
        logger.info("数据库连接已建立")

    def query(self, sql: str) -> list:
        return [{"id": 1, "result": f"query: {sql}"}]

    def close(self):
        self.connected = False
        logger.info("数据库连接已关闭")


async def get_db():
    """
    数据库依赖 —— 使用 yield 实现自动清理
    ≈ Express 里的连接池 middleware，但保证连接释放
    
    yield 之前 = 建立连接（请求开始）
    yield 之后 = 关闭连接（请求结束，即使出错也会执行）
    """
    db = FakeDB()
    try:
        yield db
    finally:
        db.close()  # 保证连接释放，≈ finally { connection.release() }


@app.get("/db-demo")
async def db_demo(db: FakeDB = Depends(get_db)):
    """使用数据库依赖 —— 连接自动管理"""
    result = db.query("SELECT * FROM users")
    return {"result": result}


# ============================================================
# 4. 中间件 —— ≈ Express app.use()
# ============================================================

# --- CORS 中间件 ≈ cors() ---
# Express: app.use(cors({ origin: "http://localhost:3000" }))
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 自定义中间件：请求计时 ---
# Express:
# app.use((req, res, next) => {
#   const start = Date.now()
#   res.on("finish", () => {
#     console.log(`${req.method} ${req.url} - ${Date.now() - start}ms`)
#   })
#   next()
# })

@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    """请求计时中间件"""
    start = time.time()
    response = await call_next(request)
    elapsed = time.time() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"
    logger.info(f"{request.method} {request.url.path} - {elapsed*1000:.1f}ms")
    return response


# ============================================================
# 5. Depends vs Middleware 怎么选？
# ============================================================
#
# 用 Middleware 当：
#   - 需要对所有请求生效（日志、CORS、计时）
#   - 需要修改 response（添加 header）
#   - ≈ Express app.use()
#
# 用 Depends 当：
#   - 只对部分路由生效（认证、权限）
#   - 需要返回数据给路由函数（当前用户、数据库连接）
#   - 需要可测试、可替换（单元测试时 mock）
#   - ≈ Express 路由级 middleware + 参数注入
#
# FastAPI 的 Depends 比 Express middleware 更强大，因为：
# 1. 类型安全 —— 依赖的返回值有类型提示
# 2. 可嵌套 —— require_admin 依赖 get_current_user
# 3. 自动清理 —— yield 依赖保证资源释放
# 4. 可测试 —— 测试时可以 override 依赖


print("\n✅ Day 2 - Part 3 完成！依赖注入和中间件搞定")
print("运行: uv run uvicorn 03_dependency_injection:app --reload")
print("测试认证: curl -H 'Authorization: Bearer token_alice' http://127.0.0.1:8000/profile")
