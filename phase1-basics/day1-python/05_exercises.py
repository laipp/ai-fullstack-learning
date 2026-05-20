"""
Day 1 练习题 —— 用 Python 实现你在 JS 里常做的事

每道题都有 JS 版本参考，你来写 Python 版本。
写完后运行 python 05_exercises.py 验证。
"""


# ============================================================
# 练习 1: 数组操作
# ============================================================
# JS 版本:
# const users = [
#   { name: "Alice", age: 30, role: "admin" },
#   { name: "Bob", age: 25, role: "user" },
#   { name: "Charlie", age: 35, role: "admin" },
#   { name: "Diana", age: 28, role: "user" },
# ]
# const adminNames = users
#   .filter(u => u.role === "admin")
#   .map(u => u.name)
#   .sort()

# TODO: 用 Python 实现
users = [
    {"name": "Alice", "age": 30, "role": "admin"},
    {"name": "Bob", "age": 25, "role": "user"},
    {"name": "Charlie", "age": 35, "role": "admin"},
    {"name": "Diana", "age": 28, "role": "user"},
]

admin_names = sorted([u["name"] for u in users if u["role"] == "admin"])

# 验证
assert admin_names == ["Alice", "Charlie"], f"练习1 失败: {admin_names}"
print("✅ 练习 1 通过")


# ============================================================
# 练习 2: 对象/字典操作
# ============================================================
# JS 版本:
# const grouped = users.reduce((acc, user) => {
#   const key = user.role
#   acc[key] = acc[key] || []
#   acc[key].push(user.name)
#   return acc
# }, {})
# // { admin: ["Alice", "Charlie"], user: ["Bob", "Diana"] }

# TODO: 用 Python 实现（提示：可以用 defaultdict 或普通 dict）
from collections import defaultdict
grouped = defaultdict(list)
for u in users:
    grouped[u["role"]].append(u["name"])
grouped = dict(grouped)

# 验证
assert grouped == {"admin": ["Alice", "Charlie"], "user": ["Bob", "Diana"]}, f"练习2 失败: {grouped}"
print("✅ 练习 2 通过")


# ============================================================
# 练习 3: 写一个装饰器
# ============================================================
# 实现一个 @log_calls 装饰器，每次调用函数时打印函数名和参数
#
# 效果:
# @log_calls
# def add(a, b):
#     return a + b
# add(1, 2)
# 输出: "调用 add(args=(1, 2), kwargs={})"

from functools import wraps

def log_calls(func):
    """TODO: 实现这个装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"调用 {func.__name__}(args={args}, kwargs={kwargs})")
        return func(*args, **kwargs)
    return wrapper


@log_calls
def add(a: int, b: int) -> int:
    return a + b

result = add(1, 2)
assert result == 3, f"练习3 失败: add(1, 2) = {result}"
print("✅ 练习 3 通过")


# ============================================================
# 练习 4: 用 dataclass 定义一个 API 响应模型
# ============================================================
# TS 版本:
# interface ApiResponse<T> {
#   success: boolean
#   data: T | null
#   message: string
#   timestamp: string
# }

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Generic, TypeVar

T = TypeVar("T")

# TODO: 用 @dataclass 实现 ApiResponse
# 要求:
# - success: bool
# - data: Optional[T] (默认 None)
# - message: str (默认 "ok")
# - timestamp: str (默认当前时间的 ISO 格式字符串)
# 提示: 用 field(default_factory=...) 处理动态默认值

@dataclass
class ApiResponse(Generic[T]):
    success: bool
    data: Optional[T] = None
    message: str = "ok"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# 验证
resp = ApiResponse(success=True, data={"id": 1, "name": "test"})
assert resp.success == True
assert resp.data == {"id": 1, "name": "test"}
assert resp.message == "ok"
assert resp.timestamp is not None
print("✅ 练习 4 通过")


# ============================================================
# 练习 5: 异步并发
# ============================================================
# 模拟同时请求 3 个 API，收集结果
# JS 版本:
# async function fetchAll() {
#   const urls = ["/api/users", "/api/posts", "/api/comments"]
#   const results = await Promise.all(urls.map(url => fetch(url)))
#   return results
# }

import asyncio

async def mock_fetch(url: str) -> dict:
    """模拟 API 请求"""
    await asyncio.sleep(0.1)  # 模拟网络延迟
    return {"url": url, "status": 200}

async def fetch_all() -> list[dict]:
    """TODO: 并发请求 3 个 URL，返回所有结果"""
    urls = ["/api/users", "/api/posts", "/api/comments"]
    results = await asyncio.gather(*[mock_fetch(url) for url in urls])
    return list(results)

# 验证
results = asyncio.run(fetch_all())
assert len(results) == 3, f"练习5 失败: 期望 3 个结果，得到 {len(results)}"
assert all(r["status"] == 200 for r in results), "练习5 失败: 状态码不对"
print("✅ 练习 5 通过")


print("\n🎉 所有练习完成！你已经掌握了 Python 核心语法")
print("明天我们进入 FastAPI + 常用库")
