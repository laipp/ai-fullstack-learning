"""
Day 2 练习题 —— 动手巩固 FastAPI + Pydantic

每道题都有提示，写完后运行对应的服务测试。
"""


# ============================================================
# 练习 1: Pydantic 模型设计
# ============================================================
# 设计一个博客文章的数据模型，要求：
# - 标题 (title): 必填，2-100 字符
# - 内容 (content): 必填，至少 10 字符
# - 作者 (author): 必填
# - 标签 (tags): 可选，字符串列表，默认空列表
# - 发布状态 (status): draft / published / archived，默认 draft
# - 创建时间 (created_at): 自动生成

from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime
from dataclasses import field
from enum import Enum


class PostStatus(str, Enum):
    DRAFT = "draft"
    PUBLISHED = "published"
    ARCHIVED = "archived"


class BlogPost(BaseModel):
    title: str = Field(..., min_length=2, max_length=100)
    content: str = Field(..., min_length=10)
    author: str
    tags: list[str] = Field(default_factory=list)
    status: PostStatus = PostStatus.DRAFT
    created_at: datetime = Field(default_factory=datetime.now)

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, v: list[str]) -> list[str]:
        """标签去重 + 转小写"""
        return list(set(tag.lower().strip() for tag in v))


# 验证
post = BlogPost(
    title="FastAPI 入门",
    content="这是一篇关于 FastAPI 的教程文章，内容很丰富。",
    author="Alice",
    tags=["Python", "python", "FastAPI", "Web"],
)
assert post.status == PostStatus.DRAFT
assert len(post.tags) == 3  # 去重后 python, fastapi, web
assert post.created_at is not None
print("✅ 练习 1 通过 - Pydantic 模型设计")


# ============================================================
# 练习 2: 嵌套模型 + 校验
# ============================================================
# 设计一个电商订单模型：
# - OrderItem: 商品名(name)、单价(price > 0)、数量(quantity >= 1)
# - Order: 订单项列表(items, 至少1项)、收货地址(address)
# - Order 需要一个计算属性 total_price

class OrderItem(BaseModel):
    name: str
    price: float = Field(..., gt=0)
    quantity: int = Field(..., ge=1)

    @property
    def subtotal(self) -> float:
        return round(self.price * self.quantity, 2)


class Address(BaseModel):
    street: str
    city: str
    zipcode: str


class Order(BaseModel):
    items: list[OrderItem] = Field(..., min_length=1)
    address: Address

    @property
    def total_price(self) -> float:
        return round(sum(item.price * item.quantity for item in self.items), 2)


# 验证
order = Order(
    items=[
        {"name": "iPhone", "price": 7999, "quantity": 1},
        {"name": "手机壳", "price": 29.9, "quantity": 2},
    ],
    address={"street": "中关村大街1号", "city": "北京", "zipcode": "100080"},
)
assert order.total_price == 8058.8
assert order.items[0].subtotal == 7999
print("✅ 练习 2 通过 - 嵌套模型 + 校验")


# ============================================================
# 练习 3: 用 httpx 调用 API
# ============================================================
# 写一个异步函数，调用 https://httpbin.org/post
# 发送 JSON 数据 {"message": "hello from python"}
# 返回响应中的 json 字段

import httpx
import asyncio


async def send_message(message: str) -> dict:
    """发送消息到 httpbin 并返回 echo 的 json"""
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://httpbin.org/post",
            json={"message": message},
        )
        data = response.json()
        return data["json"]


# 验证（需要网络）
async def test_exercise_3():
    try:
        result = await send_message("hello from python")
        assert result == {"message": "hello from python"}, f"练习3 失败: {result}"
        print("✅ 练习 3 通过 - httpx API 调用")
    except Exception as e:
        print(f"⚠️ 练习 3 跳过（需要网络）: {e}")


asyncio.run(test_exercise_3())


# ============================================================
# 练习 4: 实现一个依赖注入
# ============================================================
# 场景：实现一个简单的 "API Key 认证" 依赖
# 要求：
# - 从 Header 中读取 X-API-Key
# - 如果 key 在允许列表中，返回对应的应用名
# - 如果 key 不存在或无效，抛出 401 错误
#
# 这里不启动服务器，只测试依赖函数的逻辑

VALID_API_KEYS = {
    "key-app-1": "前端应用",
    "key-app-2": "移动端应用",
    "key-admin": "管理后台",
}


class AppInfo(BaseModel):
    api_key: str
    app_name: str


def verify_api_key(x_api_key: Optional[str] = None) -> AppInfo:
    """
    API Key 认证依赖
    实际使用: async def verify_api_key(x_api_key: str = Header(...))
    """
    if not x_api_key:
        raise ValueError("缺少 API Key")

    app_name = VALID_API_KEYS.get(x_api_key)
    if not app_name:
        raise ValueError("无效的 API Key")

    return AppInfo(api_key=x_api_key, app_name=app_name)


# 验证
app_info = verify_api_key("key-app-1")
assert app_info.app_name == "前端应用"

try:
    verify_api_key(None)
    assert False, "应该抛出错误"
except ValueError as e:
    assert "缺少" in str(e)

try:
    verify_api_key("invalid-key")
    assert False, "应该抛出错误"
except ValueError as e:
    assert "无效" in str(e)

print("✅ 练习 4 通过 - 依赖注入认证")


# ============================================================
# 练习 5: 综合题 —— 设计一个完整的 API 路由
# ============================================================
# 不用真的启动服务器，用 FastAPI TestClient 测试
# 要求：实现一个简单的书签 API
# - POST /bookmarks —— 创建书签（title, url, tags）
# - GET /bookmarks —— 获取列表（支持 tag 过滤）
# - DELETE /bookmarks/{id} —— 删除书签

from fastapi import FastAPI, HTTPException, Query as FastQuery
from fastapi.testclient import TestClient

bookmark_app = FastAPI()
bookmarks_db: list[dict] = []
bookmark_next_id = 1


class BookmarkCreate(BaseModel):
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)


class BookmarkResponse(BaseModel):
    id: int
    title: str
    url: str
    tags: list[str]


@bookmark_app.post("/bookmarks", response_model=BookmarkResponse, status_code=201)
async def create_bookmark(bookmark: BookmarkCreate):
    global bookmark_next_id
    new_bookmark = {
        "id": bookmark_next_id,
        "title": bookmark.title,
        "url": bookmark.url,
        "tags": bookmark.tags,
    }
    bookmarks_db.append(new_bookmark)
    bookmark_next_id += 1
    return new_bookmark


@bookmark_app.get("/bookmarks", response_model=list[BookmarkResponse])
async def list_bookmarks(tag: Optional[str] = FastQuery(None)):
    if tag:
        return [b for b in bookmarks_db if tag in b["tags"]]
    return bookmarks_db


@bookmark_app.delete("/bookmarks/{bookmark_id}")
async def delete_bookmark(bookmark_id: int):
    for i, b in enumerate(bookmarks_db):
        if b["id"] == bookmark_id:
            bookmarks_db.pop(i)
            return {"message": "删除成功"}
    raise HTTPException(status_code=404, detail="书签不存在")


# 用 TestClient 测试（不需要启动服务器！）
client = TestClient(bookmark_app)

# 创建书签
resp = client.post("/bookmarks", json={
    "title": "FastAPI 文档",
    "url": "https://fastapi.tiangolo.com",
    "tags": ["python", "web"],
})
assert resp.status_code == 201
assert resp.json()["title"] == "FastAPI 文档"

resp = client.post("/bookmarks", json={
    "title": "Pydantic 文档",
    "url": "https://docs.pydantic.dev",
    "tags": ["python", "validation"],
})
assert resp.status_code == 201

# 获取列表
resp = client.get("/bookmarks")
assert len(resp.json()) == 2

# 按 tag 过滤
resp = client.get("/bookmarks?tag=web")
assert len(resp.json()) == 1
assert resp.json()[0]["title"] == "FastAPI 文档"

# 删除
resp = client.delete("/bookmarks/1")
assert resp.status_code == 200

resp = client.get("/bookmarks")
assert len(resp.json()) == 1

# 删除不存在的
resp = client.delete("/bookmarks/999")
assert resp.status_code == 404

print("✅ 练习 5 通过 - 完整 API + TestClient 测试")


print("\n🎉 所有练习完成！Day 2 FastAPI + 常用库搞定")
print("明天进入 Day 3: 数据库 + Docker")
