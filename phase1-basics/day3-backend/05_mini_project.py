"""
Day 3: 迷你项目 —— 书签管理 API（数据库版）

把今天学的 SQLAlchemy + FastAPI + Docker 概念串起来，
做一个完整的书签管理 API，数据持久化到 SQLite。

≈ 你用 Next.js + Prisma 做的第一个全栈 CRUD 的后端部分

运行方式:
  uv run uvicorn 05_mini_project:app --reload
  打开 http://127.0.0.1:8000/docs 测试

依赖: uv add fastapi sqlalchemy uvicorn
"""

from fastapi import FastAPI, HTTPException, Depends, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import create_engine, select, func, String
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    Mapped,
    mapped_column,
    sessionmaker,
)
from typing import Optional
from datetime import datetime
import json


# ============================================================
# 1. 数据库配置
# ============================================================

DATABASE_URL = "sqlite:///bookmarks.db"
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine)


# ============================================================
# 2. ORM 模型
# ============================================================

class Base(DeclarativeBase):
    pass


class BookmarkModel(Base):
    __tablename__ = "bookmarks"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    url: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    tags: Mapped[str] = mapped_column(String(500), default="[]")  # JSON 字符串存储
    is_favorite: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now, onupdate=datetime.now
    )

    def get_tags(self) -> list[str]:
        """从 JSON 字符串解析标签列表"""
        return json.loads(self.tags) if self.tags else []

    def set_tags(self, tags: list[str]):
        """将标签列表序列化为 JSON 字符串"""
        self.tags = json.dumps(tags)


Base.metadata.create_all(engine)


# ============================================================
# 3. Pydantic 模型（API 层）
# ============================================================

class BookmarkCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200, description="书签标题")
    url: str = Field(..., min_length=1, max_length=500, description="链接地址")
    description: Optional[str] = Field(None, max_length=1000, description="描述")
    tags: list[str] = Field(default_factory=list, description="标签列表")
    is_favorite: bool = Field(False, description="是否收藏")

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL 必须以 http:// 或 https:// 开头")
        return v

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, v: list[str]) -> list[str]:
        return list(set(tag.lower().strip() for tag in v if tag.strip()))

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "title": "FastAPI 文档",
                    "url": "https://fastapi.tiangolo.com",
                    "description": "FastAPI 官方文档",
                    "tags": ["python", "web", "api"],
                    "is_favorite": True,
                }
            ]
        }
    }


class BookmarkUpdate(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=200)
    url: Optional[str] = Field(None, min_length=1, max_length=500)
    description: Optional[str] = Field(None, max_length=1000)
    tags: Optional[list[str]] = None
    is_favorite: Optional[bool] = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: Optional[str]) -> Optional[str]:
        if v and not v.startswith(("http://", "https://")):
            raise ValueError("URL 必须以 http:// 或 https:// 开头")
        return v


class BookmarkResponse(BaseModel):
    id: int
    title: str
    url: str
    description: Optional[str] = None
    tags: list[str]
    is_favorite: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class BookmarkListResponse(BaseModel):
    items: list[BookmarkResponse]
    total: int
    page: int
    size: int


# ============================================================
# 4. 依赖注入
# ============================================================

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def bookmark_to_response(bookmark: BookmarkModel) -> dict:
    """ORM 模型转响应 dict（处理 tags 的 JSON 解析）"""
    return {
        "id": bookmark.id,
        "title": bookmark.title,
        "url": bookmark.url,
        "description": bookmark.description,
        "tags": bookmark.get_tags(),
        "is_favorite": bookmark.is_favorite,
        "created_at": bookmark.created_at,
        "updated_at": bookmark.updated_at,
    }


# ============================================================
# 5. API 路由
# ============================================================

app = FastAPI(
    title="Bookmark Manager API",
    description="Day 3 迷你项目 —— 书签管理 API（数据库版）",
    version="1.0.0",
)


@app.post("/bookmarks", response_model=BookmarkResponse, status_code=201)
def create_bookmark(data: BookmarkCreate, db: Session = Depends(get_db)):
    """创建书签"""
    bookmark = BookmarkModel(
        title=data.title,
        url=data.url,
        description=data.description,
        is_favorite=data.is_favorite,
    )
    bookmark.set_tags(data.tags)

    db.add(bookmark)
    db.commit()
    db.refresh(bookmark)
    return bookmark_to_response(bookmark)


@app.get("/bookmarks", response_model=BookmarkListResponse)
def list_bookmarks(
    tag: Optional[str] = Query(None, description="按标签过滤"),
    q: Optional[str] = Query(None, description="搜索标题/描述"),
    favorite: Optional[bool] = Query(None, description="只看收藏"),
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """
    获取书签列表

    支持按标签过滤、关键词搜索、收藏过滤、分页
    """
    query = select(BookmarkModel)

    if tag:
        # SQLite 中用 LIKE 搜索 JSON 字符串中的标签
        query = query.where(BookmarkModel.tags.contains(f'"{tag}"'))
    if q:
        query = query.where(
            BookmarkModel.title.contains(q)
            | BookmarkModel.description.contains(q)
        )
    if favorite is not None:
        query = query.where(BookmarkModel.is_favorite == favorite)

    # 总数
    count_query = select(func.count()).select_from(query.subquery())
    total = db.execute(count_query).scalar()

    # 排序 + 分页
    query = (
        query
        .order_by(BookmarkModel.is_favorite.desc(), BookmarkModel.created_at.desc())
        .offset((page - 1) * size)
        .limit(size)
    )

    bookmarks = db.execute(query).scalars().all()
    items = [bookmark_to_response(b) for b in bookmarks]

    return BookmarkListResponse(items=items, total=total, page=page, size=size)


@app.get("/bookmarks/{bookmark_id}", response_model=BookmarkResponse)
def get_bookmark(bookmark_id: int, db: Session = Depends(get_db)):
    """获取单个书签"""
    bookmark = db.execute(
        select(BookmarkModel).where(BookmarkModel.id == bookmark_id)
    ).scalars().first()

    if not bookmark:
        raise HTTPException(status_code=404, detail="书签不存在")
    return bookmark_to_response(bookmark)


@app.patch("/bookmarks/{bookmark_id}", response_model=BookmarkResponse)
def update_bookmark(
    bookmark_id: int,
    data: BookmarkUpdate,
    db: Session = Depends(get_db),
):
    """更新书签（部分更新）"""
    bookmark = db.execute(
        select(BookmarkModel).where(BookmarkModel.id == bookmark_id)
    ).scalars().first()

    if not bookmark:
        raise HTTPException(status_code=404, detail="书签不存在")

    update_data = data.model_dump(exclude_unset=True)

    # 特殊处理 tags（需要 JSON 序列化）
    if "tags" in update_data:
        bookmark.set_tags(update_data.pop("tags"))

    for key, value in update_data.items():
        setattr(bookmark, key, value)

    bookmark.updated_at = datetime.now()
    db.commit()
    db.refresh(bookmark)
    return bookmark_to_response(bookmark)


@app.delete("/bookmarks/{bookmark_id}")
def delete_bookmark(bookmark_id: int, db: Session = Depends(get_db)):
    """删除书签"""
    bookmark = db.execute(
        select(BookmarkModel).where(BookmarkModel.id == bookmark_id)
    ).scalars().first()

    if not bookmark:
        raise HTTPException(status_code=404, detail="书签不存在")

    db.delete(bookmark)
    db.commit()
    return {"message": "删除成功", "id": bookmark_id}


@app.post("/bookmarks/{bookmark_id}/toggle-favorite", response_model=BookmarkResponse)
def toggle_favorite(bookmark_id: int, db: Session = Depends(get_db)):
    """切换收藏状态"""
    bookmark = db.execute(
        select(BookmarkModel).where(BookmarkModel.id == bookmark_id)
    ).scalars().first()

    if not bookmark:
        raise HTTPException(status_code=404, detail="书签不存在")

    bookmark.is_favorite = not bookmark.is_favorite
    bookmark.updated_at = datetime.now()
    db.commit()
    db.refresh(bookmark)
    return bookmark_to_response(bookmark)


@app.get("/bookmarks/tags/all")
def get_all_tags(db: Session = Depends(get_db)):
    """获取所有标签及其使用次数"""
    bookmarks = db.execute(select(BookmarkModel)).scalars().all()

    tag_counts: dict[str, int] = {}
    for bookmark in bookmarks:
        for tag in bookmark.get_tags():
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    # 按使用次数降序排列
    sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
    return [{"tag": tag, "count": count} for tag, count in sorted_tags]


@app.get("/bookmarks/stats/summary")
def get_stats(db: Session = Depends(get_db)):
    """统计信息"""
    total = db.execute(select(func.count(BookmarkModel.id))).scalar()
    favorites = db.execute(
        select(func.count(BookmarkModel.id)).where(
            BookmarkModel.is_favorite == True
        )
    ).scalar()

    return {
        "total": total,
        "favorites": favorites,
        "non_favorites": total - favorites,
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "database": "connected"}


# ============================================================
# 小结：完整的 API 结构
# ============================================================
#
# POST   /bookmarks                    创建书签
# GET    /bookmarks                    获取列表（过滤 + 搜索 + 分页）
# GET    /bookmarks/{id}               获取单个
# PATCH  /bookmarks/{id}               部分更新
# DELETE /bookmarks/{id}               删除
# POST   /bookmarks/{id}/toggle-favorite  切换收藏
# GET    /bookmarks/tags/all           获取所有标签
# GET    /bookmarks/stats/summary      统计信息
# GET    /health                       健康检查
#
# 这个项目涵盖了：
# ✅ SQLAlchemy ORM 模型定义
# ✅ Pydantic 请求/响应校验
# ✅ 数据库 CRUD 操作
# ✅ 动态查询（过滤、搜索、分页）
# ✅ JSON 字段处理（tags）
# ✅ 依赖注入（数据库 session）
# ✅ 自定义校验器（URL 格式、标签去重）
