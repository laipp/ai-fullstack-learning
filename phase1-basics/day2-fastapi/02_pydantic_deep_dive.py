"""
Day 2: Pydantic 深入 —— Python 世界的 Zod / io-ts

Pydantic 是 FastAPI 的核心依赖，负责数据校验和序列化。
你用过 Zod 或 TypeScript interface，Pydantic 就是 Python 版本，但更强大。

运行方式: python 02_pydantic_deep_dive.py
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic import EmailStr, HttpUrl
from typing import Optional, Literal
from datetime import datetime, date
from enum import Enum


# ============================================================
# 1. 基础模型 —— ≈ Zod object + TS interface
# ============================================================

# TS + Zod:
# const UserSchema = z.object({
#   name: z.string(),
#   email: z.string().email(),
#   age: z.number().int().min(0),
#   role: z.enum(["admin", "user", "guest"]),
# })
# type User = z.infer<typeof UserSchema>

class Role(str, Enum):
    """枚举 ≈ TS enum"""
    ADMIN = "admin"
    USER = "user"
    GUEST = "guest"


class User(BaseModel):
    """用户模型 —— 声明即校验"""
    name: str = Field(..., min_length=2, max_length=50)
    email: str = Field(..., description="邮箱")
    age: int = Field(..., ge=0, le=150)
    role: Role = Role.USER
    tags: list[str] = Field(default_factory=list)

# 正常使用
user = User(name="Alice", email="alice@example.com", age=30)
print(f"用户: {user}")
print(f"JSON: {user.model_dump_json()}")

# 类型自动转换（和 Zod 的 coerce 类似）
user2 = User(name="Bob", email="bob@test.com", age="25", role="admin")
print(f"age 类型: {type(user2.age)}")  # int，自动从 "25" 转换

# 校验失败会抛出 ValidationError
try:
    bad_user = User(name="A", email="not-email", age=-1)
except Exception as e:
    print(f"\n校验失败:\n{e}")


# ============================================================
# 2. 嵌套模型 —— ≈ 嵌套的 Zod schema
# ============================================================

# TS:
# interface Address {
#   street: string
#   city: string
#   country: string
# }
# interface UserProfile {
#   user: User
#   address: Address
#   social_links: Record<string, string>
# }

class Address(BaseModel):
    street: str
    city: str
    country: str = "中国"


class UserProfile(BaseModel):
    user: User
    address: Address
    social_links: dict[str, str] = Field(default_factory=dict)


profile = UserProfile(
    user={"name": "Alice", "email": "a@b.com", "age": 30},  # 可以直接传 dict！
    address={"street": "中关村大街1号", "city": "北京"},
    social_links={"github": "https://github.com/alice"},
)
print(f"\n嵌套模型: {profile.model_dump_json(indent=2)}")


# ============================================================
# 3. 自定义校验器 —— ≈ Zod .refine() / .transform()
# ============================================================

class CreateOrderRequest(BaseModel):
    """订单请求 —— 带自定义校验"""
    product_name: str
    quantity: int = Field(..., ge=1)
    unit_price: float = Field(..., gt=0)
    discount: float = Field(0, ge=0, le=1)  # 0-1 之间的折扣

    # ≈ Zod .transform()
    @field_validator("product_name")
    @classmethod
    def normalize_product_name(cls, v: str) -> str:
        """字段级校验器 —— 自动去空格、首字母大写"""
        return v.strip().title()

    # ≈ Zod .refine() 跨字段校验
    @model_validator(mode="after")
    def check_total_price(self):
        """模型级校验器 —— 校验整个模型"""
        total = self.quantity * self.unit_price * (1 - self.discount)
        if total < 0.01:
            raise ValueError("订单总价不能低于 0.01")
        return self

    @property
    def total_price(self) -> float:
        """计算属性"""
        return round(self.quantity * self.unit_price * (1 - self.discount), 2)


order = CreateOrderRequest(
    product_name="  iphone 16 pro  ",
    quantity=2,
    unit_price=7999.0,
    discount=0.1,
)
print(f"\n订单: {order}")
print(f"商品名（已规范化）: {order.product_name}")
print(f"总价: {order.total_price}")


# ============================================================
# 4. 模型继承 + 多态 —— ≈ TS discriminated union
# ============================================================

# TS:
# type Notification =
#   | { type: "email"; subject: string; body: string }
#   | { type: "sms"; phone: string; message: string }
#   | { type: "push"; title: string; data: Record<string, any> }

class BaseNotification(BaseModel):
    """通知基类"""
    recipient_id: int
    created_at: datetime = Field(default_factory=datetime.now)


class EmailNotification(BaseNotification):
    type: Literal["email"] = "email"
    subject: str
    body: str


class SmsNotification(BaseNotification):
    type: Literal["sms"] = "sms"
    phone: str
    message: str = Field(..., max_length=160)


class PushNotification(BaseNotification):
    type: Literal["push"] = "push"
    title: str
    data: dict = Field(default_factory=dict)


# 使用 discriminated union
from typing import Union, Annotated

Notification = Annotated[
    Union[EmailNotification, SmsNotification, PushNotification],
    Field(discriminator="type"),
]


class NotificationBatch(BaseModel):
    """批量通知 —— 自动根据 type 字段选择正确的模型"""
    notifications: list[Notification]


batch = NotificationBatch(notifications=[
    {"type": "email", "recipient_id": 1, "subject": "Hi", "body": "Hello!"},
    {"type": "sms", "recipient_id": 2, "phone": "13800138000", "message": "验证码: 1234"},
    {"type": "push", "recipient_id": 3, "title": "新消息", "data": {"count": 5}},
])

for n in batch.notifications:
    print(f"\n通知类型: {type(n).__name__}")
    print(f"  数据: {n.model_dump()}")


# ============================================================
# 5. 序列化控制 —— 控制输出格式
# ============================================================

class UserDB(BaseModel):
    """数据库模型 —— 包含敏感字段"""
    id: int
    name: str
    email: str
    password_hash: str  # 不应该返回给前端
    is_active: bool = True
    created_at: datetime = Field(default_factory=datetime.now)


class UserPublic(BaseModel):
    """公开模型 —— 只暴露安全字段（≈ TS Pick<User, 'id' | 'name' | 'email'>）"""
    id: int
    name: str
    email: str
    is_active: bool


db_user = UserDB(
    id=1,
    name="Alice",
    email="alice@example.com",
    password_hash="$2b$12$xxxxx",
)

# 方式1: 用 model_dump 选择字段
safe_data = db_user.model_dump(include={"id", "name", "email", "is_active"})
print(f"\n安全数据 (include): {safe_data}")

# 方式2: 用 model_dump 排除字段
safe_data2 = db_user.model_dump(exclude={"password_hash"})
print(f"安全数据 (exclude): {safe_data2}")

# 方式3: 用另一个模型转换（推荐，在 FastAPI 里用 response_model）
public_user = UserPublic.model_validate(db_user.model_dump())
print(f"安全数据 (model): {public_user}")


# ============================================================
# 6. 实用技巧
# ============================================================

# --- 从 JSON 字符串解析 ---
import json

json_str = '{"name": "Charlie", "email": "c@d.com", "age": 28}'
user_from_json = User.model_validate_json(json_str)
print(f"\n从 JSON 解析: {user_from_json}")

# --- 从 dict 创建 ---
user_from_dict = User.model_validate({"name": "Diana", "email": "d@e.com", "age": 25})
print(f"从 dict 创建: {user_from_dict}")

# --- 导出为 JSON Schema（可以给前端用）---
schema = User.model_json_schema()
print(f"\nJSON Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False)}")


print("\n✅ Day 2 - Part 2 完成！Pydantic 数据校验搞定")
