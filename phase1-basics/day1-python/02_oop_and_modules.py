"""
Day 1: Python OOP + 模块系统 —— 对照 TypeScript

你写 TS 的 class 和 import/export，Python 几乎一样。
"""

# ============================================================
# 1. 类 —— 对照 TypeScript class
# ============================================================

# TS:
# class User {
#   constructor(public name: string, private age: number) {}
#   greet(): string { return `Hi, I'm ${this.name}` }
# }

class User:
    """用户类"""

    # 类变量 ≈ static 属性
    species: str = "human"

    def __init__(self, name: str, age: int):
        """构造函数 ≈ constructor"""
        self.name = name          # 公开属性
        self._age = age           # 约定私有（下划线前缀，不是真私有）

    def greet(self) -> str:
        """实例方法（第一个参数必须是 self ≈ this）"""
        return f"Hi, I'm {self.name}"

    @property
    def age(self) -> int:
        """getter ≈ get age() { return this._age }"""
        return self._age

    @age.setter
    def age(self, value: int):
        """setter ≈ set age(value) { this._age = value }"""
        if value < 0:
            raise ValueError("年龄不能为负数")
        self._age = value

    @staticmethod
    def create_anonymous() -> "User":
        """静态方法 ≈ static createAnonymous()"""
        return User("Anonymous", 0)

    @classmethod
    def from_dict(cls, data: dict) -> "User":
        """类方法（可以被子类继承时正确创建子类实例）"""
        return cls(data["name"], data["age"])

    def __str__(self) -> str:
        """≈ toString()"""
        return f"User({self.name}, {self._age})"

    def __repr__(self) -> str:
        """调试用的字符串表示"""
        return f"User(name='{self.name}', age={self._age})"


# 使用
alice = User("Alice", 30)
print(alice.greet())
print(f"年龄: {alice.age}")     # 通过 @property 访问
alice.age = 31                   # 通过 setter 设置
print(f"User 对象: {alice}")     # 触发 __str__

anon = User.create_anonymous()   # 静态方法
bob = User.from_dict({"name": "Bob", "age": 25})  # 类方法


# ============================================================
# 2. 继承 —— 和 TS 几乎一样
# ============================================================

# TS:
# class Admin extends User {
#   constructor(name: string, age: number, public role: string) {
#     super(name, age)
#   }
# }

class Admin(User):
    """管理员，继承自 User"""

    def __init__(self, name: str, age: int, role: str = "admin"):
        super().__init__(name, age)   # ≈ super(name, age)
        self.role = role

    def greet(self) -> str:
        """方法重写"""
        return f"Hi, I'm {self.name} ({self.role})"


admin = Admin("Charlie", 35, "superadmin")
print(admin.greet())
print(isinstance(admin, User))   # True，≈ instanceof


# ============================================================
# 3. 抽象类 + 接口 —— Python 用 ABC 模块
# ============================================================

from abc import ABC, abstractmethod

# TS:
# interface Shape {
#   area(): number
#   perimeter(): number
# }

class Shape(ABC):
    """抽象类 ≈ TS interface / abstract class"""

    @abstractmethod
    def area(self) -> float:
        pass

    @abstractmethod
    def perimeter(self) -> float:
        pass


class Circle(Shape):
    def __init__(self, radius: float):
        self.radius = radius

    def area(self) -> float:
        import math
        return math.pi * self.radius ** 2

    def perimeter(self) -> float:
        import math
        return 2 * math.pi * self.radius


circle = Circle(5)
print(f"圆面积: {circle.area():.2f}")
print(f"圆周长: {circle.perimeter():.2f}")


# ============================================================
# 4. 数据类 —— ≈ TS interface + 自动生成构造函数
# ============================================================

from dataclasses import dataclass, field

# TS:
# interface Product {
#   name: string
#   price: number
#   tags: string[]
# }

@dataclass
class Product:
    """数据类：自动生成 __init__, __repr__, __eq__ 等"""
    name: str
    price: float
    tags: list[str] = field(default_factory=list)  # 可变默认值要用 field

    @property
    def display_price(self) -> str:
        return f"¥{self.price:.2f}"


p1 = Product("iPhone", 7999.0, ["电子", "手机"])
p2 = Product("iPhone", 7999.0, ["电子", "手机"])
print(p1)
print(f"价格: {p1.display_price}")
print(f"p1 == p2: {p1 == p2}")  # True！dataclass 自动实现 __eq__


# ============================================================
# 5. 模块系统 —— import ≈ import/export
# ============================================================

# JS/TS:
#   import { readFile } from 'fs'
#   import path from 'path'
#   import * as utils from './utils'

# Python:
import os                           # ≈ import os from 'os'（整个模块）
from os.path import join, exists    # ≈ import { join, exists } from 'path'
from datetime import datetime as dt # ≈ import { DateTime as dt } from 'luxon'

# Python 没有 export，文件里所有顶层定义默认都可以被 import
# 约定：以 _ 开头的表示"私有"，不建议外部 import

print(f"当前目录: {os.getcwd()}")
print(f"当前时间: {dt.now()}")


# ============================================================
# 6. 类型提示进阶 —— 对照 TypeScript 类型系统
# ============================================================

from typing import Optional, Union, TypeVar, Generic

# TS: string | number
value: Union[str, int] = "hello"    # Python 3.10+ 也可以写 str | int

# TS: string | null | undefined
maybe_name: Optional[str] = None    # ≈ string | null

# TS: type Callback = (data: string) => void
from typing import Callable
Callback = Callable[[str], None]    # 参数类型列表, 返回类型

# TS: interface ApiResponse<T> { data: T; error?: string }
T = TypeVar("T")

@dataclass
class ApiResponse(Generic[T]):
    data: T
    error: Optional[str] = None


response: ApiResponse[list[str]] = ApiResponse(data=["a", "b"])
print(f"API 响应: {response}")


# ============================================================
# 7. 常用内置函数 —— 你在 JS 里用 lodash 的那些
# ============================================================

numbers = [3, 1, 4, 1, 5, 9, 2, 6]

# map → 用列表推导或 map()
doubled = list(map(lambda x: x * 2, numbers))  # 但推荐用列表推导
doubled = [x * 2 for x in numbers]

# filter
big = list(filter(lambda x: x > 4, numbers))
big = [x for x in numbers if x > 4]

# reduce
from functools import reduce
total = reduce(lambda acc, x: acc + x, numbers, 0)

# sort（原地排序 vs 返回新列表）
sorted_nums = sorted(numbers)           # 返回新列表 ≈ [...arr].sort()
numbers.sort()                           # 原地排序 ≈ arr.sort()

# zip ≈ lodash.zip
names = ["Alice", "Bob", "Charlie"]
ages = [30, 25, 35]
pairs = list(zip(names, ages))           # [("Alice", 30), ("Bob", 25), ...]
# 常用于并行遍历
for name, age in zip(names, ages):
    print(f"{name}: {age}")

# any / all ≈ some / every
has_big = any(x > 8 for x in numbers)   # ≈ arr.some(x => x > 8)
all_positive = all(x > 0 for x in numbers)  # ≈ arr.every(x => x > 0)

# enumerate ≈ forEach with index
for i, num in enumerate(numbers):
    pass  # i 是索引，num 是值


print("\n✅ Day 1 - Part 2 完成！OOP 和模块系统搞定")
