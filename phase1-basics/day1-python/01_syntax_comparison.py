"""
Day 1: Python 语法速通 —— 对照 JavaScript/TypeScript

作为前端工程师，你已经会了 90% 的编程概念，
Python 只是换了一层皮。这个文件帮你快速建立映射关系。

运行方式: python 01_syntax_comparison.py
"""

# ============================================================
# 1. 变量与类型 —— JS: let/const  →  Python: 直接赋值
# ============================================================

# JS:  const name = "Alice"
# TS:  const name: string = "Alice"
# Py:
name: str = "Alice"          # 类型提示（可选，类似 TS）
age: int = 30
is_active: bool = True       # 注意：True/False 首字母大写
salary: float = 15000.50

# Python 没有 const，约定用全大写表示常量
MAX_RETRY = 3

print(f"姓名: {name}, 年龄: {age}")  # f-string ≈ JS 模板字符串 `${}`


# ============================================================
# 2. 数据结构 —— 对照 JS 的 Array / Object / Map / Set
# ============================================================

# --- List ≈ Array ---
# JS:  const fruits = ["apple", "banana", "cherry"]
fruits: list[str] = ["apple", "banana", "cherry"]
fruits.append("date")        # ≈ push()
fruits.pop()                 # ≈ pop()
first = fruits[0]            # 一样
last = fruits[-1]            # Python 特有：负索引，-1 = 最后一个
sliced = fruits[1:3]         # ≈ slice(1, 3)

# --- Dict ≈ Object / Map ---
# JS:  const user = { name: "Alice", age: 30 }
user: dict[str, any] = {"name": "Alice", "age": 30}
user["email"] = "alice@example.com"   # 添加属性
user_name = user.get("name", "默认值")  # 安全取值，≈ user.name ?? "默认值"

# --- Tuple ≈ 不可变数组（JS 没有直接对应）---
point: tuple[int, int] = (10, 20)
x, y = point                # 解构赋值，≈ const [x, y] = point

# --- Set ≈ Set ---
# JS:  const tags = new Set(["python", "ai"])
tags: set[str] = {"python", "ai", "python"}  # 自动去重
tags.add("ml")
print(f"标签: {tags}")


# ============================================================
# 3. 函数 —— 几乎一样，语法略不同
# ============================================================

# JS:  function greet(name: string, greeting: string = "Hello"): string {
#        return `${greeting}, ${name}!`
#      }
def greet(name: str, greeting: str = "Hello") -> str:
    """问候函数（这是 docstring，≈ JSDoc）"""
    return f"{greeting}, {name}!"

print(greet("Bob"))
print(greet("Bob", greeting="你好"))  # 关键字参数，JS 没有


# --- 箭头函数 → lambda ---
# JS:  const double = (x) => x * 2
double = lambda x: x * 2     # lambda 只能写一行表达式
print(f"double(5) = {double(5)}")


# --- *args / **kwargs ≈ ...rest / 解构 ---
# JS:  function sum(...nums) { return nums.reduce((a, b) => a + b, 0) }
def total(*nums: int) -> int:
    """*args 收集位置参数为 tuple"""
    return sum(nums)

def create_user(**kwargs) -> dict:
    """**kwargs 收集关键字参数为 dict，≈ function f({...options})"""
    return kwargs

print(total(1, 2, 3, 4))
print(create_user(name="Alice", age=30, role="engineer"))


# ============================================================
# 4. 列表推导式 —— Python 的杀手级特性（JS 没有直接对应）
# ============================================================

# JS:  const squares = [1,2,3,4,5].map(x => x ** 2)
squares = [x ** 2 for x in range(1, 6)]
print(f"平方: {squares}")

# JS:  const evens = [1,2,3,4,5].filter(x => x % 2 === 0)
evens = [x for x in range(1, 6) if x % 2 == 0]
print(f"偶数: {evens}")

# JS:  arr.map(x => x * 2).filter(x => x > 4)
result = [x * 2 for x in range(1, 6) if x * 2 > 4]
print(f"map+filter: {result}")

# 字典推导式
# JS:  Object.fromEntries(arr.map(x => [x, x**2]))
square_dict = {x: x ** 2 for x in range(1, 6)}
print(f"字典推导: {square_dict}")


# ============================================================
# 5. 控制流 —— 几乎一样
# ============================================================

# if/elif/else （JS: else if → Python: elif）
score = 85
if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
else:
    grade = "C"

# 三元表达式
# JS:  const status = age >= 18 ? "adult" : "minor"
status = "adult" if age >= 18 else "minor"

# for 循环
# JS:  for (const fruit of fruits) { ... }
for fruit in fruits:
    print(fruit)

# JS:  fruits.forEach((fruit, index) => ...)
for index, fruit in enumerate(fruits):
    print(f"{index}: {fruit}")

# while 一样
count = 0
while count < 3:
    count += 1     # 注意：Python 没有 count++


# ============================================================
# 6. 错误处理 —— try/except ≈ try/catch
# ============================================================

# JS:  try { ... } catch (error) { ... } finally { ... }
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"捕获错误: {e}")
except Exception as e:
    print(f"其他错误: {e}")
finally:
    print("finally 一样会执行")

# 抛出异常
# JS:  throw new Error("something wrong")
# Py:  raise ValueError("something wrong")


# ============================================================
# 7. 字符串操作 —— 大同小异
# ============================================================

text = "Hello, World!"
print(text.upper())           # ≈ toUpperCase()
print(text.lower())           # ≈ toLowerCase()
print(text.split(", "))       # ≈ split(", ")
print(", ".join(["a", "b"])) # ≈ ["a", "b"].join(", ")  注意：调用者反了
print(text.replace("World", "Python"))  # ≈ replace()
print(text.startswith("Hello"))         # ≈ startsWith()
print(f"长度: {len(text)}")             # ≈ .length（Python 用函数）

# 多行字符串
# JS:  `line1
#       line2`
multi = """
第一行
第二行
第三行
"""


print("\n✅ Day 1 - Part 1 完成！运行 python 01_syntax_comparison.py 看看效果")
