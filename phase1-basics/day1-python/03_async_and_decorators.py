"""
Day 1: 异步编程 + 装饰器 —— 前端工程师最关心的两个话题

async/await 你已经很熟了，Python 的几乎一样。
装饰器 ≈ 高阶函数，你在 React HOC 或 TS 装饰器里见过类似的。
"""

import asyncio
import time
from functools import wraps
from typing import Callable, Any


# ============================================================
# 1. 异步编程 —— async/await 几乎一模一样
# ============================================================

# JS:
# async function fetchUser(id) {
#   const response = await fetch(`/api/users/${id}`)
#   return response.json()
# }

async def fetch_user(user_id: int) -> dict:
    """模拟异步请求"""
    print(f"开始获取用户 {user_id}...")
    await asyncio.sleep(1)  # ≈ await new Promise(resolve => setTimeout(resolve, 1000))
    return {"id": user_id, "name": f"User_{user_id}"}


# JS: Promise.all([fetchUser(1), fetchUser(2)])
async def fetch_multiple_users():
    """并发请求 ≈ Promise.all"""
    tasks = [fetch_user(1), fetch_user(2), fetch_user(3)]
    results = await asyncio.gather(*tasks)  # ≈ Promise.all(tasks)
    for user in results:
        print(f"  获取到: {user}")
    return results


# JS: Promise.race([...])
async def fetch_with_timeout():
    """超时控制 ≈ Promise.race"""
    try:
        result = await asyncio.wait_for(fetch_user(99), timeout=0.5)
        print(f"成功: {result}")
    except asyncio.TimeoutError:
        print("超时了！")


async def async_demo():
    print("=== 并发请求 ===")
    await fetch_multiple_users()

    print("\n=== 超时控制 ===")
    await fetch_with_timeout()


# ============================================================
# 2. 装饰器 —— ≈ 高阶函数 / TS Decorator
# ============================================================

# 装饰器本质就是一个接收函数、返回函数的高阶函数
# JS 等价写法:
# function timer(fn) {
#   return function(...args) {
#     const start = Date.now()
#     const result = fn(...args)
#     console.log(`耗时: ${Date.now() - start}ms`)
#     return result
#   }
# }

def timer(func: Callable) -> Callable:
    """计时装饰器"""
    @wraps(func)  # 保留原函数的名字和文档
    def wrapper(*args, **kwargs) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"⏱ {func.__name__} 耗时: {elapsed:.4f}s")
        return result
    return wrapper


@timer  # ≈ slow_function = timer(slow_function)
def slow_function():
    """一个慢函数"""
    time.sleep(0.5)
    return "done"


# --- 带参数的装饰器 ---
# 就是再包一层函数

def retry(max_attempts: int = 3, delay: float = 0.1):
    """重试装饰器（带参数）"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"  第 {attempt} 次失败: {e}")
                    if attempt == max_attempts:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator


call_count = 0

@retry(max_attempts=3, delay=0.1)
def unreliable_api():
    """模拟不稳定的 API"""
    global call_count
    call_count += 1
    if call_count < 3:
        raise ConnectionError("网络错误")
    return "成功！"


# --- 异步装饰器 ---
def async_timer(func: Callable) -> Callable:
    """异步函数的计时装饰器"""
    @wraps(func)
    async def wrapper(*args, **kwargs) -> Any:
        start = time.time()
        result = await func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"⏱ {func.__name__} 耗时: {elapsed:.4f}s")
        return result
    return wrapper


@async_timer
async def fetch_data():
    await asyncio.sleep(0.3)
    return {"data": "hello"}


# ============================================================
# 3. 上下文管理器 —— ≈ try/finally 的优雅写法
# ============================================================

# JS 没有直接对应，但类似于：
# const file = openFile()
# try { ... } finally { file.close() }

# Python 用 with 语句：
def file_demo():
    """文件操作示例"""
    # 写文件
    with open("test_output.txt", "w") as f:
        f.write("Hello from Python!\n")
        f.write("自动关闭，不用手动 close()\n")

    # 读文件
    with open("test_output.txt", "r") as f:
        content = f.read()
        print(f"文件内容:\n{content}")

    # 清理
    import os
    os.remove("test_output.txt")


# 自定义上下文管理器
from contextlib import contextmanager

@contextmanager
def timer_context(label: str):
    """用装饰器方式创建上下文管理器"""
    start = time.time()
    yield  # yield 之前 = __enter__, 之后 = __exit__
    elapsed = time.time() - start
    print(f"⏱ {label}: {elapsed:.4f}s")


# ============================================================
# 4. 生成器 —— ≈ JS Generator（function*）
# ============================================================

# JS:
# function* range(start, end) {
#   for (let i = start; i < end; i++) yield i
# }

def fibonacci(n: int):
    """斐波那契生成器"""
    a, b = 0, 1
    for _ in range(n):
        yield a          # ≈ JS 的 yield
        a, b = b, a + b

# 使用
fib_list = list(fibonacci(10))
print(f"斐波那契: {fib_list}")

# 生成器表达式 ≈ 惰性求值的列表推导
# 处理大数据时不会一次性加载到内存
big_sum = sum(x ** 2 for x in range(1000000))  # 不会创建百万元素的列表


# ============================================================
# 运行所有示例
# ============================================================

def main():
    print("=" * 50)
    print("1. 装饰器示例")
    print("=" * 50)
    slow_function()

    print("\n2. 重试装饰器")
    print("-" * 30)
    result = unreliable_api()
    print(f"最终结果: {result}")

    print("\n3. 文件操作")
    print("-" * 30)
    file_demo()

    print("\n4. 上下文管理器")
    print("-" * 30)
    with timer_context("模拟耗时操作"):
        time.sleep(0.2)

    print("\n5. 生成器")
    print("-" * 30)
    print(f"斐波那契前10项: {fib_list}")

    print("\n6. 异步编程")
    print("-" * 30)
    asyncio.run(async_demo())

    print("\n7. 异步装饰器")
    print("-" * 30)
    asyncio.run(fetch_data())

    print("\n✅ Day 1 - Part 3 完成！异步和装饰器搞定")


if __name__ == "__main__":
    main()
