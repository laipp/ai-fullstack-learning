# Python vs JavaScript/TypeScript 速查表

随时查阅，不用死记。

## 语法对照

| 概念 | JavaScript/TypeScript | Python |
|------|----------------------|--------|
| 变量 | `const x = 1` / `let x = 1` | `x = 1` / `x: int = 1` |
| 字符串模板 | `` `Hello ${name}` `` | `f"Hello {name}"` |
| 空值 | `null` / `undefined` | `None` |
| 布尔 | `true` / `false` | `True` / `False` |
| 逻辑运算 | `&&` `\|\|` `!` | `and` `or` `not` |
| 相等判断 | `===` | `==`（Python 没有 `===`） |
| 三元 | `a ? b : c` | `b if a else c` |
| 展开 | `...arr` | `*arr`（列表）/ `**dict`（字典） |
| 解构 | `const {a, b} = obj` | `a, b = tuple` / 无字典解构 |
| 类型检查 | `typeof x === 'string'` | `isinstance(x, str)` |
| 打印 | `console.log()` | `print()` |
| 长度 | `arr.length` / `str.length` | `len(arr)` / `len(str)` |

## 数组/列表

| 操作 | JavaScript | Python |
|------|-----------|--------|
| 创建 | `[1, 2, 3]` | `[1, 2, 3]` |
| 添加 | `arr.push(4)` | `arr.append(4)` |
| 合并 | `[...a, ...b]` | `a + b` 或 `[*a, *b]` |
| 切片 | `arr.slice(1, 3)` | `arr[1:3]` |
| 查找 | `arr.find(x => x > 3)` | `next((x for x in arr if x > 3), None)` |
| 包含 | `arr.includes(3)` | `3 in arr` |
| map | `arr.map(x => x*2)` | `[x*2 for x in arr]` |
| filter | `arr.filter(x => x>2)` | `[x for x in arr if x>2]` |
| reduce | `arr.reduce((a,b)=>a+b, 0)` | `from functools import reduce` |
| forEach | `arr.forEach(fn)` | `for x in arr: fn(x)` |
| sort | `[...arr].sort()` | `sorted(arr)` |
| reverse | `[...arr].reverse()` | `arr[::-1]` |

## 对象/字典

| 操作 | JavaScript | Python |
|------|-----------|--------|
| 创建 | `{a: 1, b: 2}` | `{"a": 1, "b": 2}` |
| 访问 | `obj.a` 或 `obj["a"]` | `d["a"]` 或 `d.get("a")` |
| 键列表 | `Object.keys(obj)` | `d.keys()` 或 `list(d)` |
| 值列表 | `Object.values(obj)` | `d.values()` |
| 遍历 | `Object.entries(obj)` | `d.items()` |
| 合并 | `{...a, ...b}` | `{**a, **b}` |
| 删除 | `delete obj.a` | `del d["a"]` |

## 函数

| 概念 | JavaScript/TypeScript | Python |
|------|----------------------|--------|
| 普通函数 | `function f(x: number): number {}` | `def f(x: int) -> int:` |
| 箭头函数 | `const f = (x) => x * 2` | `f = lambda x: x * 2` |
| 默认参数 | `function f(x = 10) {}` | `def f(x=10):` |
| 剩余参数 | `function f(...args) {}` | `def f(*args):` |
| 关键字参数 | 无原生支持 | `def f(**kwargs):` |
| async | `async function f() {}` | `async def f():` |
| await | `await promise` | `await coroutine` |

## 类

| 概念 | TypeScript | Python |
|------|-----------|--------|
| 定义 | `class A {}` | `class A:` |
| 构造 | `constructor()` | `def __init__(self):` |
| 继承 | `class B extends A` | `class B(A):` |
| super | `super()` | `super().__init__()` |
| this | `this.name` | `self.name` |
| 静态 | `static method()` | `@staticmethod` |
| getter | `get name()` | `@property` |
| toString | `toString()` | `__str__()` |
| 接口 | `interface I {}` | `class I(ABC):` |

## 异步

| 概念 | JavaScript | Python |
|------|-----------|--------|
| Promise.all | `Promise.all([...])` | `asyncio.gather(...)` |
| Promise.race | `Promise.race([...])` | `asyncio.wait_for(coro, timeout)` |
| setTimeout | `setTimeout(fn, 1000)` | `await asyncio.sleep(1)` |
| 运行 | 自动事件循环 | `asyncio.run(main())` |

## 常见陷阱

1. **缩进是语法**：Python 用缩进代替 `{}`，混用空格和 Tab 会报错
2. **没有 `++`/`--`**：用 `x += 1`
3. **`==` 就是严格比较**：不需要 `===`
4. **可变默认参数**：`def f(arr=[])` 是坑！用 `def f(arr=None)`
5. **字符串不可变**：和 JS 一样
6. **整数除法**：`7 / 2 = 3.5`，`7 // 2 = 3`
