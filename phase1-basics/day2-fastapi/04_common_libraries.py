"""
Day 2: Python 常用库速览 —— 对照 JS/TS 生态

前端有 axios、lodash、dayjs，Python 也有对应的常用库。
这个文件帮你快速建立映射关系。

运行方式: python 04_common_libraries.py
（需要先安装依赖: uv add httpx python-dotenv pydantic-settings）
"""

import asyncio
import json
from pathlib import Path


# ============================================================
# 1. httpx —— ≈ axios / fetch
# ============================================================

import httpx

async def httpx_demo():
    """httpx: Python 的 axios，支持同步和异步"""
    print("=== httpx 示例 ===")

    # --- 异步请求（推荐） ---
    # JS: const response = await axios.get("https://httpbin.org/get")
    async with httpx.AsyncClient() as client:
        # GET 请求
        response = await client.get(
            "https://httpbin.org/get",
            params={"name": "Alice", "age": 30},  # ≈ axios params
            headers={"X-Custom": "hello"},
        )
        print(f"GET 状态码: {response.status_code}")
        print(f"GET 响应: {response.json()['args']}")

        # POST 请求
        # JS: await axios.post("/api/users", { name: "Bob" })
        response = await client.post(
            "https://httpbin.org/post",
            json={"name": "Bob", "age": 25},  # json= ≈ axios 默认行为
        )
        print(f"POST 响应: {response.json()['json']}")

    # --- 同步请求（简单脚本用） ---
    # JS 没有对应，因为 JS 的 fetch 都是异步的
    response = httpx.get("https://httpbin.org/get")
    print(f"同步请求: {response.status_code}")

    # --- 超时和错误处理 ---
    # JS: axios.create({ timeout: 5000 })
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get("https://httpbin.org/delay/1")
            print(f"超时测试: {response.status_code}")
    except httpx.TimeoutException:
        print("请求超时！")


# ============================================================
# 2. pathlib —— ≈ Node.js path 模块（但更好用）
# ============================================================

def pathlib_demo():
    """pathlib: 面向对象的路径操作，比 os.path 更优雅"""
    print("\n=== pathlib 示例 ===")

    # JS: const path = require("path")
    # JS: path.join(__dirname, "data", "config.json")
    config_path = Path(__file__).parent / "data" / "config.json"
    print(f"路径拼接: {config_path}")

    # JS: path.resolve("./src")
    abs_path = Path("./src").resolve()
    print(f"绝对路径: {abs_path}")

    # JS: path.basename("/foo/bar/baz.txt")
    p = Path("/foo/bar/baz.txt")
    print(f"文件名: {p.name}")        # baz.txt  ≈ path.basename()
    print(f"扩展名: {p.suffix}")      # .txt     ≈ path.extname()
    print(f"无扩展名: {p.stem}")      # baz
    print(f"父目录: {p.parent}")      # /foo/bar ≈ path.dirname()

    # 遍历目录
    # JS: fs.readdirSync("./").filter(f => f.endsWith(".py"))
    current_dir = Path(__file__).parent
    py_files = list(current_dir.glob("*.py"))
    print(f"当前目录 .py 文件: {[f.name for f in py_files]}")

    # 递归遍历
    # JS: glob("**/*.py")
    all_py = list(current_dir.glob("**/*.py"))
    print(f"递归查找 .py: {len(all_py)} 个文件")

    # 读写文件（比 open() 更简洁）
    # JS: fs.writeFileSync("test.txt", "hello")
    test_file = current_dir / "test_pathlib.txt"
    test_file.write_text("Hello from pathlib!", encoding="utf-8")
    content = test_file.read_text(encoding="utf-8")
    print(f"文件内容: {content}")
    test_file.unlink()  # 删除文件 ≈ fs.unlinkSync()

    # 检查文件/目录是否存在
    # JS: fs.existsSync("./config.json")
    print(f"文件存在: {Path('pyproject.toml').exists()}")
    print(f"是目录: {Path('.').is_dir()}")


# ============================================================
# 3. 环境变量 —— ≈ dotenv + process.env
# ============================================================

def env_demo():
    """环境变量管理"""
    print("\n=== 环境变量示例 ===")

    import os

    # --- 方式1: os.environ（≈ process.env）---
    # JS: process.env.HOME
    home = os.environ.get("HOME", "未设置")
    print(f"HOME: {home}")

    # JS: process.env.API_KEY || "default"
    api_key = os.getenv("API_KEY", "default-key")
    print(f"API_KEY: {api_key}")

    # --- 方式2: python-dotenv（≈ require("dotenv").config()）---
    # 创建示例 .env 文件
    env_file = Path(__file__).parent / ".env.example"
    env_file.write_text(
        "DATABASE_URL=postgresql://localhost:5432/mydb\n"
        "SECRET_KEY=my-secret-key-123\n"
        "DEBUG=true\n"
    )

    from dotenv import load_dotenv
    load_dotenv(env_file)  # ≈ require("dotenv").config()

    print(f"DATABASE_URL: {os.getenv('DATABASE_URL')}")
    print(f"SECRET_KEY: {os.getenv('SECRET_KEY')}")

    # --- 方式3: pydantic-settings（推荐，类型安全）---
    # ≈ Zod + dotenv 的结合体
    from pydantic_settings import BaseSettings

    class Settings(BaseSettings):
        """应用配置 —— 自动从环境变量读取 + 类型校验"""
        database_url: str = "sqlite:///./test.db"
        secret_key: str = "dev-secret"
        debug: bool = False
        port: int = 8000

        model_config = {
            "env_file": str(env_file),  # 指定 .env 文件
            "env_file_encoding": "utf-8",
        }

    settings = Settings()
    print(f"\nSettings 对象:")
    print(f"  database_url: {settings.database_url}")
    print(f"  debug: {settings.debug} (类型: {type(settings.debug).__name__})")
    print(f"  port: {settings.port}")

    # 清理
    env_file.unlink()


# ============================================================
# 4. 日期时间 —— ≈ dayjs / date-fns
# ============================================================

def datetime_demo():
    """日期时间操作"""
    print("\n=== 日期时间示例 ===")

    from datetime import datetime, timedelta, timezone, date

    # --- 当前时间 ---
    # JS: new Date()
    now = datetime.now()
    print(f"当前时间: {now}")

    # JS: new Date().toISOString()
    utc_now = datetime.now(timezone.utc)
    print(f"UTC ISO: {utc_now.isoformat()}")

    # --- 格式化 ---
    # JS: dayjs().format("YYYY-MM-DD HH:mm:ss")
    formatted = now.strftime("%Y-%m-%d %H:%M:%S")
    print(f"格式化: {formatted}")

    # --- 解析 ---
    # JS: dayjs("2024-01-15")
    parsed = datetime.strptime("2024-01-15 10:30:00", "%Y-%m-%d %H:%M:%S")
    print(f"解析: {parsed}")

    # 从 ISO 格式解析
    # JS: new Date("2024-01-15T10:30:00Z")
    from_iso = datetime.fromisoformat("2024-01-15T10:30:00+08:00")
    print(f"ISO 解析: {from_iso}")

    # --- 时间运算 ---
    # JS: dayjs().add(7, "day")
    next_week = now + timedelta(days=7)
    print(f"一周后: {next_week}")

    # JS: dayjs().subtract(1, "hour")
    one_hour_ago = now - timedelta(hours=1)
    print(f"一小时前: {one_hour_ago}")

    # --- 时间差 ---
    # JS: dayjs("2024-12-31").diff(dayjs(), "day")
    future = datetime(2026, 12, 31)
    diff = future - now
    print(f"距离 2026 年底还有 {diff.days} 天")

    # --- 常用格式化 token 对照 ---
    # dayjs          Python strftime
    # YYYY           %Y
    # MM             %m
    # DD             %d
    # HH             %H
    # mm             %M
    # ss             %S


# ============================================================
# 5. JSON 处理 —— 内置就够用
# ============================================================

def json_demo():
    """JSON 操作"""
    print("\n=== JSON 示例 ===")

    # --- 序列化 ---
    # JS: JSON.stringify(obj, null, 2)
    data = {"name": "Alice", "scores": [95, 87, 92], "active": True}
    json_str = json.dumps(data, indent=2, ensure_ascii=False)
    print(f"JSON 字符串:\n{json_str}")

    # --- 反序列化 ---
    # JS: JSON.parse(jsonStr)
    parsed = json.loads(json_str)
    print(f"解析后: {parsed}")

    # --- 文件读写 ---
    test_file = Path(__file__).parent / "test_data.json"

    # 写 JSON 文件
    # JS: fs.writeFileSync("data.json", JSON.stringify(data))
    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # 读 JSON 文件
    # JS: JSON.parse(fs.readFileSync("data.json", "utf-8"))
    with open(test_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    print(f"从文件读取: {loaded}")

    test_file.unlink()  # 清理


# ============================================================
# 6. 日志 —— ≈ winston / pino
# ============================================================

def logging_demo():
    """日志系统"""
    print("\n=== 日志示例 ===")

    import logging

    # 配置日志（通常在应用入口做一次）
    # JS: const logger = winston.createLogger({ level: "info" })
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger("my_app")

    # JS: logger.info("Server started")
    logger.debug("这条不会显示（级别低于 INFO）")
    logger.info("应用启动")
    logger.warning("磁盘空间不足")
    logger.error("数据库连接失败")

    # 带变量的日志（推荐用 % 格式，避免不必要的字符串拼接）
    user_id = 42
    logger.info("用户 %d 登录成功", user_id)


# ============================================================
# 7. 正则表达式 —— 和 JS 几乎一样
# ============================================================

def regex_demo():
    """正则表达式"""
    print("\n=== 正则表达式示例 ===")

    import re

    text = "联系我: alice@example.com 或 bob@test.org"

    # JS: text.match(/[\w.-]+@[\w.-]+\.\w+/g)
    emails = re.findall(r"[\w.-]+@[\w.-]+\.\w+", text)
    print(f"找到邮箱: {emails}")

    # JS: text.replace(/alice/gi, "ALICE")
    replaced = re.sub(r"alice", "ALICE", text, flags=re.IGNORECASE)
    print(f"替换后: {replaced}")

    # JS: /^\d{11}$/.test("13800138000")
    phone = "13800138000"
    is_valid = bool(re.match(r"^\d{11}$", phone))
    print(f"手机号校验: {is_valid}")

    # 命名捕获组
    # JS: /(?<year>\d{4})-(?<month>\d{2})-(?<day>\d{2})/
    pattern = r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    match = re.search(pattern, "今天是 2026-04-17")
    if match:
        print(f"年: {match.group('year')}, 月: {match.group('month')}, 日: {match.group('day')}")


# ============================================================
# 运行所有示例
# ============================================================

async def main():
    # httpx 需要网络，可能失败，单独处理
    try:
        await httpx_demo()
    except Exception as e:
        print(f"httpx 示例跳过（可能没网络）: {e}")

    pathlib_demo()
    env_demo()
    datetime_demo()
    json_demo()
    logging_demo()
    regex_demo()

    print("\n✅ Day 2 - Part 4 完成！常用库速览搞定")


if __name__ == "__main__":
    asyncio.run(main())
