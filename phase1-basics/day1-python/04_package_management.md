# Python 包管理 —— 对照 npm/pnpm

你用 npm/pnpm 管理 JS 包，Python 的包管理工具对照着理解就行。

## 概念映射

| JS/TS | Python | 说明 |
|-------|--------|------|
| `package.json` | `pyproject.toml` | 项目配置 + 依赖声明 |
| `node_modules/` | `.venv/` | 依赖安装目录（虚拟环境） |
| `package-lock.json` | `uv.lock` | 锁文件 |
| `npm` / `pnpm` | `uv` | 包管理器（推荐用 uv，最快） |
| `npx` | `uvx` | 临时运行工具 |
| `nvm` | `uv` 自带 | Python 版本管理 |

## 安装 uv（推荐的现代包管理器）

```bash
# macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# 验证安装
uv --version
```

## 常用命令对照

```bash
# 初始化项目
# npm init → 
uv init my-project

# 安装依赖
# npm install express →
uv add fastapi

# 安装开发依赖
# npm install -D jest →
uv add --dev pytest

# 移除依赖
# npm uninstall express →
uv remove fastapi

# 运行脚本
# npx ts-node script.ts →
uv run python script.py

# 安装所有依赖（从 lock 文件）
# npm ci →
uv sync
```

## 虚拟环境 ≈ 项目级 node_modules

```bash
# 创建虚拟环境（uv init 会自动创建）
uv venv

# 激活虚拟环境（可选，uv run 会自动使用）
source .venv/bin/activate

# 退出虚拟环境
deactivate
```

## 实操：创建第一个 Python 项目

```bash
# 1. 创建项目
uv init my-first-api
cd my-first-api

# 2. 添加依赖
uv add fastapi uvicorn[standard]
uv add httpx pydantic
uv add --dev pytest

# 3. 运行
uv run python main.py

# 4. 查看已安装的包
uv pip list
```

## pyproject.toml 示例（≈ package.json）

```toml
[project]
name = "my-first-api"
version = "0.1.0"
description = "我的第一个 Python API"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.34.0",
    "httpx>=0.28.0",
    "pydantic>=2.10.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0.0",
]
```

## 关键区别提醒

1. **Python 虚拟环境是必须的**，不像 Node 天然隔离在 node_modules。不用虚拟环境会污染全局。
2. **uv 是 2024 年出的新工具**，比 pip 快 10-100 倍，用法最接近 pnpm。
3. **不要用 pip install 裸装**，始终在虚拟环境里操作，或者用 `uv add`。
