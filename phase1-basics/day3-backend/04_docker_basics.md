# Day 3: Docker 基础 —— 对照前端的 Node.js 部署

你部署过 Next.js / Vercel 项目，Docker 做的事情类似：
**把你的代码 + 运行环境打包成一个"集装箱"，在任何机器上都能跑。**

## 核心概念映射

| 前端概念 | Docker 概念 | 说明 |
|---------|------------|------|
| `package.json` | `Dockerfile` | 描述"怎么构建" |
| `node_modules/` | Docker 镜像层 | 依赖缓存 |
| `npm install && npm start` | `docker build && docker run` | 构建并运行 |
| Vercel 部署 | Docker 容器部署 | 一键运行 |
| `.env` 文件 | 环境变量 `-e` | 配置管理 |
| `package-lock.json` | 镜像层缓存 | 确保一致性 |

## 1. 为什么需要 Docker？

**前端的痛点你一定遇到过：**
- "我电脑上能跑啊" → 别人电脑 Node 版本不对
- 部署到服务器要装一堆东西 → Python 版本、依赖、系统库...
- 多个项目依赖冲突 → Python 3.9 和 3.11 打架

**Docker 的解决方案：**
- 把代码 + Python + 所有依赖打包成一个"容器"
- 容器在任何机器上运行结果一样
- 每个项目独立隔离，互不影响

## 2. 核心概念（只有 3 个）

```
Dockerfile  →  镜像 (Image)  →  容器 (Container)
  (菜谱)        (做好的菜)        (端上桌的菜)
```

- **Dockerfile**：构建说明书（≈ 菜谱）
- **Image（镜像）**：构建好的包（≈ 做好的菜，可以复制很多份）
- **Container（容器）**：运行中的实例（≈ 端上桌正在吃的菜）

## 3. Dockerfile 详解

```dockerfile
# ============================================================
# 阶段 1: 基础镜像（≈ 选择 Node.js 版本）
# ============================================================
# FROM node:18-alpine  ← 前端的写法
FROM python:3.12-slim

# ============================================================
# 阶段 2: 设置工作目录（≈ cd /app）
# ============================================================
WORKDIR /app

# ============================================================
# 阶段 3: 安装依赖（利用缓存，和 npm ci 一个道理）
# ============================================================
# 先只复制依赖文件，这样依赖没变时不会重新安装
COPY pyproject.toml uv.lock ./

# 安装 uv 并安装依赖
RUN pip install uv && uv sync --frozen --no-dev

# ============================================================
# 阶段 4: 复制代码
# ============================================================
COPY . .

# ============================================================
# 阶段 5: 暴露端口（≈ 告诉别人这个服务用哪个端口）
# ============================================================
EXPOSE 8000

# ============================================================
# 阶段 6: 启动命令（≈ npm start）
# ============================================================
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 为什么先 COPY 依赖文件，再 COPY 代码？

```
# ❌ 不好的写法（每次改代码都重新装依赖）
COPY . .
RUN uv sync

# ✅ 好的写法（依赖没变就用缓存）
COPY pyproject.toml uv.lock ./    # 第一层：依赖文件
RUN uv sync                        # 第二层：安装依赖（有缓存）
COPY . .                           # 第三层：代码（经常变）
```

这和前端的 Docker 优化一模一样：先 `COPY package*.json`，再 `npm ci`，最后 `COPY . .`

## 4. 常用命令

```bash
# 构建镜像（≈ npm run build）
docker build -t my-api .
#  -t my-api  → 给镜像起名字（tag）
#  .          → 当前目录作为构建上下文

# 运行容器（≈ npm start）
docker run -p 8000:8000 my-api
#  -p 8000:8000  → 端口映射（主机:容器）

# 后台运行
docker run -d -p 8000:8000 --name my-api-container my-api
#  -d     → 后台运行（detach）
#  --name → 给容器起名字

# 查看运行中的容器
docker ps

# 查看日志
docker logs my-api-container
docker logs -f my-api-container    # -f = follow，实时查看

# 停止容器
docker stop my-api-container

# 删除容器
docker rm my-api-container

# 查看所有镜像
docker images

# 删除镜像
docker rmi my-api

# 进入容器内部（调试用）
docker exec -it my-api-container bash
```

## 5. Docker Compose —— 多容器编排

实际项目不只有 API，还有数据库、Redis、Nginx...
Docker Compose 让你一条命令启动所有服务。

**≈ 前端的 `concurrently` 或 `turbo`，同时启动多个服务**

```yaml
# docker-compose.yml
version: "3.8"

services:
  # API 服务
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://postgres:password@db:5432/myapp
      - REDIS_URL=redis://redis:6379
    depends_on:
      - db
      - redis

  # PostgreSQL 数据库
  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: password
      POSTGRES_DB: myapp
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data  # 数据持久化

  # Redis 缓存
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

# 数据卷（持久化存储）
volumes:
  postgres_data:
```

```bash
# 启动所有服务
docker compose up

# 后台启动
docker compose up -d

# 查看状态
docker compose ps

# 查看日志
docker compose logs api

# 停止所有服务
docker compose down

# 停止并删除数据卷（⚠️ 会丢数据）
docker compose down -v

# 重新构建
docker compose up --build
```

## 6. .dockerignore（≈ .gitignore）

```
# .dockerignore
__pycache__
*.pyc
.venv
.git
.env
*.db
.pytest_cache
```

不把这些文件复制到镜像里，减小体积 + 避免泄露敏感信息。

## 7. 环境变量管理

```bash
# 方式 1: 命令行传入
docker run -e DATABASE_URL=sqlite:///app.db my-api

# 方式 2: env 文件
docker run --env-file .env my-api

# 方式 3: docker-compose.yml 中配置（推荐）
# environment:
#   - DATABASE_URL=postgresql://...
```

## 8. 实用技巧

### 多阶段构建（减小镜像体积）

```dockerfile
# 阶段 1: 构建
FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen --no-dev

# 阶段 2: 运行（只复制需要的文件）
FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY . .
ENV PATH="/app/.venv/bin:$PATH"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 健康检查

```dockerfile
HEALTHCHECK --interval=30s --timeout=3s \
  CMD curl -f http://localhost:8000/health || exit 1
```

## 命令速查

| 操作 | 命令 |
|------|------|
| 构建镜像 | `docker build -t name .` |
| 运行容器 | `docker run -p 8000:8000 name` |
| 后台运行 | `docker run -d -p 8000:8000 name` |
| 查看容器 | `docker ps` |
| 查看日志 | `docker logs container_name` |
| 停止容器 | `docker stop container_name` |
| 进入容器 | `docker exec -it container_name bash` |
| 启动编排 | `docker compose up -d` |
| 停止编排 | `docker compose down` |
| 查看镜像 | `docker images` |
| 清理全部 | `docker system prune -a` |
