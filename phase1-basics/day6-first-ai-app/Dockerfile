# Day 6 迷你项目的 Dockerfile
# 参考 Day 3 学过的 Docker 基础

FROM python:3.12-slim

WORKDIR /app

# 系统依赖（scikit-learn 需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# 安装 uv（现代 Python 包管理器）
RUN pip install --no-cache-dir uv

# 先拷依赖文件，利用 Docker 层缓存
COPY pyproject.toml uv.lock* /app/

# 没有 uv.lock 时走 pip 兜底
RUN uv sync --frozen --no-dev 2>/dev/null || \
    pip install --no-cache-dir \
        fastapi==0.115.0 \
        "uvicorn[standard]==0.30.0" \
        scikit-learn==1.5.1 \
        numpy==1.26.4 \
        httpx==0.27.0 \
        pydantic==2.8.2

# 拷贝应用代码
COPY 05_mini_project.py /app/app.py

EXPOSE 8000

# 默认用 mock，生产时通过 -e 覆盖
ENV LLM_PROVIDER=mock

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
