FROM python:3.14-slim

# 从官方镜像拷贝 uv 二进制，避免在容器内再用 pip 装一遍
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 禁用硬链接告警，并将虚拟环境加入 PATH
ENV UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# 第一步：仅复制依赖清单并安装第三方依赖（利用分层缓存）
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra api

# 第二步：再复制业务源码并安装当前项目包
COPY src ./src
COPY service ./service
RUN uv sync --locked --extra api
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]