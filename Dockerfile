# Single image: React build served by FastAPI. Defaults to the public demo mode.

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 \
    HUNT_MODE=demo HUNT_TRUST_PROXY=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY agent ./agent
COPY api ./api
COPY db ./db
COPY mcp_server ./mcp_server
COPY evals ./evals
COPY config ./config
COPY alembic.ini ./
RUN uv sync --locked --no-dev
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home app && mkdir -p data/demo && chown -R app data
USER app
EXPOSE 8000
CMD ["sh", "-c", "uv run --no-sync uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
