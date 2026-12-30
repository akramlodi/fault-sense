FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /bin/uv
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY faultsense faultsense
ENV OMP_NUM_THREADS=2
USER 10001
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn","faultsense.api:app","--host","0.0.0.0","--port","8000"]
