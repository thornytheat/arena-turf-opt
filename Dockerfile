FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

EXPOSE 8080

CMD ["python3", "-m", "arena_turf_opt", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/arena_turf_opt.sqlite"]
