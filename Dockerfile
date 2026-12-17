FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres]" && useradd --system --uid 10001 driftguard \
    && mkdir /data && chown driftguard /data

USER driftguard
ENV DRIFTGUARD_DB_URL=sqlite:////data/driftguard.db
EXPOSE 8000 9100
CMD ["driftguard-api"]
