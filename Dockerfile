# One image for GitHub Actions (v1) and the VM (v2).
# Mount state/ from the host so it outlives the container, and reports/ for the go-live gate:
#   docker run --rm -v "$PWD/state:/app/state" -v "$PWD/reports:/app/reports:ro" bot paper-run
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BOT_ROOT=/app
WORKDIR /app

COPY constraints.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt .

COPY config ./config

RUN useradd --create-home bot && mkdir -p state site data reports && chown -R bot /app
USER bot

ENTRYPOINT ["python", "-m", "bot"]
CMD ["--help"]
