FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

COPY public/snapshots/*.json ./public/snapshots/

EXPOSE 8000
CMD ["uvicorn", "kz_minima.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
