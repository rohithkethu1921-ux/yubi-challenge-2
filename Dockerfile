FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[dev]"

# Verify invariants and adversarial suite during build
RUN pytest

# Run tests and end-to-end valuation + calibration pipeline
CMD ["sh", "-c", "pytest -q && python -m src.pipeline"]
