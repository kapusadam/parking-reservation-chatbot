# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Optional extras: nlp = spaCy NER guardrails, local-embeddings = fastembed (offline neural embeddings)
ARG EXTRAS="nlp,local-embeddings"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    VAR_DIR=/app/var \
    FASTEMBED_CACHE_PATH=/app/var/models

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[${EXTRAS}]" \
    && if echo "${EXTRAS}" | grep -q nlp; then python -m spacy download en_core_web_sm; fi

COPY data ./data
RUN useradd --create-home --uid 10001 parkbot && mkdir -p /app/var && chown -R parkbot /app/var
USER parkbot

EXPOSE 8000 8765
CMD ["parking-bot", "serve-api"]
