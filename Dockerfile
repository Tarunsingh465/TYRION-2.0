FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

# Install Linux Tesseract OCR binary for LocalOcrProvider fallback
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Exclude Streamlit (frontend-only) from the backend container to save RAM & image size
RUN grep -Ev '^streamlit([<>=!~ ]|$)' requirements.txt > /tmp/backend-requirements.txt \
    && pip install --upgrade pip \
    && pip install -r /tmp/backend-requirements.txt \
    && rm -f /tmp/backend-requirements.txt

COPY . .

# Ensure writable runtime directories exist
RUN mkdir -p data/uploads data/bm25 logs .cache/vision .cache/embeddings

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
