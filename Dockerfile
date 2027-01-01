############################
# Stage 1: builder
#
# Installs dependencies and bakes the embedding model weights plus a
# pre-built ChromaDB index into the image, so the runtime stage never
# needs network access to start up.
############################
FROM python:3.12-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HF_HOME=/opt/hf-cache

# CPU-only PyTorch, installed on its own from the CPU wheel index so no
# CUDA/nvidia packages are ever pulled in. requirements.txt still pins
# torch==2.2.2 without an index override, so a plain
# "pip install -r requirements.txt" outside Docker keeps resolving a
# GPU build where one is available.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ ./app/
COPY data/raw/ ./data/raw/
COPY scripts/bake_embedding_model.py scripts/bake_vector_index.py ./scripts/

# Download the embedding model once into the image's own cache and
# pre-build the ChromaDB index for the shipped document.
RUN mkdir -p /app/data/chroma_db \
    && python scripts/bake_embedding_model.py \
    && python scripts/bake_vector_index.py

############################
# Stage 2: runtime
#
# Only the installed packages, baked model/index caches, and
# application code are copied in. No pip cache, no compiler toolchain,
# no test tools, no .venv, no .git.
############################
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY --from=builder /opt/hf-cache /opt/hf-cache
COPY --from=builder /app/app ./app
COPY --from=builder /app/data ./data

RUN chown -R appuser:appuser /opt/hf-cache /app/data

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
