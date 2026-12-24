# DYN-EYE backend: FastAPI + discovery/retraining pipelines, GPU-enabled.
#
# PyTorch comes from the CUDA 13.0 wheel index pinned in pyproject.toml/uv.lock;
# those wheels bundle the CUDA runtime, so a slim Python base is enough. The
# host only needs an NVIDIA driver and Docker's GPU support (see DOCKER.md).
FROM ghcr.io/astral-sh/uv:python3.10-bookworm-slim

WORKDIR /app

# OpenCV needs libGL/glib; libgomp for FAISS/HDBSCAN; git so torch.hub and DVC work
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 git curl \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Dependencies first (cached layer): exact versions from uv.lock, incl. torch cu130
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Project source (data/, models/, logs/, runs/ are mounted as volumes at runtime)
COPY . .

# Container defaults: no auto-reload, no git commits from dataset versioning,
# model weights cached in a persistent volume instead of being re-downloaded
ENV API_RELOAD=0 \
    DVC_GIT_COMMIT=0 \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/huggingface \
    YOLO_CONFIG_DIR=/cache/ultralytics \
    MPLCONFIGDIR=/cache/matplotlib

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
    CMD curl -fsS http://localhost:8501/api/v2/pipeline/status > /dev/null || exit 1

# The cache folders live in a volume that starts empty: create them before starting
CMD ["sh", "-c", "mkdir -p \"$TORCH_HOME\" \"$HF_HOME\" \"$YOLO_CONFIG_DIR\" \"$MPLCONFIGDIR\" && exec python main.py api"]
