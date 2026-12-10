# CUDA 12.4 GPU embedding worker for dutch-law-data.
#
# Build (downloads model at container startup):
#   docker buildx build --platform linux/amd64 \
#     -f embed/Dockerfile -t dutch-law-embed:latest .
#
# Build with a preloaded model baked into the image for fast Spot cold starts:
#   docker buildx build --platform linux/amd64 \
#     --build-arg PRELOAD_MODEL=harrier-0.6b \
#     -f embed/Dockerfile -t dutch-law-embed:latest .

FROM nvidia/cuda:12.4.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    HF_HOME=/opt/hf-cache \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    python3 \
    python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "${VIRTUAL_ENV}"

ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /app

COPY embed/requirements.txt /app/embed/requirements.txt

# PyTorch >= 2.6 required by modern transformers for safe weight loading (CVE-2025-32434).
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "torch>=2.6.0" \
        --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir -r /app/embed/requirements.txt

COPY embed/ /app/embed/

ENV PYTHONPATH=/app

# Optional: bake a preset or Hugging Face model ID into /opt/hf-cache at build time.
ARG PRELOAD_MODEL=""
RUN if [ -n "${PRELOAD_MODEL}" ]; then \
      python -c "\
import os; \
from sentence_transformers import SentenceTransformer; \
from embed.presets import PRESETS, get_preset; \
target = os.environ['PRELOAD_MODEL']; \
p = get_preset(target) if target in PRESETS else None; \
model_id = p.model_id if p else target; \
trust = p.trust_remote_code if p else False; \
print(f'Preloading {model_id} (trust_remote_code={trust})...'); \
SentenceTransformer(model_id, device='cpu', trust_remote_code=trust); \
"; \
    fi

ENTRYPOINT ["python", "-m", "embed.worker"]
CMD ["--mode", "s3"]
