# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface
WORKDIR /srv

# The CPU build of torch, so sentence-transformers doesn't pull in the CUDA wheels.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install third-party dependencies first
COPY services/conversation/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Install shared contracts separately
COPY packages/contracts /packages/contracts
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install /packages/contracts

# Copy application source
COPY services/conversation/ .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
