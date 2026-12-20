# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface
WORKDIR /srv

# The CPU build of torch, so sentence-transformers doesn't pull in the CUDA wheels.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install third-party dependencies separately from shared contracts so contract edits
# do not invalidate the heavy ML/web dependency layer.
COPY services/control/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY packages/contracts /packages/contracts
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install /packages/contracts

COPY services/control/ .

EXPOSE 8001
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
