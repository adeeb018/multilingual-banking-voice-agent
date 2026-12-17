FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface
WORKDIR /srv

# The CPU build of torch, so sentence-transformers doesn't pull in the CUDA wheels.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY packages/contracts /packages/contracts
COPY services/control/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt /packages/contracts

COPY services/control/ .

EXPOSE 8001
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
