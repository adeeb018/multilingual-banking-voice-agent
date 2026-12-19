
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# Install third-party dependencies first
COPY services/conversation/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install shared contracts separately
COPY packages/contracts /packages/contracts
RUN pip install --no-cache-dir /packages/contracts

# Copy application source
COPY services/conversation/ .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
