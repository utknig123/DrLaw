# CPU image. Qdrant embedded mode only supports one process.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cpu \
    && grep -vE '^(torch|torchvision)==' requirements.txt > /tmp/requirements.notorch.txt \
    && pip install --no-cache-dir -r /tmp/requirements.notorch.txt

COPY . .

RUN chmod -R a+rX /app && mkdir -p /app/storage && chmod -R a+rwX /app/storage

EXPOSE 7860

CMD gunicorn wsgi:app --bind 0.0.0.0:${PORT} --workers 1 --timeout 300 --graceful-timeout 30
