# PyTorch brings its own CUDA libraries. The host needs the NVIDIA driver and the
# NVIDIA Container Toolkit. Without a graphics card, drop the --index-url part.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Europe/Berlin \
    HF_HOME=/app/data/models/huggingface

WORKDIR /app

# dependencies first: they change rarely and are cached
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["python", "scripts/scheduler.py"]
