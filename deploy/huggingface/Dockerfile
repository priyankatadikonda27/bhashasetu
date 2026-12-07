# BhashaSetu on a free Hugging Face Space (CPU, 16 GB RAM).
# Builds the app straight from the GitHub repository; the models download on first start.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg libgl1 libglib2.0-0 libsndfile1 build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PUBLIC_DEMO=1 \
    TTS_ENGINE=mms \
    PRELOAD_LANG=tel_Telu

ARG REPO=https://github.com/priyankatadikonda27/bhashasetu.git
RUN git clone --depth 1 "$REPO" /home/user/app
WORKDIR /home/user/app/backend

# CPU-only PyTorch first (the default download includes 2+ GB of GPU libraries)
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
