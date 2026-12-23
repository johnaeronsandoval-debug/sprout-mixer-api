FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    nodejs \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV HOME=/tmp
ENV TORCH_HOME=/tmp/torch
ENV HF_HOME=/tmp/huggingface
ENV PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -U --pre "yt-dlp[default]" yt-dlp-ejs

# Pre-download htdemucs_6s weights during build so requests start immediately
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs_6s')"

COPY app.py .

EXPOSE 8080
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-8080} --timeout 300 --workers 1 app:app"]
