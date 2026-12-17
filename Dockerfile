# VLM Worker (control plane, CPU only). The vLLM GPU server runs separately (Layer 7).
#   docker build -t vigilume/vlm-worker:1.0 .
#   docker run --env-file .env -v /shared/evidence:/shared/evidence:ro vigilume/vlm-worker:1.0
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    LOG_FORMAT=json

WORKDIR /app

# CPU-only torch keeps the image small; BERTScore runs on CPU by design.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install -r requirements.txt

# Optional: bake the BERTScore model into the image so startup never downloads it.
ARG PRELOAD_BERTSCORE=false
RUN if [ "$PRELOAD_BERTSCORE" = "true" ]; then \
      python -c "from bert_score import BERTScorer; BERTScorer(lang='en', rescale_with_baseline=True, device='cpu')"; \
    fi

COPY src ./src
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 worker && mkdir -p /models/hf /app/outputs && chown -R worker /models /app
USER worker

# exit codes: 0 clean stop, 1 crash, 2 configuration/startup error (do not restart in a tight loop)
CMD ["python", "-m", "src.main", "--env-file", "/app/.env"]
