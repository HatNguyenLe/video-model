FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    FINETRAINERS_DIR=/opt/finetrainers \
    VM_DATA_DIR=/workspace

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ffmpeg curl \
 && rm -rf /var/lib/apt/lists/*

# Training framework (pinned release; override with --build-arg FINETRAINERS_REF=main)
ARG FINETRAINERS_REF=v0.2.0
RUN git clone --depth 1 --branch ${FINETRAINERS_REF} https://github.com/a-r-r-o-w/finetrainers.git ${FINETRAINERS_DIR} \
 && pip install --no-cache-dir -r ${FINETRAINERS_DIR}/requirements.txt "torchao>=0.7,<0.11"

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend backend
COPY frontend frontend

WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
