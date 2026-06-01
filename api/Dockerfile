# ── TTS API – GPU-accelerated (CUDA 12.1 / cuDNN 8) ──────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COQUI_TOS_AGREED=1 \
    TTS_HOME=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    ffmpeg libsndfile1 libsndfile1-dev \
    espeak-ng espeak-ng-data \
    build-essential git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/pip    pip    /usr/bin/pip3      1

WORKDIR /app

# ── 1. Upgrade pip/setuptools ────────────────────────────────────────────────
RUN pip install --upgrade pip setuptools wheel

# ── 2. PyTorch with CUDA 12.1 ───────────────────────────────────────────────
RUN pip install torch==2.2.0+cu121 torchaudio==2.2.0+cu121 \
        --extra-index-url https://download.pytorch.org/whl/cu121

# ── 3. Pin numpy BEFORE TTS (TTS 0.22.0 requires numpy==1.22.0 on py3.10) ──
RUN pip install "numpy==1.22.0"

# ── 4. Pin transformers to pre-v5 API (TTS 0.22.0 is incompatible with v5) ──
RUN pip install "transformers==4.44.2"

# ── 5. Install TTS (will reuse already-installed numpy/transformers) ─────────
RUN pip install --no-deps TTS==0.22.0

# ── 6. Install TTS runtime deps (excluding numpy/transformers/torch) ─────────
RUN pip install \
    cython \
    librosa>=0.10.0 \
    scikit-learn \
    inflect \
    tqdm \
    anyascii \
    pyyaml \
    aiohttp \
    flask \
    pysbd \
    pandas"<2.0,>=1.4" \
    matplotlib \
    "trainer>=0.0.32" \
    coqpit \
    jieba \
    pypinyin \
    hangul-romanize \
    jamo \
    nltk \
    g2pkk \
    bangla \
    bnnumerizer \
    bnunicodenormalizer \
    einops \
    encodec \
    unidecode \
    num2words \
    "spacy>=3" \
    umap-learn \
    gruut==2.2.3 \
    "gruut[de,es,fr]==2.2.3"

# ── 7. App dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install \
    fastapi==0.115.6 \
    "uvicorn[standard]==0.32.1" \
    pydantic==2.10.3 \
    "scipy==1.13.1" \
    soundfile==0.12.1 \
    pydub==0.25.1 \
    httpx==0.28.1 \
    python-multipart==0.0.20

# Copy source
COPY main.py .

RUN mkdir -p /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=5 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
