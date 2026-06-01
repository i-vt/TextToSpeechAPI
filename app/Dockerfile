# ── VoiceLab TTS – single container (nginx + uvicorn) ────────────────────────
#    nginx  → port 42215  (UI on /,  API proxy on /api/)
#    uvicorn → 127.0.0.1:8000  (internal only)
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COQUI_TOS_AGREED=1 \
    TTS_HOME=/app/models

# ── System packages ───────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    ffmpeg libsndfile1 libsndfile1-dev \
    espeak-ng espeak-ng-data \
    nginx \
    supervisor \
    build-essential git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/pip    pip    /usr/bin/pip3      1

WORKDIR /app

# ── Python deps (layered for cache efficiency) ────────────────────────────────
RUN pip install --upgrade pip setuptools wheel

RUN pip install torch==2.2.0+cu121 torchaudio==2.2.0+cu121 \
        --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install "numpy==1.22.0"
RUN pip install "transformers==4.44.2"
RUN pip install --no-deps TTS==0.22.0

RUN pip install \
    cython librosa>=0.10.0 scikit-learn inflect tqdm anyascii pyyaml \
    aiohttp flask pysbd "pandas<2.0,>=1.4" matplotlib "trainer>=0.0.32" \
    coqpit jieba pypinyin hangul-romanize jamo nltk g2pkk bangla \
    bnnumerizer bnunicodenormalizer einops encodec unidecode num2words \
    "spacy>=3" umap-learn gruut==2.2.3 "gruut[de,es,fr]==2.2.3"

RUN pip install \
    fastapi==0.115.6 "uvicorn[standard]==0.32.1" pydantic==2.10.3 \
    "scipy==1.13.1" soundfile==0.12.1 pydub==0.25.1 \
    httpx==0.28.1 python-multipart==0.0.20

# ── App files ─────────────────────────────────────────────────────────────────
COPY main.py .
COPY requirements.txt .

# ── Static UI ─────────────────────────────────────────────────────────────────
RUN mkdir -p /app/static
COPY index.html /app/static/index.html

# ── nginx config ──────────────────────────────────────────────────────────────
COPY nginx.conf /etc/nginx/conf.d/default.conf
# Remove the default nginx site
RUN rm -f /etc/nginx/sites-enabled/default

# ── supervisord config ────────────────────────────────────────────────────────
COPY supervisord.conf /etc/supervisor/conf.d/voicelab.conf
RUN mkdir -p /var/log/supervisor

# ── Model cache dir ───────────────────────────────────────────────────────────
RUN mkdir -p /app/models

EXPOSE 42215

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=5 \
    CMD curl -f http://localhost:42215/api/health || exit 1

CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/voicelab.conf"]
