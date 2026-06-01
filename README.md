# 🎙️ VoiceLab TTS Studio

GPU-accelerated Text-to-Speech with **real neural voices**, **10 emotions**, **10 audio tones**, a polished Web UI, and a clean REST API — all in Docker.

---

## Stack

| Layer | Technology |
|-------|-----------|
| TTS Engine | [Coqui TTS](https://github.com/coqui-ai/TTS) – state-of-the-art neural voices |
| API | FastAPI + uvicorn |
| GPU | CUDA 12.1 / cuDNN 8 via `nvidia/cuda` base image |
| UI | Nginx serving single-file HTML/CSS/JS |
| Packaging | Docker Compose with NVIDIA device reservation |

---

## Prerequisites

```bash
# NVIDIA Container Toolkit must be installed
sudo apt install -y nvidia-container-toolkit
sudo systemctl restart docker

# Verify
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

---

## Quick Start

```bash
git clone <this-repo>
cd tts-docker

# Build and start (first run downloads ~2GB of model weights)
docker compose up -d --build

# Watch logs
docker compose logs -f tts-api
```

| URL | What |
|-----|------|
| http://localhost:42215 | Web UI |
| http://localhost:42214 | API root |
| http://localhost:42214/docs | Swagger / OpenAPI |
| http://localhost:42214/redoc | ReDoc |

---

## Voices

| Key | Model | Notes |
|-----|-------|-------|
| `jenny` ★ | `tts_models/en/jenny/jenny` | Warm, natural female — best default |
| `vits_ljspeech` | `tts_models/en/ljspeech/vits` | Clear, neutral female |
| `vits_vctk` | `tts_models/en/vctk/vits` | 100+ British & American speakers |
| `overflow` | `tts_models/en/ljspeech/overflow` | Expressive, flowing female |
| `neural_hmm` | `tts_models/en/ljspeech/neural_hmm` | Crisp diction |
| `xtts_v2` ✦ | `tts_models/multilingual/multi-dataset/xtts_v2` | Flagship — multilingual, 16+ languages |

---

## Emotions

`neutral` · `happy` · `sad` · `angry` · `excited` · `calm` · `whispering` · `dramatic` · `newscast` · `storytelling`

Each emotion adjusts **speed** and **pitch** algorithmically on the synthesised audio.

## Tones / Effects

`normal` · `warm` (bass boost) · `bright` (treble boost) · `telephone` · `radio` · `deep` · `high` · `slow` · `fast` · `reverb`

---

## API Reference

### POST /tts — returns MP3 binary

```bash
curl -X POST http://localhost:42214/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello from VoiceLab!",
    "model": "jenny",
    "emotion": "happy",
    "tone": "warm",
    "speed": 1.0
  }' \
  --output speech.mp3
```

#### Request body

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `text` | string | **required** | 1–5000 chars |
| `model` | string | `jenny` | See voices table |
| `emotion` | string | `neutral` | See emotions list |
| `tone` | string | `normal` | See tones list |
| `speaker` | string | null | For `vits_vctk` / `xtts_v2` |
| `language` | string | `en` | For `xtts_v2` |
| `speed` | float | `1.0` | 0.5 – 2.0 |

### GET /tts — quick access

```bash
curl "http://localhost:42214/tts?text=Hello+world&model=jenny&emotion=excited&tone=radio" \
  -o out.mp3
```

### Other endpoints

```
GET  /health     — GPU stats, loaded models
GET  /models     — all available models
GET  /emotions   — emotion presets with descriptions
GET  /tones      — tone presets with descriptions
GET  /speakers   — speaker list (?model=vits_vctk)
POST /preload    — warm up a model (?model=xtts_v2)
```

---

## Python Client Example

```python
import httpx, pathlib

response = httpx.post(
    "http://localhost:42214/tts",
    json={
        "text": "The quick brown fox jumps over the lazy dog.",
        "model": "jenny",
        "emotion": "storytelling",
        "tone": "warm",
        "speed": 0.95,
    },
    timeout=120,
)
response.raise_for_status()
pathlib.Path("output.mp3").write_bytes(response.content)
print("Saved output.mp3")
```

---

## JavaScript / Fetch Example

```javascript
const response = await fetch("http://localhost:42214/tts", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "Hello from JavaScript!",
    model: "jenny",
    emotion: "happy",
    tone: "bright",
  }),
});

const blob = await response.blob();
const url = URL.createObjectURL(blob);
new Audio(url).play();
```

---

## GPU Memory Usage (approximate)

| Model | VRAM |
|-------|------|
| jenny / vits_ljspeech | ~0.8 GB |
| vits_vctk | ~1.0 GB |
| overflow / neural_hmm | ~1.2 GB |
| xtts_v2 | ~3.5 GB |

Your RTX 4090 has 24 GB — plenty even with xtts_v2. Models are cached after first load.

---

## Pre-loading Models

To avoid first-request latency, pre-load models on startup:

```bash
curl -X POST "http://localhost:42214/preload?model=jenny"
curl -X POST "http://localhost:42214/preload?model=xtts_v2"
```

Or add to a startup script that runs after `docker compose up`.

---

## Stopping

```bash
docker compose down        # stop containers
docker compose down -v     # also delete downloaded models
```
