"""
TTS API - FastAPI backend with Coqui TTS, emotion/tone control
GPU-accelerated with CUDA support
"""

import os
import io
import json
import uuid
import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Optional
from functools import lru_cache

import torch
import numpy as np
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="TTS API",
    description="Text-to-Speech API with emotions, tones, and real voices",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model registry ────────────────────────────────────────────────────────────
MODELS = {
    "jenny": {
        "model_name": "tts_models/en/jenny/jenny",
        "description": "Jenny – warm, natural female voice",
        "language": "en",
        "gender": "female",
        "supports_styles": False,
        "default": True,
    },
    "vits_ljspeech": {
        "model_name": "tts_models/en/ljspeech/vits",
        "description": "LJSpeech VITS – clear, neutral female",
        "language": "en",
        "gender": "female",
        "supports_styles": False,
    },
    "vits_vctk": {
        "model_name": "tts_models/en/vctk/vits",
        "description": "VCTK VITS – multi-speaker British/American",
        "language": "en",
        "gender": "mixed",
        "supports_styles": False,
        "multi_speaker": True,
        "default_speaker": "p225",
    },
    "xtts_v2": {
        "model_name": "tts_models/multilingual/multi-dataset/xtts_v2",
        "description": "XTTS v2 – best quality, multilingual, voice cloning",
        "language": "multilingual",
        "gender": "mixed",
        "supports_styles": True,
        "multi_speaker": True,
        "flagship": True,
        "default_speaker": "Claribel Dervla",
    },
    "overflow": {
        "model_name": "tts_models/en/ljspeech/overflow",
        "description": "Overflow – expressive female voice",
        "language": "en",
        "gender": "female",
        "supports_styles": False,
    },
    "neural_hmm": {
        "model_name": "tts_models/en/ljspeech/neural_hmm",
        "description": "Neural HMM – crisp, precise diction",
        "language": "en",
        "gender": "female",
        "supports_styles": False,
    },
}

# Emotion → SSML-style prosody adjustments + text prefixes
EMOTION_PRESETS = {
    "neutral": {
        "speed": 1.0,
        "pitch_shift": 0,
        "prefix": "",
        "description": "Natural, balanced delivery",
    },
    "happy": {
        "speed": 1.1,
        "pitch_shift": 2,
        "prefix": "",
        "description": "Upbeat, positive energy",
    },
    "sad": {
        "speed": 0.85,
        "pitch_shift": -3,
        "prefix": "",
        "description": "Slow, low, melancholic",
    },
    "angry": {
        "speed": 1.15,
        "pitch_shift": -1,
        "prefix": "",
        "description": "Forceful, emphatic",
    },
    "excited": {
        "speed": 1.2,
        "pitch_shift": 4,
        "prefix": "",
        "description": "High energy, fast-paced",
    },
    "calm": {
        "speed": 0.9,
        "pitch_shift": -1,
        "prefix": "",
        "description": "Slow, relaxed, soothing",
    },
    "whispering": {
        "speed": 0.85,
        "pitch_shift": -4,
        "prefix": "",
        "description": "Soft, breathy, intimate",
    },
    "dramatic": {
        "speed": 0.8,
        "pitch_shift": -2,
        "prefix": "",
        "description": "Bold pauses, theatrical",
    },
    "newscast": {
        "speed": 1.0,
        "pitch_shift": 0,
        "prefix": "",
        "description": "Authoritative broadcast style",
    },
    "storytelling": {
        "speed": 0.95,
        "pitch_shift": 1,
        "prefix": "",
        "description": "Engaging narrative cadence",
    },
}

# Tone → additional audio post-processing
TONE_PRESETS = {
    "normal": {"description": "No post-processing"},
    "warm": {"bass_boost": 3, "description": "Boosted low frequencies"},
    "bright": {"treble_boost": 3, "description": "Crisp high frequencies"},
    "telephone": {"bandpass": True, "description": "Phone call effect"},
    "radio": {"radio_filter": True, "description": "AM radio warmth"},
    "deep": {"pitch_shift": -4, "description": "Lower, deeper voice"},
    "high": {"pitch_shift": 4, "description": "Higher, lighter voice"},
    "slow": {"speed": 0.75, "description": "Deliberate, slow pace"},
    "fast": {"speed": 1.35, "description": "Rapid delivery"},
    "reverb": {"reverb": True, "description": "Spacious room ambience"},
}

# VCTK speaker IDs (sample subset)
VCTK_SPEAKERS = [
    "p225", "p226", "p227", "p228", "p229", "p230", "p231", "p232",
    "p233", "p234", "p236", "p237", "p238", "p239", "p240", "p241",
    "p243", "p244", "p245", "p246", "p247", "p248", "p249", "p250",
]

# ── In-memory model cache ────────────────────────────────────────────────────
_loaded_models = {}

def get_device():
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        return "cuda"
    logger.warning("CUDA not available, using CPU")
    return "cpu"

def load_tts_model(model_key: str):
    """Lazy-load and cache a TTS model."""
    if model_key in _loaded_models:
        return _loaded_models[model_key]

    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}")

    from TTS.api import TTS  # import here to avoid slow startup

    model_info = MODELS[model_key]
    model_name = model_info["model_name"]
    device = get_device()

    logger.info(f"Loading model '{model_name}' on {device}...")
    try:
        tts = TTS(model_name=model_name, progress_bar=True).to(device)
        _loaded_models[model_key] = tts
        logger.info(f"Model '{model_key}' loaded successfully")
        return tts
    except Exception as e:
        logger.error(f"Failed to load {model_key}: {e}")
        raise


def apply_audio_effects(audio: np.ndarray, sample_rate: int, tone: str, emotion: str) -> np.ndarray:
    """Apply post-processing effects for tone and emotion."""
    try:
        from scipy import signal as scipy_signal
        import scipy.ndimage

        tone_cfg = TONE_PRESETS.get(tone, {})
        emotion_cfg = EMOTION_PRESETS.get(emotion, {})

        # --- Speed adjustment (via resampling) ---
        speed_factor = tone_cfg.get("speed", 1.0) * emotion_cfg.get("speed", 1.0)
        if speed_factor != 1.0:
            new_length = int(len(audio) / speed_factor)
            audio = scipy_signal.resample(audio, new_length).astype(np.float32)

        # --- Pitch shift (via resampling trick) ---
        pitch_semitones = tone_cfg.get("pitch_shift", 0) + emotion_cfg.get("pitch_shift", 0)
        if pitch_semitones != 0:
            pitch_factor = 2 ** (pitch_semitones / 12)
            resampled_len = int(len(audio) / pitch_factor)
            audio_shifted = scipy_signal.resample(audio, resampled_len).astype(np.float32)
            audio = scipy_signal.resample(audio_shifted, len(audio)).astype(np.float32)

        # --- Telephone bandpass ---
        if tone_cfg.get("bandpass"):
            nyq = sample_rate / 2
            low, high = 300 / nyq, 3400 / nyq
            b, a = scipy_signal.butter(4, [low, high], btype='band')
            audio = scipy_signal.lfilter(b, a, audio).astype(np.float32)
            # Add a touch of noise
            audio += np.random.normal(0, 0.002, len(audio)).astype(np.float32)

        # --- Radio filter ---
        if tone_cfg.get("radio_filter"):
            nyq = sample_rate / 2
            low, high = 500 / nyq, 5000 / nyq
            b, a = scipy_signal.butter(3, [low, high], btype='band')
            audio = scipy_signal.lfilter(b, a, audio).astype(np.float32)
            audio += np.random.normal(0, 0.001, len(audio)).astype(np.float32)

        # --- Bass boost (warm tone) ---
        if tone_cfg.get("bass_boost"):
            nyq = sample_rate / 2
            cutoff = 200 / nyq
            b, a = scipy_signal.butter(2, cutoff, btype='low')
            bass = scipy_signal.lfilter(b, a, audio)
            audio = audio + (bass * 0.3).astype(np.float32)

        # --- Treble boost (bright tone) ---
        if tone_cfg.get("treble_boost"):
            nyq = sample_rate / 2
            cutoff = 3000 / nyq
            b, a = scipy_signal.butter(2, cutoff, btype='high')
            treble = scipy_signal.lfilter(b, a, audio)
            audio = audio + (treble * 0.4).astype(np.float32)

        # --- Reverb (simple convolution reverb) ---
        if tone_cfg.get("reverb"):
            decay = np.exp(-3 * np.arange(int(0.3 * sample_rate)) / sample_rate)
            impulse = (decay * np.random.randn(len(decay))).astype(np.float32)
            reverb_signal = np.convolve(audio, impulse / np.max(np.abs(impulse) + 1e-8))[:len(audio)]
            audio = (audio + 0.25 * reverb_signal.astype(np.float32))

        # Normalise to prevent clipping
        peak = np.max(np.abs(audio))
        if peak > 0.95:
            audio = audio * (0.95 / peak)

        return audio.astype(np.float32)

    except Exception as e:
        logger.warning(f"Audio effect error ({e}), returning unprocessed audio")
        return audio


def synthesize_speech(
    text: str,
    model_key: str = "jenny",
    emotion: str = "neutral",
    tone: str = "normal",
    speaker: Optional[str] = None,
    language: str = "en",
    speed: float = 1.0,
) -> tuple[bytes, int]:
    """Core synthesis function. Returns (mp3_bytes, sample_rate)."""
    import soundfile as sf
    import pydub  # for mp3 encoding

    tts = load_tts_model(model_key)
    model_info = MODELS[model_key]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        tmp_path = tmp_wav.name

    try:
        kwargs = {"text": text, "file_path": tmp_path}

        # Multi-speaker models — always supply a speaker; fall back to model default
        if model_info.get("multi_speaker"):
            resolved_speaker = speaker or model_info.get("default_speaker")

            # If still None, ask the model for its first speaker
            if not resolved_speaker:
                try:
                    speakers_list = tts.speakers or []
                    resolved_speaker = speakers_list[0] if speakers_list else None
                except Exception:
                    resolved_speaker = None

            if resolved_speaker:
                kwargs["speaker"] = resolved_speaker
                logger.info(f"Using speaker: {resolved_speaker}")
            else:
                raise ValueError(f"Model '{model_key}' is multi-speaker but no speaker could be resolved.")

            # XTTS v2 also needs a language code
            if model_key == "xtts_v2":
                kwargs["language"] = language or "en"

        tts.tts_to_file(**kwargs)

        # Load wav
        audio, sample_rate = sf.read(tmp_path, dtype="float32")
        if len(audio.shape) > 1:
            audio = audio[:, 0]  # mono

        # Apply emotion / tone effects
        audio = apply_audio_effects(audio, sample_rate, tone, emotion)

        # Speed (on top of emotion speed, for fine-tuning)
        if speed != 1.0:
            from scipy import signal as scipy_signal
            new_len = int(len(audio) / speed)
            audio = scipy_signal.resample(audio, new_len).astype(np.float32)

        # Convert to MP3 via pydub
        audio_int16 = (audio * 32767).astype(np.int16)
        segment = pydub.AudioSegment(
            audio_int16.tobytes(),
            frame_rate=sample_rate,
            sample_width=2,
            channels=1,
        )
        mp3_buf = io.BytesIO()
        segment.export(mp3_buf, format="mp3", bitrate="192k")
        mp3_buf.seek(0)
        return mp3_buf.read(), sample_rate

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# ── Pydantic models ──────────────────────────────────────────────────────────

class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to synthesize")
    model: str = Field("jenny", description="Voice model key")
    emotion: str = Field("neutral", description="Emotion preset")
    tone: str = Field("normal", description="Tone/audio effect preset")
    speaker: Optional[str] = Field(None, description="Speaker ID for multi-speaker models")
    language: str = Field("en", description="Language code for multilingual models")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Speed multiplier")


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "service": "TTS API", "version": "1.0.0"}


@app.get("/health")
async def health():
    device = get_device()
    gpu_info = {}
    if device == "cuda":
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "memory_total_mb": torch.cuda.get_device_properties(0).total_memory // 1024**2,
            "memory_free_mb": (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) // 1024**2,
        }
    return {
        "status": "healthy",
        "device": device,
        "gpu": gpu_info,
        "loaded_models": list(_loaded_models.keys()),
    }


@app.get("/models")
async def list_models():
    return {"models": MODELS}


@app.get("/emotions")
async def list_emotions():
    return {"emotions": EMOTION_PRESETS}


@app.get("/tones")
async def list_tones():
    return {"tones": TONE_PRESETS}


@app.get("/speakers")
async def list_speakers(model: str = Query("vits_vctk")):
    if model == "vits_vctk":
        # Return the known VCTK speaker list immediately (no model load needed)
        return {"speakers": VCTK_SPEAKERS, "default": MODELS["vits_vctk"].get("default_speaker")}
    elif model == "xtts_v2":
        try:
            tts = load_tts_model("xtts_v2")
            speakers = tts.speakers or []
            default_spk = MODELS["xtts_v2"].get("default_speaker")
            # Make sure default is first so the UI shows it selected
            if default_spk and default_spk in speakers:
                speakers = [default_spk] + [s for s in speakers if s != default_spk]
            return {"speakers": speakers, "default": default_spk}
        except Exception as e:
            logger.error(f"Could not list XTTS speakers: {e}")
            return {"speakers": [], "default": None, "error": str(e)}
    return {"speakers": [], "default": None}


@app.post("/tts")
async def text_to_speech(req: TTSRequest):
    """Generate speech and return MP3."""
    if req.model not in MODELS:
        raise HTTPException(400, f"Unknown model '{req.model}'. Available: {list(MODELS.keys())}")
    if req.emotion not in EMOTION_PRESETS:
        raise HTTPException(400, f"Unknown emotion '{req.emotion}'. Available: {list(EMOTION_PRESETS.keys())}")
    if req.tone not in TONE_PRESETS:
        raise HTTPException(400, f"Unknown tone '{req.tone}'. Available: {list(TONE_PRESETS.keys())}")

    try:
        mp3_bytes, _ = synthesize_speech(
            text=req.text,
            model_key=req.model,
            emotion=req.emotion,
            tone=req.tone,
            speaker=req.speaker,
            language=req.language,
            speed=req.speed,
        )
    except Exception as e:
        logger.exception("TTS synthesis failed")
        raise HTTPException(500, f"Synthesis failed: {str(e)}")

    return StreamingResponse(
        io.BytesIO(mp3_bytes),
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": "attachment; filename=speech.mp3",
            "X-Model": req.model,
            "X-Emotion": req.emotion,
            "X-Tone": req.tone,
        },
    )


@app.get("/tts")
async def text_to_speech_get(
    text: str = Query(..., min_length=1, max_length=2000),
    model: str = Query("jenny"),
    emotion: str = Query("neutral"),
    tone: str = Query("normal"),
    speaker: Optional[str] = Query(None),
    language: str = Query("en"),
    speed: float = Query(1.0),
):
    """GET endpoint for quick browser/curl access."""
    req = TTSRequest(
        text=text, model=model, emotion=emotion,
        tone=tone, speaker=speaker, language=language, speed=speed,
    )
    return await text_to_speech(req)


@app.post("/preload")
async def preload_model(model: str = Query("jenny"), background_tasks: BackgroundTasks = None):
    """Pre-load a model to warm it up."""
    if model not in MODELS:
        raise HTTPException(400, f"Unknown model: {model}")

    def _load():
        try:
            load_tts_model(model)
        except Exception as e:
            logger.error(f"Preload failed for {model}: {e}")

    if background_tasks:
        background_tasks.add_task(_load)
        return {"status": "loading", "model": model}
    else:
        _load()
        return {"status": "loaded", "model": model}
