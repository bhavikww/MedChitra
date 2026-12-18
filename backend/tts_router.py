"""Hybrid multilingual TTS router (Disk/RAM cache -> Custom Colab TTS -> Local HF MMS-TTS -> ElevenLabs -> edge-tts)."""

import hashlib
import json
import logging
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger("medchitra")

_AUDIO_CACHE: Dict[str, bytes] = {}
_HF_TTS_CACHE: Dict[str, Tuple[Any, Any]] = {}

EDGE_TTS_VOICES: Dict[str, str] = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "ta": "ta-IN-PallaviNeural",
}

HF_TTS_MODELS: Dict[str, str] = {
    "en": "facebook/mms-tts-eng",
    "hi": "facebook/mms-tts-hin",
}

TTS_MODULATION_PRESETS: Dict[str, Dict[str, float]] = {
    "warm_caregiver": {
        "speaking_rate": 0.92,
        "noise_scale": 0.58,
        "noise_scale_duration": 0.72,
        "warmth_gain": 0.22,
        "highcut_hz": 6800.0,
        "pause_ms": 160.0,
    },
    "crisp_clinical": {
        "speaking_rate": 0.98,
        "noise_scale": 0.50,
        "noise_scale_duration": 0.65,
        "warmth_gain": 0.10,
        "highcut_hz": 7400.0,
        "pause_ms": 120.0,
    },
    "gentle_slow": {
        "speaking_rate": 0.85,
        "noise_scale": 0.62,
        "noise_scale_duration": 0.75,
        "warmth_gain": 0.28,
        "highcut_hz": 6400.0,
        "pause_ms": 220.0,
    },
}


def get_tts_models_dir() -> str:
    return os.getenv(
        "MEDCHITRA_TTS_MODELS_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    )


def get_audio_cache_dir() -> str:
    return os.getenv(
        "MEDCHITRA_AUDIO_CACHE_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_cache"),
    )


def get_tts_modulation_params(language: str = "en", preset: Optional[str] = None) -> Dict[str, float]:
    preset_name = (preset or os.getenv("TTS_MODULATION_PRESET", "warm_caregiver")).strip()
    base = dict(TTS_MODULATION_PRESETS.get(preset_name, TTS_MODULATION_PRESETS["warm_caregiver"]))
    profile_path = os.path.join(get_tts_models_dir(), "tts_modulation_profile.json")
    if os.path.isfile(profile_path):
        try:
            with open(profile_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            lang_cfg = (data.get("languages") or {}).get(language) or data.get("default")
            if isinstance(lang_cfg, dict):
                for k, v in lang_cfg.items():
                    if k in base and isinstance(v, (int, float)):
                        base[k] = float(v)
        except Exception:
            pass
    return base


def apply_analog_voice_modulation(
    waveform: Any,
    sample_rate: int,
    params: Dict[str, float],
) -> Any:
    """Apply warm analog-style EQ, de-harshing low-pass, gentle saturation & RMS normalization."""
    import numpy as np  # type: ignore
    from scipy.signal import butter, sosfiltfilt  # type: ignore

    sig = np.asarray(waveform, dtype=np.float32).flatten()
    if sig.size < 32:
        return sig

    sig = sig - float(np.mean(sig))
    nyq = sample_rate * 0.5

    if nyq > 120:
        sos_hp = butter(2, 90.0 / nyq, btype="highpass", output="sos")
        sig = sosfiltfilt(sos_hp, sig)

    warmth = float(params.get("warmth_gain", 0.20))
    if warmth > 0 and nyq > 480:
        sos_warm = butter(2, [160.0 / nyq, 420.0 / nyq], btype="bandpass", output="sos")
        sig = sig + warmth * sosfiltfilt(sos_warm, sig)

    highcut = min(float(params.get("highcut_hz", 6800.0)), nyq * 0.92)
    if highcut > 1500:
        sos_lp = butter(4, highcut / nyq, btype="lowpass", output="sos")
        sig = sosfiltfilt(sos_lp, sig)

    sig = np.tanh(sig * 1.15) / 1.15
    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms > 1e-6:
        sig = sig * (0.12 / rms)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.92:
        sig = sig * (0.92 / peak)
    return sig.astype(np.float32)


def _get_hf_vits_model(language: str, allow_network_download: bool = True) -> Tuple[Any, Any]:
    repo_id = HF_TTS_MODELS.get(language, HF_TTS_MODELS["en"])
    if repo_id in _HF_TTS_CACHE:
        return _HF_TTS_CACHE[repo_id]
    from transformers import AutoTokenizer, VitsModel  # type: ignore

    cache_dir = get_tts_models_dir()
    os.makedirs(cache_dir, exist_ok=True)
    token = (os.getenv("HF_TOKEN") or "").strip() or None
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo_id, cache_dir=cache_dir, local_files_only=True)
        model = VitsModel.from_pretrained(repo_id, cache_dir=cache_dir, local_files_only=True)
    except Exception:
        if not allow_network_download:
            raise
        tokenizer = AutoTokenizer.from_pretrained(repo_id, cache_dir=cache_dir, token=token)
        model = VitsModel.from_pretrained(repo_id, cache_dir=cache_dir, token=token)
    model.eval()
    _HF_TTS_CACHE[repo_id] = (model, tokenizer)
    return model, tokenizer


def prewarm_local_tts_models(languages: Tuple[str, ...] = ("en", "hi")) -> Dict[str, bool]:
    """Pre-load locally cached EN & HI MMS-TTS weights into RAM at startup with zero network calls."""
    status: Dict[str, bool] = {}
    if os.getenv("HF_LOCAL_TTS_ENABLED", "true").strip().lower() == "false":
        return {lang: False for lang in languages}
    for lang in languages:
        try:
            _get_hf_vits_model(lang, allow_network_download=False)
            status[lang] = True
        except Exception:
            status[lang] = False
    return status


def _normalize_tts_clauses(text: str) -> List[str]:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"[,:;।\.]+", cleaned) if p.strip()]
    return parts or [cleaned]


def synthesize_with_hf_mms(
    text: str,
    language: str = "en",
    preset: Optional[str] = None,
    override_params: Optional[Dict[str, float]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Synthesize speech locally using Hugging Face MMS-TTS + analog voice modulation."""
    import numpy as np  # type: ignore
    import soundfile as sf  # type: ignore
    import torch  # type: ignore

    params = get_tts_modulation_params(language, preset=preset)
    if override_params:
        params.update(override_params)

    model, tokenizer = _get_hf_vits_model(language)
    model.config.speaking_rate = float(params.get("speaking_rate", 0.92))
    model.config.noise_scale = float(params.get("noise_scale", 0.58))
    model.config.noise_scale_duration = float(params.get("noise_scale_duration", 0.72))

    sr = int(getattr(model.config, "sampling_rate", 16000))
    clauses = _normalize_tts_clauses(text)
    pause_samples = int(sr * (float(params.get("pause_ms", 160.0)) / 1000.0))
    fade_n = min(int(sr * 0.012), 192)

    segments: List[Any] = []
    for idx, clause in enumerate(clauses):
        inputs = tokenizer(clause, return_tensors="pt")
        with torch.no_grad():
            wav = model(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
        if wav.size > fade_n * 2 and fade_n > 0:
            wav[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            wav[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        segments.append(wav)
        if idx < len(clauses) - 1 and pause_samples > 0:
            segments.append(np.zeros(pause_samples, dtype=np.float32))

    combined = np.concatenate(segments) if segments else np.zeros(int(sr * 0.2), dtype=np.float32)
    modulated = apply_analog_voice_modulation(combined, sr, params)

    buf = BytesIO()
    sf.write(buf, modulated, sr, format="WAV", subtype="PCM_16")
    rms = float(np.sqrt(np.mean(modulated ** 2))) if modulated.size else 0.0
    peak = float(np.max(np.abs(modulated))) if modulated.size else 0.0
    metrics = {
        "model_id": HF_TTS_MODELS.get(language, HF_TTS_MODELS["en"]),
        "sample_rate": sr,
        "duration_seconds": round(float(modulated.size) / sr, 3),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clipped": peak >= 0.99,
        "params": params,
    }
    return buf.getvalue(), metrics


async def synthesize_with_custom_tts(text: str, language: str = "en") -> Tuple[bytes, str]:
    """Call remote Colab/GPU expressive TTS (e.g., fine-tuned ai4bharat/indic-parler-tts)."""
    base_url = (os.getenv("CUSTOM_TTS_BASE_URL") or "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("CUSTOM_TTS_BASE_URL is not configured.")
    api_key = (os.getenv("CUSTOM_TTS_API_KEY") or "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=25.0) as client:
        r = await client.post(
            f"{base_url}/tts",
            headers=headers,
            json={"text": text, "language": language},
        )
        r.raise_for_status()
        ctype = r.headers.get("content-type", "audio/wav").split(";")[0].strip()
        return r.content, ctype


async def synthesize_elevenlabs_audio(text: str) -> bytes:
    api_key = os.getenv("ELEVENLABS_API_KEY")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not configured.")

    cache_key = hashlib.sha256(f"{voice_id}:{text}".encode("utf-8")).hexdigest()
    if cache_key in _AUDIO_CACHE:
        return _AUDIO_CACHE[cache_key]

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.65, "similarity_boost": 0.75},
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        if len(_AUDIO_CACHE) >= 128:
            _AUDIO_CACHE.clear()
        _AUDIO_CACHE[cache_key] = r.content
        return r.content


def _disk_audio_path(cache_key: str, ext: str) -> str:
    return os.path.join(get_audio_cache_dir(), f"{cache_key}.{ext}")


def _save_audio_caches(cache_key: str, data: bytes, media_type: str) -> None:
    if len(_AUDIO_CACHE) >= 256:
        _AUDIO_CACHE.clear()
    _AUDIO_CACHE[cache_key] = data
    try:
        os.makedirs(get_audio_cache_dir(), exist_ok=True)
        ext = "wav" if "wav" in media_type else "mp3"
        with open(_disk_audio_path(cache_key, ext), "wb") as fh:
            fh.write(data)
    except Exception:
        pass


async def synthesize_voice_audio(
    text: str,
    language: str = "en",
    hf_synth_fn: Any = None,
) -> Tuple[bytes, str, str]:
    """Hybrid TTS router: Disk Cache -> Custom Colab TTS -> Local HF MMS-TTS -> ElevenLabs -> edge-tts."""
    preset = os.getenv("TTS_MODULATION_PRESET", "warm_caregiver")
    use_custom = bool((os.getenv("CUSTOM_TTS_BASE_URL") or "").strip())
    use_hf_local = os.getenv("HF_LOCAL_TTS_ENABLED", "true").strip().lower() != "false"
    use_eleven = bool((os.getenv("ELEVENLABS_API_KEY") or "").strip())

    active_tier = (
        "custom_tts"
        if use_custom
        else "hf_mms_tts"
        if use_hf_local
        else "elevenlabs"
        if use_eleven
        else "edge_tts"
    )
    cache_key = hashlib.sha256(f"{active_tier}:{language}:{preset}:{text}".encode("utf-8")).hexdigest()
    if cache_key in _AUDIO_CACHE:
        mtype = "audio/wav" if active_tier in ("custom_tts", "hf_mms_tts") else "audio/mpeg"
        return _AUDIO_CACHE[cache_key], active_tier, mtype

    for ext, mtype in (("wav", "audio/wav"), ("mp3", "audio/mpeg")):
        disk_p = _disk_audio_path(cache_key, ext)
        if os.path.isfile(disk_p):
            try:
                with open(disk_p, "rb") as fh:
                    data = fh.read()
                if data:
                    _AUDIO_CACHE[cache_key] = data
                    return data, f"{active_tier}_cached", mtype
            except Exception:
                pass

    if use_custom:
        try:
            audio_bytes, mtype = await synthesize_with_custom_tts(text, language)
            _save_audio_caches(cache_key, audio_bytes, mtype)
            return audio_bytes, "custom_tts", mtype
        except Exception as exc:
            logger.warning("Custom TTS failed (%s); falling back.", exc)

    if use_hf_local:
        try:
            synth_fn = hf_synth_fn or synthesize_with_hf_mms
            audio_bytes, _ = synth_fn(text, language=language, preset=preset)
            _save_audio_caches(cache_key, audio_bytes, "audio/wav")
            return audio_bytes, "hf_mms_tts", "audio/wav"
        except Exception as exc:
            logger.warning("Local HF MMS-TTS failed (%s); falling back.", exc)

    if use_eleven:
        try:
            audio_bytes = await synthesize_elevenlabs_audio(text)
            _save_audio_caches(cache_key, audio_bytes, "audio/mpeg")
            return audio_bytes, "elevenlabs", "audio/mpeg"
        except Exception as exc:
            logger.warning("ElevenLabs TTS failed (%s); falling back to edge-tts.", exc)

    voice = EDGE_TTS_VOICES.get(language, EDGE_TTS_VOICES["en"])
    import edge_tts  # type: ignore

    comm = edge_tts.Communicate(text, voice)
    chunks = bytearray()
    async for chunk in comm.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.extend(chunk["data"])
    audio_bytes = bytes(chunks)
    if not audio_bytes:
        raise RuntimeError("edge-tts returned empty audio stream.")
    _save_audio_caches(cache_key, audio_bytes, "audio/mpeg")
    return audio_bytes, "edge_tts", "audio/mpeg"
