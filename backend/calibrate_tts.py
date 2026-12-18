"""Download Hugging Face MMS-TTS (en/hi), calibrate analog voice modulation, and cross-check audio quality."""

import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from scipy.signal import welch

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")
sys.path.insert(0, str(BACKEND_DIR))

import services  # noqa: E402

TEST_CUES: Dict[str, List[str]] = {
    "en": [
        "Morning: take 2 doses, after food.",
        "Night: take 1 dose, before food.",
    ],
    "hi": [
        "सुबह: खाने के बाद 2 दवा लें।",
        "रात: खाने से पहले 1 दवा लें।",
    ],
}

CANDIDATES: List[Tuple[str, Dict[str, float]]] = [
    (
        "warm_caregiver",
        {
            "speaking_rate": 0.92,
            "noise_scale": 0.58,
            "noise_scale_duration": 0.72,
            "warmth_gain": 0.22,
            "highcut_hz": 6800.0,
            "pause_ms": 160.0,
        },
    ),
    (
        "calm_analog_natural",
        {
            "speaking_rate": 0.94,
            "noise_scale": 0.52,
            "noise_scale_duration": 0.68,
            "warmth_gain": 0.25,
            "highcut_hz": 6500.0,
            "pause_ms": 180.0,
        },
    ),
    (
        "crisp_clinical",
        {
            "speaking_rate": 0.98,
            "noise_scale": 0.48,
            "noise_scale_duration": 0.65,
            "warmth_gain": 0.14,
            "highcut_hz": 7200.0,
            "pause_ms": 130.0,
        },
    ),
]


def score_waveform(wav_bytes: bytes, text: str) -> Dict[str, Any]:
    arr, sr = sf.read(BytesIO(wav_bytes), dtype="float32")
    dur = float(arr.size) / sr
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    crest = (peak / rms) if rms > 1e-6 else 0.0

    freqs, psd = welch(arr, fs=sr, nperseg=min(1024, max(64, arr.size)))
    total_pow = float(np.sum(psd)) + 1e-12
    speech_mask = (freqs >= 220.0) & (freqs <= 3800.0)
    speech_clarity_ratio = float(np.sum(psd[speech_mask]) / total_pow)

    chars_per_sec = len(text) / max(0.1, dur)
    pace_penalty = abs(chars_per_sec - 12.5) * 0.02
    clip_penalty = 1.0 if peak >= 0.98 else 0.0
    # Prefer clear speech band + natural dynamic range (crest 4.5-8.5) + calm pace
    crest_bonus = 0.15 if 3.5 <= crest <= 9.5 else 0.0
    score = round(speech_clarity_ratio + crest_bonus - pace_penalty - clip_penalty, 4)

    return {
        "duration_s": round(dur, 3),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "crest_factor": round(crest, 2),
        "speech_band_ratio": round(speech_clarity_ratio, 4),
        "chars_per_sec": round(chars_per_sec, 2),
        "score": score,
    }


def main() -> int:
    models_dir = Path(services.get_tts_models_dir())
    models_dir.mkdir(parents=True, exist_ok=True)
    best_by_lang: Dict[str, Dict[str, float]] = {}
    report: Dict[str, Any] = {"languages": {}, "stt_cross_check": {}}

    for lang, cues in TEST_CUES.items():
        print(f"\n=== Loading & Calibrating {services.HF_TTS_MODELS[lang]} ({lang}) ===")
        t_load0 = time.perf_counter()
        services._get_hf_vits_model(lang)
        t_load1 = time.perf_counter()
        print(f"Model ready in {t_load1 - t_load0:.2f}s")

        lang_trials: List[Dict[str, Any]] = []
        best_score = -999.0
        best_params = CANDIDATES[0][1]
        best_name = CANDIDATES[0][0]
        best_wav = b""

        for cand_name, cand_params in CANDIDATES:
            t0 = time.perf_counter()
            wav_bytes, meta = services.synthesize_with_hf_mms(
                cues[0], language=lang, override_params=cand_params
            )
            elapsed = time.perf_counter() - t0
            metrics = score_waveform(wav_bytes, cues[0])
            metrics["latency_s"] = round(elapsed, 3)
            metrics["candidate"] = cand_name
            lang_trials.append(metrics)
            print(f"  {cand_name:20s} -> score={metrics['score']} | dur={metrics['duration_s']}s | speech_ratio={metrics['speech_band_ratio']} | peak={metrics['peak']} | {elapsed:.2f}s")
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                best_params = cand_params
                best_name = cand_name
                best_wav = wav_bytes

        best_by_lang[lang] = dict(best_params)
        report["languages"][lang] = {
            "model_id": services.HF_TTS_MODELS[lang],
            "selected_profile": best_name,
            "best_params": best_params,
            "trials": lang_trials,
        }

        # Pre-warm persistent disk cache for common slot phrases
        preset = os.getenv("TTS_MODULATION_PRESET", "warm_caregiver")
        for cue in cues:
            wav_bytes, _ = services.synthesize_with_hf_mms(
                cue, language=lang, override_params=best_params
            )
            cache_key = hashlib.sha256(f"hf_mms_tts:{lang}:{preset}:{cue}".encode("utf-8")).hexdigest()
            services._save_audio_caches(cache_key, wav_bytes, "audio/wav")

        # Optional STT cross-reference using gpt-4o-mini-transcribe
        if (os.getenv("OPENAI_API_KEY") or "").strip() and best_wav:
            try:
                transcript = services.transcribe_audio_with_openai(
                    best_wav, filename=f"cal_{lang}.wav", language=lang
                )
                report["stt_cross_check"][lang] = {"status": "ok", "transcript": transcript, "expected": cues[0]}
                print(f"  STT cross-check [{lang}]: {transcript!r}")
            except Exception as exc:
                report["stt_cross_check"][lang] = {"status": "skipped", "reason": str(exc)[:180]}
                print(f"  STT cross-check [{lang}] skipped: {str(exc)[:120]}")

    profile_out = {
        "default": best_by_lang.get("en", CANDIDATES[0][1]),
        "languages": best_by_lang,
        "report": report,
    }
    profile_path = models_dir / "tts_modulation_profile.json"
    profile_path.write_text(json.dumps(profile_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved calibrated voice modulation profile -> {profile_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
