"""MedChitra service facade orchestrating modular OCR, FTS5 clinical audit, TTS & scheduling."""

import base64
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

from google.genai import types
from openai import OpenAI

import clinical_audit
import drug_catalog
import ocr_pipeline
import schedule_engine
import tts_router
from schemas import DosingItem

# Re-export modular symbols for clean imports & test/script compatibility
from clinical_audit import (  # noqa: F401
    parse_voice_intent_from_transcript,
    run_clinical_safety_checks,
)
from ocr_pipeline import (  # noqa: F401
    COLOR_ALIASES,
    COMMON_MEDICINE_APPEARANCE,
    SHAPE_ALIASES,
    VALID_DOSAGE_FORMS,
    VALID_PILL_COLORS,
    VALID_PILL_SHAPES,
    VISION_PROMPT,
    ExtractedLine,
    Medication10Field,
    PrescriptionBatch,
    _coerce_extracted_line,
    _extract_color_shape_from_text,
    _get_genai_client,
    _get_http_client,
    _normalize_color,
    _normalize_shape,
    _prepare_image_part,
    _prepare_rgb_image,
    assess_image_readability,
    build_adaption_prompt,
    build_vision_prompt,
    compute_needs_pharmacist_review,
    cross_verify_items,
    cross_verify_pixel_paths,
    enrich_pill_appearance_via_web,
    extract_lines_with_local_cv,
    extract_lines_with_macos_vision,
    extract_lines_with_rapidocr,
    extract_lines_with_tesseract,
    filter_and_group_rx_lines,
    generate_cv_ocr_frames,
    get_dataset_dir,
    has_vlm_fallback_configured,
    lookup_pill_appearance_online,
    lookup_pill_appearance_openfda,
    parse_line_with_rules,
    redact_prescription_pii,
)
from schedule_engine import (  # noqa: F401
    SLOT_FIELD_MAP,
    SLOT_ORDER,
    build_assistant_reply,
    build_due_reminders,
    build_ics_calendar,
    build_slot_cue_text,
    build_zero_word_payload,
    compute_schedule_state,
)
from tts_router import (  # noqa: F401
    _AUDIO_CACHE,
    EDGE_TTS_VOICES,
    HF_TTS_MODELS,
    TTS_MODULATION_PRESETS,
    apply_analog_voice_modulation,
    get_audio_cache_dir,
    get_tts_modulation_params,
    get_tts_models_dir,
    synthesize_elevenlabs_audio,
    synthesize_with_custom_tts,
    synthesize_with_hf_mms,
)


async def synthesize_voice_audio(text: str, language: str = "en") -> Tuple[bytes, str, str]:
    return await tts_router.synthesize_voice_audio(
        text,
        language=language,
        hf_synth_fn=synthesize_with_hf_mms,
    )

logger = logging.getLogger("medchitra")

_ADAPTION_COOLDOWN_UNTIL: Dict[str, float] = {}
_VLM_COOLDOWN_UNTIL: Dict[str, float] = {}


def verify_clinical_chemistry_with_openai(
    items: List[DosingItem],
    extracted_lines: Optional[List[str]] = None,
    patient_health_context: Optional[str] = None,
) -> Dict[str, Any]:
    return clinical_audit.verify_clinical_chemistry_with_openai(
        items,
        extracted_lines=extracted_lines,
        patient_health_context=patient_health_context,
        openai_cls=OpenAI,
    )


def build_full_clinical_audit(
    items: List[DosingItem],
    extracted_lines: Optional[List[str]] = None,
    patient_note: Optional[str] = None,
    run_openai_audit: bool = True,
    allow_cloud_ai: bool = True,
) -> Tuple[List[DosingItem], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    return clinical_audit.build_full_clinical_audit(
        items,
        extracted_lines=extracted_lines,
        patient_note=patient_note,
        run_openai_audit=run_openai_audit,
        allow_cloud_ai=allow_cloud_ai,
        openai_cls=OpenAI,
    )


def transcribe_audio_with_openai(
    audio_bytes: bytes,
    filename: str = "voice.webm",
    language: Optional[str] = None,
) -> str:
    return clinical_audit.transcribe_audio_with_openai(
        audio_bytes,
        filename=filename,
        language=language,
        openai_cls=OpenAI,
    )


def extract_lines_with_gemini(image_bytes: bytes, mime_type: str = "image/jpeg") -> List[str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = _get_genai_client(api_key)
    img_part = _prepare_image_part(image_bytes)
    instruction = (
        "Read this medical prescription image and extract ONLY the medication dosing lines "
        "(medicine name, form, strength, frequency like 1-0-1/OD/BD/TDS/HS, food timing like AC/PC, duration). "
        "Ignore patient names, clinic headers, and doctor signatures. "
        "Return a JSON array of strings only."
    )
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash-lite")
    resp = client.models.generate_content(
        model=model_name,
        contents=[img_part, instruction],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    data = json.loads(resp.text)
    return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []


def extract_structured_batch_with_gemini(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
) -> Tuple[List[str], List[DosingItem]]:
    """Run single-pass structured Gemini Vision extraction with multi-frame & model fallback."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = _get_genai_client(api_key)
    all_frames = [image_bytes] + list(extra_frames or [])[:3]
    img_parts = [_prepare_image_part(frame) for frame in all_frames]
    primary = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash-lite")
    candidates = [primary] + [
        m
        for m in (
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
        )
        if m != primary
    ]

    vision_prompt = build_vision_prompt()
    last_exc: Optional[Exception] = None
    for model_name in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[*img_parts, vision_prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PrescriptionBatch,
                        temperature=0.1,
                    ),
                )
                batch = PrescriptionBatch.model_validate_json(resp.text)
                lines = [
                    entry.raw_ocr_line.strip()
                    for entry in batch.items
                    if entry.raw_ocr_line.strip()
                ]
                items = [_coerce_extracted_line(entry) for entry in batch.items]
                return lines, items
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if (
                    "api_key" in msg
                    or "permission" in msg
                    or "401" in msg
                    or "403" in msg
                    or "404" in msg
                    or "not_found" in msg
                    or "quota_limit_value': '0'" in msg
                    or 'quota_limit_value": "0"' in msg
                ):
                    break
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                break
    assert last_exc is not None
    raise last_exc


def extract_structured_batch_with_vlm_fallback(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
) -> Tuple[List[str], List[DosingItem]]:
    """Call an OpenAI-compatible VLM (e.g. Qwen2.5-VL / Llama-3.2-Vision via Ollama/vLLM) with cooldown."""
    base_url = os.getenv("VLM_OCR_BASE_URL", "").strip()
    model_id = os.getenv("VLM_OCR_MODEL_ID", "").strip()
    api_key = os.getenv("VLM_OCR_API_KEY", "ollama").strip() or "ollama"
    if not (base_url and model_id):
        raise RuntimeError("VLM OCR fallback is not configured.")

    cooldown_s = float(os.getenv("VLM_COOLDOWN_SECONDS", "60"))
    if _VLM_COOLDOWN_UNTIL.get(base_url, 0.0) > time.monotonic():
        raise RuntimeError("VLM OCR endpoint in cooldown.")

    timeout_s = float(os.getenv("VLM_OCR_TIMEOUT_SECONDS", "12"))
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0)
    content_parts: List[Dict[str, Any]] = []
    for frame in [image_bytes] + list(extra_frames or [])[:3]:
        part = _prepare_image_part(frame)
        b64 = base64.b64encode(part.inline_data.data).decode("ascii")
        content_parts.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
    content_parts.append(
        {
            "type": "text",
            "text": (
                build_vision_prompt()
                + '\nReturn ONLY valid JSON matching {"items": [{"raw_ocr_line": "...", "normalized": {...}}]}.'
            ),
        }
    )

    try:
        resp = client.chat.completions.create(
            model=model_id,
            temperature=0.0,
            messages=[{"role": "user", "content": content_parts}],  # type: ignore[list-item]
        )
        _VLM_COOLDOWN_UNTIL.pop(base_url, None)
        raw_txt = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\{.*\}", raw_txt, re.DOTALL)
        payload = json.loads(match.group(0) if match else raw_txt)
        batch = PrescriptionBatch.model_validate(payload)
        lines = [entry.raw_ocr_line.strip() for entry in batch.items if entry.raw_ocr_line.strip()]
        items = [_coerce_extracted_line(entry) for entry in batch.items]
        return lines, items
    except Exception:
        _VLM_COOLDOWN_UNTIL[base_url] = time.monotonic() + cooldown_s
        raise


def get_adaption_endpoints() -> List[Dict[str, Any]]:
    """Return configured Adaption endpoints in priority order (primary -> local/backup)."""
    now = time.monotonic()
    endpoints: List[Dict[str, Any]] = []
    p_key = (os.getenv("ADAPTION_API_KEY") or "").strip()
    p_url = (os.getenv("ADAPTION_BASE_URL") or "").strip()
    p_model = (os.getenv("ADAPTION_MODEL_ID") or "").strip()
    if p_key and p_url and p_model:
        ep_key = f"primary:{p_url}"
        endpoints.append({
            "name": "primary",
            "api_key": p_key,
            "base_url": p_url,
            "model_id": p_model,
            "ephemeral_tunnel": "trycloudflare.com" in p_url.lower(),
            "in_cooldown": _ADAPTION_COOLDOWN_UNTIL.get(ep_key, 0.0) > now,
        })

    b_url = (os.getenv("ADAPTION_BACKUP_BASE_URL") or "").strip()
    b_model = (os.getenv("ADAPTION_BACKUP_MODEL_ID") or "").strip()
    b_key = (os.getenv("ADAPTION_BACKUP_API_KEY") or "ollama").strip() or "ollama"
    if b_url and b_model:
        ep_key = f"backup:{b_url}"
        endpoints.append({
            "name": "backup",
            "api_key": b_key,
            "base_url": b_url,
            "model_id": b_model,
            "ephemeral_tunnel": "trycloudflare.com" in b_url.lower(),
            "in_cooldown": _ADAPTION_COOLDOWN_UNTIL.get(ep_key, 0.0) > now,
        })
    return endpoints


def probe_model_endpoints(timeout_seconds: float = 2.0) -> Dict[str, Any]:
    """Quickly probe live HTTP reachability of configured remote/local OpenAI-compatible endpoints."""
    import httpx
    import shutil

    results: Dict[str, Any] = {
        "local_ollama_installed": bool(shutil.which("ollama")),
        "local_llama_server_installed": bool(shutil.which("llama-server")),
        "adaption": [],
        "vlm_ocr": None,
    }
    for ep in get_adaption_endpoints():
        status = "unreachable"
        try:
            r = httpx.get(
                f"{ep['base_url'].rstrip('/')}/models",
                headers={"Authorization": f"Bearer {ep['api_key']}"},
                timeout=timeout_seconds,
            )
            status = "ready" if r.status_code < 400 else f"http_{r.status_code}"
        except Exception as exc:
            status = f"error:{type(exc).__name__}"
        results["adaption"].append({
            "name": ep["name"],
            "model_id": ep["model_id"],
            "ephemeral_tunnel": ep["ephemeral_tunnel"],
            "in_cooldown": ep["in_cooldown"],
            "status": status,
        })

    v_url = (os.getenv("VLM_OCR_BASE_URL") or "").strip()
    v_model = (os.getenv("VLM_OCR_MODEL_ID") or "").strip()
    v_key = (os.getenv("VLM_OCR_API_KEY") or "ollama").strip() or "ollama"
    if v_url and v_model:
        v_status = "unreachable"
        try:
            r = httpx.get(
                f"{v_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {v_key}"},
                timeout=timeout_seconds,
            )
            v_status = "ready" if r.status_code < 400 else f"http_{r.status_code}"
        except Exception as exc:
            v_status = f"error:{type(exc).__name__}"
        results["vlm_ocr"] = {
            "model_id": v_model,
            "in_cooldown": _VLM_COOLDOWN_UNTIL.get(v_url, 0.0) > time.monotonic(),
            "status": v_status,
        }
    return results


def parse_line_with_adaption(raw_line: str) -> DosingItem:
    endpoints = get_adaption_endpoints()
    if not endpoints:
        raise RuntimeError("Adaption model not configured.")
    timeout_s = float(os.getenv("ADAPTION_TIMEOUT_SECONDS", "4"))
    cooldown_s = float(os.getenv("ADAPTION_COOLDOWN_SECONDS", "60"))
    now = time.monotonic()
    last_exc: Optional[Exception] = None
    for ep in endpoints:
        ep_key = f"{ep['name']}:{ep['base_url']}"
        if _ADAPTION_COOLDOWN_UNTIL.get(ep_key, 0.0) > now:
            last_exc = RuntimeError(f"Adaption endpoint '{ep['name']}' in cooldown.")
            continue
        try:
            client = OpenAI(
                api_key=ep["api_key"],
                base_url=ep["base_url"],
                timeout=timeout_s,
                max_retries=0,
            )
            resp = client.chat.completions.create(
                model=ep["model_id"],
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": build_adaption_prompt(raw_line)}],
            )
            _ADAPTION_COOLDOWN_UNTIL.pop(ep_key, None)
            data = json.loads(resp.choices[0].message.content)
            data["raw_line"] = raw_line
            data["pill_color"] = _normalize_color(str(data.get("pill_color", "other")))
            data["pill_shape"] = _normalize_shape(str(data.get("pill_shape", "other")))
            item = DosingItem(**data)
            item.needs_pharmacist_review = compute_needs_pharmacist_review(item)
            return item
        except Exception as exc:
            last_exc = exc
            _ADAPTION_COOLDOWN_UNTIL[ep_key] = time.monotonic() + cooldown_s
            logger.warning("Adaption endpoint '%s' failed for line: %s", ep["name"], exc)
    assert last_exc is not None
    raise last_exc


def parse_lines_with_gemini_fallback(lines: List[str]) -> List[DosingItem]:
    api_key = os.getenv("GEMINI_API_KEY")
    client = _get_genai_client(api_key or "")
    prompt = (
        "Convert each prescription line into a JSON list of objects with keys: "
        "medicine_name, dosage_form (tablet|capsule|syrup|drops|injection|inhaler|other), "
        "pill_color (white|yellow|red|blue|green|orange|brown|other), pill_shape (round|oval|capsule|other), "
        "morning_count (int), afternoon_count (int), night_count (int), "
        "food_timing (before_food|after_food|with_food|any_time|empty_stomach), "
        "duration_days (int or null), needs_pharmacist_review (bool).\n"
        f"Lines: {json.dumps(lines)}"
    )
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash-lite")
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    raw_list = json.loads(resp.text)
    items = []
    for idx, obj in enumerate(raw_list):
        obj["raw_line"] = lines[idx] if idx < len(lines) else ""
        item = DosingItem(**obj)
        item.needs_pharmacist_review = compute_needs_pharmacist_review(item)
        items.append(item)
    return items


def _parse_single_line_adaption_or_fallback(line: str, allow_fallback: bool = True) -> DosingItem:
    try:
        return parse_line_with_adaption(line)
    except Exception:
        if allow_fallback and os.getenv("GEMINI_API_KEY"):
            try:
                fb = parse_lines_with_gemini_fallback([line])[0]
                fb.needs_pharmacist_review = True
                return fb
            except Exception:
                pass
        if not allow_fallback:
            raise
        return parse_line_with_rules(line)


def process_prescription_lines(
    lines: List[str],
    allow_fallback: bool = True,
) -> Tuple[List[DosingItem], str]:
    if not lines:
        return [], "none"
    if get_adaption_endpoints():
        if len(lines) == 1:
            return [_parse_single_line_adaption_or_fallback(lines[0], allow_fallback=allow_fallback)], "adaption_finetuned"
        with ThreadPoolExecutor(max_workers=min(4, len(lines))) as pool:
            out = list(
                pool.map(
                    lambda ln: _parse_single_line_adaption_or_fallback(ln, allow_fallback=allow_fallback),
                    lines,
                )
            )
        return out, "adaption_finetuned"
    if os.getenv("GEMINI_API_KEY"):
        return parse_lines_with_gemini_fallback(lines), "gemini_fallback"
    return [parse_line_with_rules(line) for line in lines], "rule_parser"


def parse_lines_with_gemini_vision(image_bytes: bytes, lines: List[str]) -> List[DosingItem]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = _get_genai_client(api_key)
    img_part = _prepare_image_part(image_bytes)
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash-lite")
    prompt = (
        "Cross-verify these extracted prescription lines directly against the prescription image. "
        "Return a JSON list of objects (same length and order as Lines) with keys: "
        "medicine_name, dosage_form (tablet|capsule|syrup|drops|injection|inhaler|other), "
        "pill_color (white|yellow|red|blue|green|orange|brown|other), pill_shape (round|oval|capsule|other), "
        "morning_count (int), afternoon_count (int), night_count (int), "
        "food_timing (before_food|after_food|with_food|any_time|empty_stomach), "
        "duration_days (int or null), needs_pharmacist_review (bool).\n"
        f"Lines: {json.dumps(lines)}"
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=[img_part, prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    raw_list = json.loads(resp.text)
    items: List[DosingItem] = []
    for idx, obj in enumerate(raw_list):
        obj["raw_line"] = lines[idx] if idx < len(lines) else ""
        item = DosingItem(**obj)
        item.needs_pharmacist_review = compute_needs_pharmacist_review(item)
        items.append(item)
    return items


def _finalize_verified_items(
    items: List[DosingItem],
) -> Tuple[List[DosingItem], int, List[Dict[str, Any]]]:
    """Enrich pill appearance and run offline FTS5 safety checks (OpenAI stays dormant during reading)."""
    enriched_items, web_enriched_count = enrich_pill_appearance_via_web(items)
    checked_items, safety_warnings = run_clinical_safety_checks(enriched_items)
    return checked_items, web_enriched_count, safety_warnings


def _openai_image_parts(image_bytes: bytes, extra_frames: Optional[List[bytes]] = None) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for frame in [image_bytes] + list(extra_frames or [])[:3]:
        part = _prepare_image_part(frame)
        b64 = base64.b64encode(part.inline_data.data).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


def resolve_disagreement_with_openai_vision(
    image_bytes: bytes,
    refined_items: List[DosingItem],
    summary: Dict[str, Any],
    extra_frames: Optional[List[bytes]] = None,
) -> Tuple[List[DosingItem], Dict[str, Any]]:
    """3rd-opinion gpt-4.1 Vision tie-breaker; stays dormant unless Gemini & Adaption disagree."""
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key or summary.get("mismatch_count", 0) == 0:
        return refined_items, summary
    if os.getenv("OPENAI_VISION_TIEBREAKER", "true").strip().lower() == "false":
        return refined_items, summary

    disputed = [it for it in summary.get("items", []) if it.get("match_status") == "mismatch"]
    if not disputed:
        return refined_items, summary

    model_id = (os.getenv("OPENAI_VISION_MODEL") or "gpt-4.1").strip()
    timeout_s = float(os.getenv("OPENAI_CLINICAL_TIMEOUT_SECONDS", "18"))
    try:
        client = OpenAI(api_key=api_key, timeout=timeout_s, max_retries=0)
        prompt = (
            "Two models (Adaption & Gemini Vision) disagreed on handwriting in this prescription image.\n"
            "Inspect the image carefully and resolve ONLY the disputed items.\n"
            "Return ONLY valid JSON: "
            '{"resolutions": [{"raw_line": "...", "medicine_name": "...", "dosage_form": "tablet|capsule|syrup|drops|injection|inhaler|other", '
            '"morning_count": int, "afternoon_count": int, "evening_count": int, "night_count": int, '
            '"food_timing": "before_food|after_food|with_food|any_time|empty_stomach", "duration_days": int_or_null, '
            '"confidence_note": "..."}]}\n'
            f"Disputed items:\n{json.dumps(disputed, ensure_ascii=False)}"
        )
        content_parts: List[Dict[str, Any]] = _openai_image_parts(image_bytes, extra_frames=extra_frames)
        content_parts.append({"type": "text", "text": prompt})
        resp = client.chat.completions.create(
            model=model_id,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content_parts}],  # type: ignore[list-item]
        )
        data = json.loads((resp.choices[0].message.content or "{}").strip())
        res_by_line = {
            str(r.get("raw_line", "")).strip(): r
            for r in (data.get("resolutions") or [])
            if isinstance(r, dict)
        }
        updated_items: List[DosingItem] = []
        notes: List[str] = []
        for item in refined_items:
            res = res_by_line.get(item.raw_line.strip())
            if not res:
                updated_items.append(item)
                continue
            updates: Dict[str, Any] = {"needs_pharmacist_review": True}
            if res.get("medicine_name"):
                updates["medicine_name"] = str(res["medicine_name"]).strip()
            if str(res.get("dosage_form", "")).lower() in VALID_DOSAGE_FORMS:
                updates["dosage_form"] = str(res["dosage_form"]).lower()
            for cnt_key in ("morning_count", "afternoon_count", "evening_count", "night_count"):
                if res.get(cnt_key) is not None:
                    updates[cnt_key] = max(0, int(res[cnt_key]))
            if str(res.get("food_timing", "")).lower() in (
                "before_food", "after_food", "with_food", "any_time", "empty_stomach"
            ):
                updates["food_timing"] = str(res["food_timing"]).lower()
            if "duration_days" in res:
                dur = res.get("duration_days")
                updates["duration_days"] = None if dur is None else max(1, int(dur))
            if res.get("confidence_note"):
                notes.append(f"{updates.get('medicine_name', item.medicine_name)}: {res['confidence_note']}")
            updated_items.append(item.model_copy(update=updates))

        summary["tie_breaker_used"] = True
        summary["tie_breaker_model"] = model_id
        summary["tie_breaker_notes"] = " | ".join(notes)
        return updated_items, summary
    except Exception as exc:
        logger.warning("OpenAI Vision tie-breaker skipped: %s", exc)
        summary["tie_breaker_used"] = False
        summary["tie_breaker_error"] = str(exc)[:180]
        return refined_items, summary


def extract_structured_batch_with_openai_vision_last_resort(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
) -> Tuple[List[str], List[DosingItem]]:
    """Last-resort gpt-4.1 Vision OCR; only called when Gemini, VLM, and local CV OCR all fail."""
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    model_id = (os.getenv("OPENAI_VISION_MODEL") or "gpt-4.1").strip()
    timeout_s = float(os.getenv("OPENAI_CLINICAL_TIMEOUT_SECONDS", "20"))
    client = OpenAI(api_key=api_key, timeout=timeout_s, max_retries=0)
    content_parts: List[Dict[str, Any]] = _openai_image_parts(image_bytes, extra_frames=extra_frames)
    content_parts.append(
        {
            "type": "text",
            "text": (
                build_vision_prompt()
                + '\nReturn ONLY valid JSON matching {"items": [{"raw_ocr_line": "...", "normalized": {...}}]}.'
            ),
        }
    )
    resp = client.chat.completions.create(
        model=model_id,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content_parts}],  # type: ignore[list-item]
    )
    payload = json.loads((resp.choices[0].message.content or "{}").strip())
    batch = PrescriptionBatch.model_validate(payload)
    lines = [entry.raw_ocr_line.strip() for entry in batch.items if entry.raw_ocr_line.strip()]
    items = [_coerce_extracted_line(entry) for entry in batch.items]
    return lines, items


def _run_parallel_pixel_ocr(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
    pre_ocr_lines: Optional[List[str]] = None,
) -> Tuple[List[str], List[DosingItem], str]:
    """Independent pixel-first Vision/OCR path run concurrently with Gemini Vision (never sees Gemini output)."""
    if has_vlm_fallback_configured():
        try:
            v_lines, v_items = extract_structured_batch_with_vlm_fallback(image_bytes, extra_frames=extra_frames)
            if v_lines or v_items:
                return v_lines, v_items, "vlm_pixel"
        except Exception:
            pass
    try:
        raw, cv_eng = extract_lines_with_local_cv(
            image_bytes, extra_frames=extra_frames, pre_ocr_lines=pre_ocr_lines
        )
        pixel_lines = filter_and_group_rx_lines(raw)
        if not pixel_lines:
            return [], [], cv_eng
        if get_adaption_endpoints():
            try:
                adp_items, adp_eng = process_prescription_lines(pixel_lines, allow_fallback=False)
                return pixel_lines, adp_items, f"{cv_eng}+{adp_eng}"
            except Exception:
                pass
        return pixel_lines, [parse_line_with_rules(ln) for ln in pixel_lines], f"{cv_eng}+rules"
    except Exception:
        return [], [], "none"


def extract_and_cross_verify(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    extra_frames: Optional[List[bytes]] = None,
    patient_note: Optional[str] = None,
    reject_unreadable: bool = False,
    allow_cloud_ai: bool = True,
    pre_readability: Optional[Dict[str, Any]] = None,
    pre_redacted: Optional[Tuple[bytes, Dict[str, Any]]] = None,
) -> Tuple[List[str], List[DosingItem], str, Dict[str, Any]]:
    """Run Blur/PII guard + true independent Dual-Vision Cross-Check (or 100% local privacy mode)."""
    readability = pre_readability or assess_image_readability(image_bytes)
    if reject_unreadable and not readability["readable"]:
        raise ValueError("; ".join(readability["issues"]) or "Image failed readability check.")

    if pre_redacted is not None:
        redacted_bytes, raw_pii_meta = pre_redacted
        pii_meta = dict(raw_pii_meta)
    else:
        redacted_bytes, pii_meta = redact_prescription_pii(
            image_bytes,
            run_box_ocr=(not readability["is_blank"] and min(readability["width"], readability["height"]) >= 120),
        )
    pre_ocr_lines = pii_meta.pop("cached_ocr_lines", None)
    pii_report = pii_meta

    if not allow_cloud_ai:
        raw_ocr_lines, cv_engine = extract_lines_with_local_cv(
            redacted_bytes, extra_frames=extra_frames, pre_ocr_lines=pre_ocr_lines
        )
        local_lines = filter_and_group_rx_lines(raw_ocr_lines)
        local_items = [parse_line_with_rules(ln) for ln in local_lines]
        checked_items, safety_warnings = run_clinical_safety_checks(local_items)
        return local_lines, checked_items, f"{cv_engine}+rules_local_only", {
            "mode": "local_only_privacy_mode",
            "overall_status": "local_only_verified" if local_lines else "no_lines",
            "dual_vision_independent": False,
            "cloud_ai_blocked_by_consent": True,
            "readability": readability,
            "pii_redaction": pii_report,
            "matched_count": len(checked_items),
            "mismatch_count": 0,
            "web_enriched_count": 0,
            "safety_warnings": safety_warnings,
            "safety_warning_count": len(safety_warnings),
            "items": [
                {
                    "raw_line": it.raw_line,
                    "medicine_name": it.medicine_name,
                    "match_status": "local_only",
                    "mismatches": [],
                }
                for it in checked_items
            ],
        }

    gemini_exc: Optional[Exception] = None
    lines: List[str] = []
    gemini_items: List[DosingItem] = []
    pixel_lines: List[str] = []
    pixel_items: List[DosingItem] = []
    pixel_engine = "none"
    has_adaption = bool(get_adaption_endpoints())

    # True Dual-Path Vision: Path A (Gemini Vision) + Path B (Independent Pixel VLM/CV+Adaption)
    run_parallel_px = (not readability["is_blank"]) and min(readability["width"], readability["height"]) >= 120
    try:
        if run_parallel_px:
            with ThreadPoolExecutor(max_workers=2) as pool:
                gem_fut = pool.submit(extract_structured_batch_with_gemini, redacted_bytes, extra_frames)
                px_fut = pool.submit(_run_parallel_pixel_ocr, redacted_bytes, extra_frames, pre_ocr_lines)
                lines, gemini_items = gem_fut.result()
                pixel_lines, pixel_items, pixel_engine = px_fut.result()
        else:
            lines, gemini_items = extract_structured_batch_with_gemini(redacted_bytes, extra_frames=extra_frames)
    except Exception as exc:
        gemini_exc = exc
        logger.warning("Gemini Vision OCR unavailable (%s); checking VLM / local CV OCR.", ocr_pipeline._format_gemini_error(exc))

    if gemini_exc is not None and has_vlm_fallback_configured():
        try:
            lines, vlm_items = extract_structured_batch_with_vlm_fallback(redacted_bytes, extra_frames=extra_frames)
            if lines:
                if has_adaption:
                    adaption_items, engine = process_prescription_lines(lines)
                    refined_items, summary = cross_verify_items(adaption_items, vlm_items)
                    refined_items, web_cnt, safety_warnings = _finalize_verified_items(refined_items)
                    summary["web_enriched_count"] = web_cnt
                    summary["safety_warnings"] = safety_warnings
                    summary["safety_warning_count"] = len(safety_warnings)
                    summary["fallback_reason"] = ocr_pipeline._format_gemini_error(gemini_exc)
                    summary["readability"] = readability
                    summary["pii_redaction"] = pii_report
                    return lines, refined_items, f"{engine}+vlm_cross_verified", summary
                enriched_items, web_cnt, safety_warnings = _finalize_verified_items(vlm_items)
                return lines, enriched_items, "vlm_fallback", {
                    "mode": "vlm_fallback",
                    "overall_status": "vlm_fallback",
                    "fallback_reason": ocr_pipeline._format_gemini_error(gemini_exc),
                    "readability": readability,
                    "pii_redaction": pii_report,
                    "matched_count": len(enriched_items),
                    "mismatch_count": 0,
                    "web_enriched_count": web_cnt,
                    "safety_warnings": safety_warnings,
                    "safety_warning_count": len(safety_warnings),
                    "items": [
                        {"raw_line": it.raw_line, "medicine_name": it.medicine_name, "match_status": "vlm_fallback", "mismatches": []}
                        for it in enriched_items
                    ],
                }
        except Exception as vlm_exc:
            logger.warning("VLM OCR fallback failed: %s", vlm_exc)

    if gemini_exc is not None:
        raw_ocr_lines: List[str] = []
        cv_engine = "local_cv"
        try:
            raw_ocr_lines, cv_engine = extract_lines_with_local_cv(
                redacted_bytes, extra_frames=extra_frames, pre_ocr_lines=pre_ocr_lines
            )
            lines = filter_and_group_rx_lines(raw_ocr_lines)
        except Exception as local_exc:
            logger.warning("Local CV OCR unavailable: %s", local_exc)
            lines = []

        if not lines:
            if (os.getenv("OPENAI_API_KEY") or "").strip():
                try:
                    lines, oa_items = extract_structured_batch_with_openai_vision_last_resort(
                        redacted_bytes, extra_frames=extra_frames
                    )
                    if lines:
                        enriched_items, web_cnt, safety_warnings = _finalize_verified_items(oa_items)
                        return lines, enriched_items, "openai_vision_last_resort", {
                            "mode": "openai_vision_last_resort",
                            "overall_status": "openai_last_resort_ocr",
                            "fallback_reason": ocr_pipeline._format_gemini_error(gemini_exc),
                            "readability": readability,
                            "pii_redaction": pii_report,
                            "matched_count": len(enriched_items),
                            "mismatch_count": 0,
                            "web_enriched_count": web_cnt,
                            "safety_warnings": safety_warnings,
                            "safety_warning_count": len(safety_warnings),
                            "items": [
                                {"raw_line": it.raw_line, "medicine_name": it.medicine_name, "match_status": "openai_last_resort", "mismatches": []}
                                for it in enriched_items
                            ],
                        }
                except Exception as oa_exc:
                    logger.warning("OpenAI Vision last-resort OCR failed: %s", oa_exc)
            raise RuntimeError(ocr_pipeline._format_gemini_error(gemini_exc)) from gemini_exc

        if has_adaption:
            adaption_items, _ = process_prescription_lines(lines)
            parsed_items = adaption_items
            engine_label = f"{cv_engine}+adaption"
        else:
            parsed_items = [parse_line_with_rules(line) for line in lines]
            engine_label = f"{cv_engine}+rules"

        enriched_items, web_cnt, safety_warnings = _finalize_verified_items(parsed_items)
        summary = {
            "mode": engine_label,
            "overall_status": "local_ocr_fallback",
            "cv_engine": cv_engine,
            "fallback_reason": ocr_pipeline._format_gemini_error(gemini_exc),
            "readability": readability,
            "pii_redaction": pii_report,
            "matched_count": len(enriched_items),
            "mismatch_count": 0,
            "web_enriched_count": web_cnt,
            "safety_warnings": safety_warnings,
            "safety_warning_count": len(safety_warnings),
            "items": [
                {
                    "raw_line": it.raw_line,
                    "medicine_name": it.medicine_name,
                    "match_status": "local_ocr_fallback",
                    "mismatches": [],
                }
                for it in enriched_items
            ],
        }
        return lines, enriched_items, engine_label, summary

    if not lines and not gemini_items:
        return [], [], "none", {
            "mode": "none",
            "overall_status": "no_lines",
            "readability": readability,
            "pii_redaction": pii_report,
            "matched_count": 0,
            "mismatch_count": 0,
            "web_enriched_count": 0,
            "safety_warnings": [],
            "safety_warning_count": 0,
            "items": [],
        }

    # Independent pixel-to-pixel comparison (Path B saw pixels independently of Gemini Vision)
    gemini_items, pixel_report = cross_verify_pixel_paths(
        gemini_items,
        pixel_lines,
        pixel_engine,
        pixel_items_override=pixel_items if pixel_items else None,
    )

    # When Path B is an independent VLM or Adaption-on-pixel-OCR, run full dual-vision cross-verification
    if pixel_items and (pixel_engine == "vlm_pixel" or "+adaption" in pixel_engine):
        refined_items, summary = cross_verify_items(pixel_items, gemini_items)
        summary["dual_vision_independent"] = True
        summary["pixel_cross_check"] = pixel_report
        if pixel_report.get("status") == "disagreement_detected" and summary.get("mismatch_count", 0) == 0:
            summary["mismatch_count"] = (
                len(pixel_report.get("pixel_disagreements") or [])
                + len(pixel_report.get("missed_by_vision") or [])
                + len(pixel_report.get("unmatched_vision_items") or [])
            )
            summary["overall_status"] = "mismatch_detected"
        if summary.get("mismatch_count", 0) > 0:
            refined_items, summary = resolve_disagreement_with_openai_vision(
                redacted_bytes, refined_items, summary, extra_frames=extra_frames
            )
        refined_items, web_cnt, safety_warnings = _finalize_verified_items(refined_items)
        summary["web_enriched_count"] = web_cnt
        summary["safety_warnings"] = safety_warnings
        summary["safety_warning_count"] = len(safety_warnings)
        summary["readability"] = readability
        summary["pii_redaction"] = pii_report
        engine_suffix = "+openai_tiebreaker" if summary.get("tie_breaker_used") else ""
        return lines, refined_items, f"{pixel_engine}+gemini_dual_vision{engine_suffix}", summary

    if has_adaption:
        try:
            adaption_items, engine = process_prescription_lines(lines, allow_fallback=False)
            refined_items, summary = cross_verify_items(adaption_items, gemini_items)
            summary["dual_vision_independent"] = False
            if summary.get("mismatch_count", 0) > 0:
                refined_items, summary = resolve_disagreement_with_openai_vision(
                    redacted_bytes, refined_items, summary, extra_frames=extra_frames
                )
            refined_items, web_cnt, safety_warnings = _finalize_verified_items(refined_items)
            summary["web_enriched_count"] = web_cnt
            summary["safety_warnings"] = safety_warnings
            summary["safety_warning_count"] = len(safety_warnings)
            summary["readability"] = readability
            summary["pii_redaction"] = pii_report
            summary["pixel_cross_check"] = pixel_report
            engine_suffix = "+openai_tiebreaker" if summary.get("tie_breaker_used") else ""
            return lines, refined_items, f"{engine}+gemini_cross_verified{engine_suffix}", summary
        except Exception as adp_exc:
            logger.warning("Adaption cross-verification skipped (%s); using Gemini Vision result directly.", adp_exc)

    enriched_items, web_cnt, safety_warnings = _finalize_verified_items(gemini_items)
    px_mismatch_cnt = (
        len(pixel_report.get("pixel_disagreements") or [])
        + len(pixel_report.get("missed_by_vision") or [])
        + len(pixel_report.get("unmatched_vision_items") or [])
    )
    has_pixel_path = bool(pixel_lines) and pixel_report.get("status") not in ("skipped", "no_pixel_lines")
    summary = {
        "mode": "dual_vision_pixel_cv" if has_pixel_path else ("gemini_vision_with_web_lookup" if web_cnt else "gemini_vision_only"),
        "overall_status": "mismatch_detected" if px_mismatch_cnt > 0 else ("dual_pixel_verified" if has_pixel_path else "single_engine"),
        "dual_vision_independent": has_pixel_path,
        "readability": readability,
        "pii_redaction": pii_report,
        "pixel_cross_check": pixel_report,
        "matched_count": max(0, len(enriched_items) - len(pixel_report.get("pixel_disagreements") or [])),
        "mismatch_count": px_mismatch_cnt,
        "web_enriched_count": web_cnt,
        "safety_warnings": safety_warnings,
        "safety_warning_count": len(safety_warnings),
        "items": [
            {
                "raw_line": it.raw_line,
                "medicine_name": it.medicine_name,
                "match_status": "mismatch" if it.needs_pharmacist_review and px_mismatch_cnt > 0 else ("dual_pixel_verified" if has_pixel_path else "single_engine"),
                "mismatches": [],
            }
            for it in enriched_items
        ],
    }
    if px_mismatch_cnt > 0:
        enriched_items, summary = resolve_disagreement_with_openai_vision(
            redacted_bytes, enriched_items, summary, extra_frames=extra_frames
        )
    engine_label = f"{pixel_engine}+gemini_dual_vision" if has_pixel_path else ("gemini_vision+web_lookup" if web_cnt else "gemini_vision")
    return lines, enriched_items, engine_label, summary


def format_adaption_training_row(item: DosingItem) -> Dict[str, Any]:
    """Format a verified DosingItem with deterministic review label into Adaption messages JSONL."""
    target = {
        "medicine_name": item.medicine_name,
        "dosage_form": item.dosage_form,
        "pill_color": item.pill_color,
        "pill_shape": item.pill_shape,
        "morning_count": item.morning_count,
        "afternoon_count": item.afternoon_count,
        "night_count": item.night_count,
        "food_timing": item.food_timing,
        "duration_days": item.duration_days,
        "needs_pharmacist_review": compute_needs_pharmacist_review(item),
    }
    return {
        "messages": [
            {"role": "user", "content": build_adaption_prompt(item.raw_line.strip())},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ]
    }


def append_verified_items_to_dataset(
    items: List[DosingItem],
    dataset_path: Optional[str] = None,
) -> int:
    """Append pharmacist-verified OCR items into medchitra_real.jsonl for Adaption retraining."""
    target_path = dataset_path or os.path.join(get_dataset_dir(), "medchitra_real.jsonl")
    rows_to_write = []
    for item in items:
        if item.raw_line and item.raw_line.strip():
            rows_to_write.append(format_adaption_training_row(item))
    if not rows_to_write:
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    with open(target_path, "a", encoding="utf-8") as fh:
        for row in rows_to_write:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows_to_write)
