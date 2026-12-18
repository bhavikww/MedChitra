"""Prescription image quality/blur gate, PII redaction, dual-path OCR & rule/LLM normalization."""

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from io import BytesIO
from typing import Any, Dict, List, Literal, Optional, Tuple

import httpx
from google import genai
from google.genai import types
from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel

import drug_catalog
from schemas import DosingItem, WeekdayCode

logger = logging.getLogger("medchitra")

_RAPIDOCR_ENGINE: Any = None
_PILL_LOOKUP_CACHE: Dict[str, Tuple[str, str]] = {}
_GENAI_CLIENTS: Dict[str, genai.Client] = {}
_HTTPX_CLIENT: Optional[httpx.Client] = None

# Retained for offline fallback compatibility alongside SQLite FTS5 catalog
COMMON_MEDICINE_APPEARANCE: Dict[str, Tuple[str, str]] = {
    "dolo": ("white", "oval"),
    "paracetamol": ("white", "oval"),
    "acetaminophen": ("white", "oval"),
    "crocin": ("white", "round"),
    "calpol": ("white", "round"),
    "omez": ("orange", "capsule"),
    "omeprazole": ("orange", "capsule"),
    "pan-d": ("yellow", "capsule"),
    "pantoprazole": ("yellow", "oval"),
    "cetirizine": ("white", "round"),
    "digoxin": ("white", "round"),
    "azithromycin": ("white", "oval"),
    "amoxicillin": ("red", "capsule"),
    "augmentin": ("white", "oval"),
    "metformin": ("white", "oval"),
    "atorvastatin": ("white", "oval"),
    "amlodipine": ("white", "round"),
    "aspirin": ("white", "round"),
    "ecosprin": ("yellow", "round"),
    "zincovit": ("green", "oval"),
    "shelcal": ("white", "oval"),
    "allegra": ("red", "oval"),
    "montair": ("yellow", "round"),
    "montelukast": ("yellow", "round"),
    "thyronorm": ("white", "round"),
}

VALID_PILL_COLORS = {"white", "yellow", "red", "blue", "green", "orange", "brown", "other"}
VALID_PILL_SHAPES = {"round", "oval", "capsule", "other"}
VALID_DOSAGE_FORMS = {"tablet", "capsule", "syrup", "drops", "injection", "inhaler", "other"}

COLOR_ALIASES = {
    "off-white": "white",
    "off white": "white",
    "ivory": "white",
    "cream": "white",
    "silver": "white",
    "pink": "red",
    "maroon": "red",
    "crimson": "red",
    "rose": "red",
    "peach": "orange",
    "amber": "orange",
    "coral": "orange",
    "gold": "yellow",
    "tan": "brown",
    "beige": "brown",
    "purple": "blue",
    "violet": "blue",
    "indigo": "blue",
    "teal": "green",
    "mint": "green",
}

SHAPE_ALIASES = {
    "circular": "round",
    "circle": "round",
    "disc": "round",
    "oblong": "oval",
    "elliptical": "oval",
    "ellipse": "oval",
    "caplet": "oval",
    "diamond": "oval",
}

VISION_PROMPT = """You are a medical prescription OCR & normalization engine trained on diverse Indian, US, UK, and Latin handwritten prescriptions.
Extract every medication line from this prescription image (ignoring clinic headers, doctor signatures, patient demographics, and refills).
For each medication (merging multi-line instructions for the same drug into one entry), return:
1. raw_ocr_line: exact text/shorthand as written (preserve BF/AF, AC/PC, 1-0-1, 1 --- 1, 1 dd 1 tablet, OD/BD/TDS/QID/HS, q8h/q12h, PO, gtt, puffs, 1/2 tab, 5 mL, weekly, SOS/PRN, x 5/7, x 3d, etc.).
2. normalized: strict JSON following these rules:
- Food timing: BF / AC / empty stomach -> before_food; AF / PC -> after_food; with food / with meals -> with_food; unstated -> unknown.
- Frequency & shorthand:
  * Dash dosing: 1-0-1 or 1 --- 1 -> M=1, A=0, N=1; 1-1-1 -> M=1, A=1, N=1; 1-0-0-1 -> M=1, A=0, N=1.
  * Indian/Latin/US shorthand: OD / qd / q24h / 1 dd 1 -> M=1, A=0, N=0; BD / BID / q12h -> M=1, A=0, N=1; TDS / TID / q8h -> M=1, A=1, N=1; QID / q6h -> M=1, A=1, N=2; HS / qhs / nocte -> M=0, A=0, N=1.
  * Roman numerals: i = 1, ii = 2, iii = 3; fractions like 1/2 = 0.5.
- Duration: x 5/7 or x 5d -> 5; x 2 wks -> 14; da no. 7 -> 7; Day 1..Day N -> N; unstated -> null.
- Appearance: Use "unknown" for pill_color/pill_shape if not visibly specified; "liquid" for syrups/drops.
- Set needs_pharmacist_review = true for: syrups/drops/mL volumes, injections/IV/IM/stat, inhalers, tapering/multi-day/weekly regimens, fractional (0.5) doses, SOS/PRN, illegible handwriting, missing duration/food timing, or non-standard dosing.
If the image has no medications (e.g., lab report or certificate), return an empty items list."""


class Medication10Field(BaseModel):
    medicine_name: str
    dosage_form: str
    pill_color: str
    pill_shape: str
    morning_count: float
    afternoon_count: float
    night_count: float
    food_timing: str
    duration_days: Optional[int]
    needs_pharmacist_review: bool


class ExtractedLine(BaseModel):
    raw_ocr_line: str
    normalized: Medication10Field


class PrescriptionBatch(BaseModel):
    items: List[ExtractedLine]


def _get_genai_client(api_key: str) -> genai.Client:
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    client = _GENAI_CLIENTS.get(api_key)
    if client is None:
        client = genai.Client(api_key=api_key)
        if len(_GENAI_CLIENTS) >= 8:
            _GENAI_CLIENTS.clear()
        _GENAI_CLIENTS[api_key] = client
    return client


def _get_http_client() -> httpx.Client:
    global _HTTPX_CLIENT
    if _HTTPX_CLIENT is None or _HTTPX_CLIENT.is_closed:
        _HTTPX_CLIENT = httpx.Client(timeout=2.5, follow_redirects=True)
    return _HTTPX_CLIENT


def assess_image_readability(
    image_bytes: bytes,
    blur_threshold: float = 55.0,
    min_width: int = 240,
    min_height: int = 160,
    min_contrast_std: float = 12.0,
) -> Dict[str, Any]:
    """Fast (<100ms) OpenCV Laplacian blur, contrast, blank, and resolution gate."""
    t0 = time.perf_counter()
    import numpy as np  # type: ignore

    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    arr = np.array(img)

    try:
        import cv2  # type: ignore

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast_std = float(np.std(gray))
    except Exception:
        gray_arr = np.mean(arr, axis=2)
        gx = np.diff(gray_arr, axis=1)
        gy = np.diff(gray_arr, axis=0)
        blur_score = float(np.var(gx) + np.var(gy))
        contrast_std = float(np.std(gray_arr))

    is_blank = contrast_std < 1.5
    is_low_res = w < min_width or h < min_height
    is_blurry = (not is_blank) and (blur_score < blur_threshold) and (w >= min_width and h >= min_height)
    is_low_contrast = (not is_blank) and (contrast_std < min_contrast_std)

    issues: List[str] = []
    if is_blank:
        issues.append("Image appears blank or uniform (no readable ink).")
    if is_low_res:
        issues.append(f"Low resolution ({w}x{h}); recommend >= {min_width}x{min_height}px.")
    if is_blurry:
        issues.append(f"Blurry image (Laplacian variance={blur_score:.1f} < {blur_threshold}). Hold camera steady.")
    if is_low_contrast:
        issues.append(f"Low contrast (std={contrast_std:.1f}); improve lighting.")

    readable = not (is_blank or is_blurry)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "readable": readable,
        "is_blank": is_blank,
        "is_blurry": is_blurry,
        "is_low_res": is_low_res,
        "is_low_contrast": is_low_contrast,
        "blur_score": round(blur_score, 2),
        "contrast_score": round(contrast_std, 2),
        "width": w,
        "height": h,
        "issues": issues,
        "latency_ms": latency_ms,
    }


_PII_KEY_RE = re.compile(
    r"\b(patient\s*name|name|pt\.?\s*name|dob|d\.o\.b|age\s*/?\s*sex|phone|ph\.?|mob\.?|mobile|tel\.?|"
    r"address|uhid|mrn|ip\s*no|op\s*no|guardian|s/o|w/o|d/o)\b",
    re.IGNORECASE,
)
_PII_VALUE_RE = re.compile(
    r"(?:\+?\d[\d\-\s]{8,}\d|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})",
    re.IGNORECASE,
)


def redact_prescription_pii(
    image_bytes: bytes,
    run_box_ocr: bool = True,
) -> Tuple[bytes, Dict[str, Any]]:
    """Mask patient demographics/phone/address boxes before external Vision API calls."""
    t0 = time.perf_counter()
    rgb = _prepare_rgb_image(image_bytes, enhance_handwriting=False)
    w, h = rgb.size
    if w < 120 or h < 120:
        return image_bytes, {"redacted_boxes": 0, "header_masked": False, "latency_ms": 0.0}

    import numpy as np  # type: ignore

    arr = np.array(rgb)
    masked_count = 0
    header_masked = False
    rx_anchor_y: Optional[int] = None
    pii_y_max = 0
    candidate_lines: List[Tuple[int, str]] = []

    if run_box_ocr:
        try:
            engine = _get_rapidocr_engine()
            result, _ = engine(arr)
            for det in result or []:
                if len(det) < 2:
                    continue
                box, text = det[0], str(det[1] or "").strip()
                if not text:
                    continue
                ys = [int(pt[1]) for pt in box]
                xs = [int(pt[0]) for pt in box]
                y1, y2 = max(0, min(ys) - 4), min(h, max(ys) + 4)
                x1, x2 = max(0, min(xs) - 4), min(w, max(xs) + 4)

                if re.match(r"^\s*rx\b", text, re.IGNORECASE) and rx_anchor_y is None:
                    rx_anchor_y = y1
                    candidate_lines.append((y1, text))
                    continue

                if _PII_KEY_RE.search(text) or _PII_VALUE_RE.search(text):
                    # Mask full line across if it's in the top 45% demographic band, otherwise exact bbox
                    if y2 <= int(h * 0.45):
                        arr[y1:y2, 0:w] = 18
                        pii_y_max = max(pii_y_max, y2)
                    else:
                        arr[y1:y2, x1:x2] = 18
                    masked_count += 1
                else:
                    candidate_lines.append((y1, text))
        except Exception:
            pass

    # If patient metadata sat right above "Rx:", mask up to Rx anchor safely
    if rx_anchor_y is not None and pii_y_max > 0 and pii_y_max < rx_anchor_y <= int(h * 0.42):
        arr[0:pii_y_max, 0:w] = 18
        header_masked = True

    safe_cached_lines = [txt for y_pos, txt in candidate_lines if y_pos >= pii_y_max]

    if masked_count == 0 and not header_masked:
        return image_bytes, {
            "redacted_boxes": 0,
            "header_masked": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cached_ocr_lines": safe_cached_lines,
        }

    out_img = Image.fromarray(arr)
    buf = BytesIO()
    out_img.save(buf, format="JPEG", quality=93)
    return buf.getvalue(), {
        "redacted_boxes": masked_count,
        "header_masked": header_masked,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "cached_ocr_lines": safe_cached_lines,
    }


def get_dataset_dir() -> str:
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
    return os.getenv("MEDCHITRA_DATASET_DIR", default_dir)


def build_vision_prompt(max_examples: int = 6) -> str:
    """Append curated + pharmacist-verified few-shot examples to VISION_PROMPT (active learning)."""
    examples: List[Dict[str, Any]] = []
    seed_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "rx_fewshot_seed.jsonl")
    if os.path.isfile(seed_path):
        try:
            with open(seed_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        examples.append(json.loads(line))
        except Exception:
            pass

    real_path = os.path.join(get_dataset_dir(), "medchitra_real.jsonl")
    if os.path.isfile(real_path):
        try:
            recent_real: List[Dict[str, Any]] = []
            with open(real_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        recent_real.append(json.loads(line))
            examples = recent_real[-2:] + examples
        except Exception:
            pass

    selected: List[str] = []
    for ex in examples[:max_examples]:
        msgs = ex.get("messages") or []
        if len(msgs) >= 2:
            raw_line = str(msgs[0].get("content", "")).split("Line:")[-1].strip()
            target_json = str(msgs[1].get("content", "")).strip()
            if raw_line and target_json:
                selected.append(f"- Line: {raw_line}\n  JSON: {target_json}")
        elif ex.get("raw_ocr_line") and ex.get("normalized"):
            raw_line = str(ex["raw_ocr_line"]).strip()
            target_json = json.dumps(ex["normalized"], ensure_ascii=False)
            selected.append(f"- Line: {raw_line}\n  JSON: {target_json}")

    if not selected:
        return VISION_PROMPT
    return (
        VISION_PROMPT
        + "\n\nReference examples:\n"
        + "\n".join(selected)
    )


def _prepare_rgb_image(image_bytes: bytes, enhance_handwriting: bool = True) -> Image.Image:
    """Normalize EXIF/alpha/palette modes, cap size <=1600px, and sharpen faint handwritten ink."""
    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[3])
    elif img.mode != "RGB":
        rgb = img.convert("RGB")
    else:
        rgb = img

    max_dim = max(rgb.size)
    if max_dim > 1600:
        scale = 1600.0 / float(max_dim)
        rgb = rgb.resize(
            (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))),
            Image.Resampling.LANCZOS,
        )

    if enhance_handwriting and min(rgb.size) >= 64:
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))
    return rgb


def _prepare_image_part(image_bytes: bytes, enhance_handwriting: bool = True) -> types.Part:
    """Normalize image bytes to RGB JPEG Part for Gemini Vision."""
    rgb = _prepare_rgb_image(image_bytes, enhance_handwriting=enhance_handwriting)
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def _normalize_color(val: str) -> str:
    cleaned = (val or "").strip().lower()
    if cleaned in VALID_PILL_COLORS:
        return cleaned
    return COLOR_ALIASES.get(cleaned, "other")


def _normalize_shape(val: str) -> str:
    cleaned = (val or "").strip().lower()
    if cleaned in VALID_PILL_SHAPES:
        return cleaned
    return SHAPE_ALIASES.get(cleaned, "other")


def _coerce_slot_count(raw_val: float) -> Tuple[int, int, int, bool]:
    """Convert float dose counts into (slot_count, dose_numerator, dose_denominator, fractional_review)."""
    if raw_val <= 0:
        return 0, 1, 1, False
    if abs(raw_val - 0.5) < 0.05:
        return 1, 1, 2, True
    if abs(raw_val - 0.25) < 0.05:
        return 1, 1, 4, True
    if abs(raw_val - round(raw_val)) > 0.05:
        return max(1, int(round(raw_val))), 1, 1, True
    return int(round(raw_val)), 1, 1, False


def _detect_special_schedule(raw_line: str) -> Tuple[str, List[WeekdayCode], Optional[float], bool]:
    low = (raw_line or "").lower()
    ml_val: Optional[float] = None
    ml_m = re.search(r"\b(\d+(?:\.\d+)?)\s*ml\b", low)
    if ml_m:
        try:
            ml_val = float(ml_m.group(1))
        except ValueError:
            ml_val = None

    weekly_days: List[WeekdayCode] = []
    day_aliases: List[Tuple[str, WeekdayCode]] = [
        ("monday", "mon"), ("mon", "mon"),
        ("tuesday", "tue"), ("tue", "tue"),
        ("wednesday", "wed"), ("wed", "wed"),
        ("thursday", "thu"), ("thu", "thu"),
        ("friday", "fri"), ("fri", "fri"),
        ("saturday", "sat"), ("sat", "sat"),
        ("sunday", "sun"), ("sun", "sun"),
    ]
    for tok, code in day_aliases:
        if re.search(rf"\b{tok}\b", low) and code not in weekly_days:
            weekly_days.append(code)

    freq = "daily"
    extra_review = False
    if re.search(r"\b(weekly|once\s+a\s+week|qwk|every\s+(?:mon|tue|wed|thu|fri|sat|sun))\b", low):
        freq = "weekly_days"
        if not weekly_days:
            weekly_days = ["mon"]
        extra_review = True
    elif re.search(r"\b(sos|prn|as\s+needed|when\s+required)\b", low):
        freq = "prn_sos"
        extra_review = True
    elif re.search(r"\b(taper|day\s*2)\b", low):
        freq = "taper"
        extra_review = True

    if ml_val is not None:
        extra_review = True
    return freq, weekly_days, ml_val, extra_review


def _coerce_extracted_line(entry: ExtractedLine) -> DosingItem:
    n = entry.normalized
    raw_line = entry.raw_ocr_line.strip()
    m_cnt, m_num, m_den, m_frac = _coerce_slot_count(n.morning_count)
    a_cnt, a_num, a_den, a_frac = _coerce_slot_count(n.afternoon_count)
    e_cnt, e_num, e_den, e_frac = _coerce_slot_count(float(getattr(n, "evening_count", 0.0) or 0.0))
    n_cnt, n_num, n_den, n_frac = _coerce_slot_count(n.night_count)
    dose_num, dose_den = 1, 1
    for f_flag, f_num, f_den in (
        (m_frac, m_num, m_den),
        (a_frac, a_num, a_den),
        (e_frac, e_num, e_den),
        (n_frac, n_num, n_den),
    ):
        if f_flag and f_den > 1:
            dose_num, dose_den = f_num, f_den
            break

    freq_type, weekly_days, ml_val, special_rev = _detect_special_schedule(raw_line)

    raw_food = (n.food_timing or "").strip().lower()
    food_val = raw_food if raw_food in ("before_food", "after_food", "with_food", "any_time", "empty_stomach") else "any_time"
    raw_form = (n.dosage_form or "").strip().lower()
    form_val = raw_form if raw_form in VALID_DOSAGE_FORMS else "other"

    dur_val = n.duration_days if (n.duration_days is None or n.duration_days > 0) else None
    if raw_line:
        rule_hint = parse_line_with_rules(raw_line)
        if rule_hint.dose_denominator > 1:
            dose_num, dose_den = rule_hint.dose_numerator, rule_hint.dose_denominator
            m_cnt, a_cnt, e_cnt, n_cnt = (
                rule_hint.morning_count,
                rule_hint.afternoon_count,
                rule_hint.evening_count,
                rule_hint.night_count,
            )
        if e_cnt == 0 and rule_hint.evening_count > 0:
            e_cnt = rule_hint.evening_count
        if ml_val is None and rule_hint.dose_amount_ml is not None:
            ml_val = rule_hint.dose_amount_ml
        if dur_val is None and rule_hint.duration_days is not None:
            dur_val = rule_hint.duration_days
        if rule_hint.food_timing == "empty_stomach" and food_val == "before_food":
            food_val = "empty_stomach"
        elif food_val == "any_time" and rule_hint.food_timing != "any_time":
            food_val = rule_hint.food_timing

    item = DosingItem(
        raw_line=raw_line,
        medicine_name=n.medicine_name.strip() or raw_line,
        dosage_form=form_val,  # type: ignore[arg-type]
        pill_color=_normalize_color(n.pill_color),  # type: ignore[arg-type]
        pill_shape=_normalize_shape(n.pill_shape),  # type: ignore[arg-type]
        morning_count=m_cnt,
        afternoon_count=a_cnt,
        evening_count=e_cnt,
        night_count=n_cnt,
        dose_numerator=dose_num,
        dose_denominator=dose_den,
        dose_amount_ml=ml_val,
        frequency_type=freq_type,  # type: ignore[arg-type]
        weekly_days=weekly_days,
        food_timing=food_val,  # type: ignore[arg-type]
        duration_days=dur_val,
        needs_pharmacist_review=n.needs_pharmacist_review,
    )
    high_risk_form = form_val in ("syrup", "drops", "injection", "inhaler")
    item.needs_pharmacist_review = bool(
        n.needs_pharmacist_review
        or m_frac
        or a_frac
        or e_frac
        or n_frac
        or high_risk_form
        or special_rev
        or compute_needs_pharmacist_review(item)
    )
    return item


def build_adaption_prompt(raw_line: str) -> str:
    return (
        "Extract structured dosing JSON from this prescription line. "
        "Fields: medicine_name, dosage_form, pill_color, pill_shape, "
        "morning_count, afternoon_count, evening_count, night_count, "
        "food_timing, duration_days, needs_pharmacist_review.\n"
        f"Line: {raw_line}"
    )


def _format_gemini_error(exc: Exception) -> str:
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        if "'quota_limit_value': '0'" in msg or '"quota_limit_value": "0"' in msg:
            return "Gemini API quota is 0 for this project/key (replace GEMINI_API_KEY with an AI Studio key or enable quota)."
        return "Gemini API rate limit exceeded (429 RESOURCE_EXHAUSTED)."
    return msg[:240]


def _extract_color_shape_from_text(text: str) -> Tuple[str, str]:
    low = text.lower()
    color = "other"
    for cand in (
        "white", "yellow", "red", "blue", "green", "orange", "brown",
        "pink", "off-white", "ivory", "cream", "amber", "peach", "purple", "tan",
    ):
        if re.search(rf"\b{re.escape(cand)}\b", low):
            color = _normalize_color(cand)
            break
    shape = "other"
    for cand in ("capsule", "oval", "oblong", "caplet", "round", "circular", "elliptical"):
        if re.search(rf"\b{re.escape(cand)}\b", low):
            shape = _normalize_shape(cand)
            break
    return color, shape


def lookup_pill_appearance_openfda(
    medicine_name: str,
    dosage_form: str,
) -> Tuple[str, str]:
    """Query NIH/FDA OpenFDA public drug label API (no API key needed) for color & shape."""
    base_word = re.sub(r"[^a-zA-Z\-]+", " ", medicine_name).strip().split()
    if not base_word:
        return "other", "other"
    drug_token = base_word[0].lower()
    if len(drug_token) < 4:
        return "other", "other"

    http_client = _get_http_client()
    for field in ("openfda.generic_name", "openfda.brand_name"):
        try:
            r = http_client.get(
                "https://api.fda.gov/drug/label.json",
                params={"search": f"{field}:{drug_token}", "limit": 3},
            )
            if r.status_code != 200:
                continue
            for res in r.json().get("results", []):
                openfda = res.get("openfda", {})
                names = " ".join(openfda.get("generic_name", []) + openfda.get("brand_name", [])).lower()
                if drug_token not in names:
                    continue
                parts = (
                    res.get("how_supplied", [])
                    + res.get("description", [])
                    + res.get("spl_product_data_elements", [])
                )
                c, s = _extract_color_shape_from_text(" ".join(str(p) for p in parts))
                if dosage_form == "capsule" and s == "other":
                    s = "capsule"
                if c != "other" or s != "other":
                    return c, s
        except Exception:
            continue
    return "other", "other"


def lookup_pill_appearance_online(
    medicine_name: str,
    dosage_form: str,
) -> Tuple[str, str]:
    """Look up pill color & shape via FTS5 catalog -> OpenFDA -> Gemini Google Search."""
    cache_key = (medicine_name.lower().strip(), dosage_form)
    if cache_key in _PILL_LOOKUP_CACHE:
        return _PILL_LOOKUP_CACHE[cache_key]

    # 1. Instant offline SQLite FTS5 catalog (<5ms)
    cat = drug_catalog.lookup_drug(medicine_name)
    if cat and (cat["default_color"] != "other" or cat["default_shape"] != "other"):
        res = (cat["default_color"], cat["default_shape"])
        _PILL_LOOKUP_CACHE[cache_key] = res
        return res

    # 2. Legacy dictionary fallback
    low_name = medicine_name.lower()
    for key, (c_col, c_shp) in COMMON_MEDICINE_APPEARANCE.items():
        if key in low_name:
            _PILL_LOOKUP_CACHE[cache_key] = (c_col, c_shp)
            return c_col, c_shp

    # 3. Free NIH/FDA OpenFDA public label lookup
    fda_color, fda_shape = lookup_pill_appearance_openfda(medicine_name, dosage_form)
    if fda_color != "other" or fda_shape != "other":
        if len(_PILL_LOOKUP_CACHE) >= 256:
            _PILL_LOOKUP_CACHE.clear()
        _PILL_LOOKUP_CACHE[cache_key] = (fda_color, fda_shape)
        return fda_color, fda_shape

    # 4. Gemini Search Grounding fallback
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "other", "other"
    client = _get_genai_client(api_key)
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
    prompt = (
        f"Look up the standard physical appearance of the medicine '{medicine_name}' ({dosage_form}). "
        "Reply ONLY with a JSON object containing two keys:\n"
        "- pill_color: one of white, yellow, red, blue, green, orange, brown, other\n"
        "- pill_shape: one of round, oval, capsule, other\n"
        'Example: {"pill_color": "white", "pill_shape": "round"}'
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.0,
        ),
    )
    raw_text = (resp.text or "").strip()
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return "other", "other"
    parsed = json.loads(match.group(0))
    color = _normalize_color(str(parsed.get("pill_color", "other")))
    shape = _normalize_shape(str(parsed.get("pill_shape", "other")))
    if len(_PILL_LOOKUP_CACHE) >= 256:
        _PILL_LOOKUP_CACHE.clear()
    _PILL_LOOKUP_CACHE[cache_key] = (color, shape)
    return color, shape


def _enrich_single_item(item: DosingItem) -> Tuple[DosingItem, bool]:
    needs_color = item.pill_color == "other"
    needs_shape = item.pill_shape == "other" and item.dosage_form in ("tablet", "capsule", "other")
    if not (needs_color or needs_shape):
        return item, False
    try:
        web_color, web_shape = lookup_pill_appearance_online(item.medicine_name, item.dosage_form)
        new_color = web_color if needs_color and web_color != "other" else item.pill_color
        new_shape = web_shape if needs_shape and web_shape != "other" else item.pill_shape
        changed = new_color != item.pill_color or new_shape != item.pill_shape
        return item.model_copy(update={"pill_color": new_color, "pill_shape": new_shape}), changed
    except Exception as exc:
        logger.info("Web pill appearance lookup skipped for %s: %s", item.medicine_name, exc)
        return item, False


def enrich_pill_appearance_via_web(items: List[DosingItem]) -> Tuple[List[DosingItem], int]:
    """Fill missing pill_color / pill_shape gaps concurrently with a tight time budget."""
    if not items:
        return [], 0
    if len(items) == 1:
        it, changed = _enrich_single_item(items[0])
        return [it], (1 if changed else 0)

    enriched: List[DosingItem] = list(items)
    enriched_count = 0
    with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
        results = list(pool.map(_enrich_single_item, items))
    for idx, (it, changed) in enumerate(results):
        enriched[idx] = it
        if changed:
            enriched_count += 1
    return enriched, enriched_count


def _get_macos_ocr_binary() -> Optional[str]:
    if sys.platform != "darwin":
        return None
    bin_path = "/tmp/medchitra_macos_ocr"
    if os.path.isfile(bin_path) and os.access(bin_path, os.X_OK):
        return bin_path
    swift_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "macos_ocr.swift")
    if not os.path.isfile(swift_src):
        return None
    os.makedirs("/tmp/swift-cache", exist_ok=True)
    res = subprocess.run(
        ["swiftc", "-module-cache-path", "/tmp/swift-cache", swift_src, "-o", bin_path],
        capture_output=True,
        text=True,
        timeout=90,
    )
    return bin_path if res.returncode == 0 else None


def has_vlm_fallback_configured() -> bool:
    return bool(os.getenv("VLM_OCR_BASE_URL") and os.getenv("VLM_OCR_MODEL_ID"))


def generate_cv_ocr_frames(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
) -> List[bytes]:
    """Generate multi-pass CV-enhanced frames (RGB, CLAHE/binarized, 2x upscaled) across inputs."""
    frames_out: List[bytes] = []
    raw_inputs = [image_bytes] + list(extra_frames or [])[:3]

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        cv2 = None
        np = None

    for raw in raw_inputs:
        rgb = _prepare_rgb_image(raw, enhance_handwriting=True)
        buf1 = BytesIO()
        rgb.save(buf1, format="JPEG", quality=94)
        frames_out.append(buf1.getvalue())

        if min(rgb.size) < 32:
            continue

        if cv2 is not None and np is not None:
            bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
            _, enc2 = cv2.imencode(".jpg", clahe, [cv2.IMWRITE_JPEG_QUALITY, 94])
            frames_out.append(enc2.tobytes())

            h, w = gray.shape[:2]
            if w < 1100:
                scaled = cv2.resize(clahe, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                binary = cv2.adaptiveThreshold(
                    scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
                )
                _, enc3 = cv2.imencode(".jpg", binary, [cv2.IMWRITE_JPEG_QUALITY, 94])
                frames_out.append(enc3.tobytes())
        else:
            gray_pil = ImageOps.autocontrast(rgb.convert("L"), cutoff=2)
            buf2 = BytesIO()
            gray_pil.save(buf2, format="JPEG", quality=94)
            frames_out.append(buf2.getvalue())
            if rgb.width < 1100:
                up = gray_pil.resize((rgb.width * 2, rgb.height * 2), Image.Resampling.LANCZOS)
                up = up.filter(ImageFilter.SHARPEN)
                buf3 = BytesIO()
                up.save(buf3, format="JPEG", quality=94)
                frames_out.append(buf3.getvalue())

    return frames_out


def _get_rapidocr_engine() -> Any:
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


def _dedupe_ocr_lines(raw_lines: List[str]) -> List[str]:
    seen = set()
    merged: List[str] = []
    for raw in raw_lines:
        cleaned = " ".join(str(raw).split())
        if not cleaned:
            continue
        key = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(cleaned)
    return merged


def extract_lines_with_rapidocr(frame_bytes_list: List[bytes]) -> List[str]:
    """Run cross-platform RapidOCR (ONNX Runtime) across multiple CV frames."""
    import numpy as np  # type: ignore

    engine = _get_rapidocr_engine()
    collected: List[str] = []
    for frame_bytes in frame_bytes_list:
        img = Image.open(BytesIO(frame_bytes)).convert("RGB")
        result, _ = engine(np.array(img))
        for item in result or []:
            if len(item) >= 2 and item[1]:
                collected.append(str(item[1]))
    return _dedupe_ocr_lines(collected)


def extract_lines_with_tesseract(frame_bytes_list: List[bytes]) -> List[str]:
    """Run cross-platform Tesseract CLI OCR across multiple CV frames if installed."""
    tess_bin = shutil.which("tesseract")
    if not tess_bin:
        raise RuntimeError("Tesseract binary is unavailable.")
    collected: List[str] = []
    for frame_bytes in frame_bytes_list:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(frame_bytes)
            tmp_path = tmp.name
        try:
            res = subprocess.run(
                [tess_bin, tmp_path, "stdout", "--psm", "6"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res.returncode == 0 and res.stdout:
                collected.extend(res.stdout.splitlines())
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return _dedupe_ocr_lines(collected)


def extract_lines_with_macos_vision(image_bytes: bytes) -> List[str]:
    """Run native macOS Vision OCR on normalized RGB image bytes."""
    bin_path = _get_macos_ocr_binary()
    if not bin_path:
        raise RuntimeError("Local macOS Vision OCR binary is unavailable.")

    img_part = _prepare_image_part(image_bytes)
    img = Image.open(BytesIO(img_part.inline_data.data))
    if img.width < 650:
        img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
    up_buf = BytesIO()
    img.save(up_buf, format="JPEG", quality=95)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(up_buf.getvalue())
        tmp_path = tmp.name
    try:
        res = subprocess.run([bin_path, tmp_path], capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or "macOS Vision OCR failed")
        data = json.loads(res.stdout.strip())
        return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_lines_with_local_cv(
    image_bytes: bytes,
    extra_frames: Optional[List[bytes]] = None,
    pre_ocr_lines: Optional[List[str]] = None,
) -> Tuple[List[str], str]:
    """Cross-platform local CV OCR (RapidOCR -> Tesseract -> macOS Vision), reusing pre-scanned base lines."""
    if pre_ocr_lines and not extra_frames:
        # Frame 0 was already scanned by redact_prescription_pii; merge 1 fast CLAHE pass for enhanced recall
        pre_grouped = filter_and_group_rx_lines(pre_ocr_lines)
        if pre_grouped and any(re.search(r"\d", ln) for ln in pre_grouped):
            frames_enh = generate_cv_ocr_frames(image_bytes, extra_frames=None)
            enh_slice = frames_enh[1:2] if len(frames_enh) > 1 else []
            try:
                enh_lines = extract_lines_with_rapidocr(enh_slice) if enh_slice else []
                return _dedupe_ocr_lines(list(pre_ocr_lines) + enh_lines), "rapidocr_cv"
            except Exception:
                pass

    frames = generate_cv_ocr_frames(image_bytes, extra_frames=extra_frames)
    errors: List[str] = []

    try:
        lines = extract_lines_with_rapidocr(frames)
        if pre_ocr_lines:
            lines = _dedupe_ocr_lines(list(pre_ocr_lines) + lines)
        return lines, "rapidocr_cv"
    except Exception as exc:
        errors.append(f"rapidocr: {exc}")

    try:
        lines = extract_lines_with_tesseract(frames)
        return lines, "tesseract_cv"
    except Exception as exc:
        errors.append(f"tesseract: {exc}")

    if sys.platform == "darwin":
        collected: List[str] = []
        for frame in frames[:2]:
            collected.extend(extract_lines_with_macos_vision(frame))
        return _dedupe_ocr_lines(collected), "macos_vision"

    raise RuntimeError("No local CV OCR engine available (" + "; ".join(errors) + ")")


_HEADER_NOISE_RE = re.compile(
    r"^(date|patient\s*name|name|address|dob|allergies|weight|refills|rx:?|tel\.?|phone|dr\.?|"
    r"request\s*#|status:|uploaded|start review|reject photo|ai extracted|ocr error)\b",
    re.IGNORECASE,
)
_CONTINUATION_RE = re.compile(
    r"^(day\s*[0-9ilI]+|dispense|take|sig|s\s+\d|tablets?\s+da|da\s+no|\d+(?:\.\d+)?\s*ml|\d+\s*[-—]+\s*\d+|"
    r"before|after|with|morning|night|od\b|bd\b|tds\b|hs\b|bid\b|tid\b|weekly\b|once\s+a\s+week|sos\b|prn\b)",
    re.IGNORECASE,
)


def filter_and_group_rx_lines(raw_lines: List[str]) -> List[str]:
    """Filter clinic/patient headers and merge multi-line dosing instructions into clean Rx lines."""
    med_lines: List[str] = []
    for raw in raw_lines:
        line = " ".join(raw.split())
        if not line:
            continue
        if line.lower().startswith("rx"):
            after_rx = re.sub(r"^rx:?\s*", "", line, flags=re.IGNORECASE).strip()
            if after_rx:
                med_lines.append(after_rx)
            continue
        if _HEADER_NOISE_RE.match(line):
            continue
        if re.match(
            r"^(nkda|\d+\s*kg|\d{1,2}/\d{1,2}/\d{2,4}|[a-z]+\s+\d{1,2},\s*\d{4}|.*street.*|.*,\s*[A-Z]{2}\s*\d{5})$",
            line,
            re.IGNORECASE,
        ):
            continue
        if re.match(r"^([a-z]\.\s*)+[a-z]+(\s+[a-z]+)?(,\s*[a-z]{2,5})?$", line, re.IGNORECASE):
            continue

        has_med_unit = bool(
            re.search(
                r"\b(mg|mcg|gm|ml|tab|tablet|tablets|cap|capsule|syp|syrup|inj|drop|inhaler)\b",
                line,
                re.IGNORECASE,
            )
            or re.match(r"^(tab|cap|syp)[a-z]{3,}", line, re.IGNORECASE)
            or re.search(r"\b\d+\s*[-—•.]+\s*\d+\s*[-—•.]+\s*\d+\b", line)
        )
        if has_med_unit and not _CONTINUATION_RE.match(line):
            med_lines.append(line)
        elif med_lines and _CONTINUATION_RE.match(line):
            med_lines[-1] = f"{med_lines[-1]} {line}"
    return med_lines


_HIGH_RISK_CLASSES = {
    "antihistamine",
    "anticoagulant",
    "antiplatelet",
    "nsaid_antiplatelet",
    "opioid_analgesic",
    "benzodiazepine",
    "insulin",
    "sulfonylurea",
    "thyroid_hormone",
    "corticosteroid",
    "cardiac_glycoside",
    "dmard",
    "antiarrhythmic",
    "mood_stabilizer",
    "anticonvulsant",
}

_IMPLAUSIBLE_HIGH_MG = {
    "cetirizine": 20.0,
    "atorvastatin": 80.0,
    "pantoprazole": 80.0,
    "omeprazole": 80.0,
    "diclofenac": 150.0,
}
_IMPLAUSIBLE_LOW_MG = {
    "metformin": 100.0,
    "amoxicillin": 100.0,
    "azithromycin": 100.0,
    "paracetamol": 100.0,
    "ibuprofen": 100.0,
}


def _extract_strength_mg_for_safety(text: str) -> Optional[float]:
    cleaned = re.sub(r"(?<=\d)[Oo](?=\d|\s*(?:mg|rng)\b)", "0", text or "")
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*(?:mg|rng)\b", r"\1 mg", cleaned, flags=re.IGNORECASE)
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*mg\b", cleaned, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def compute_needs_pharmacist_review(item: DosingItem) -> bool:
    """Deterministic safety flag: review high-alert salts, abnormal doses, missing context, or special schedules."""
    total_doses = item.morning_count + item.afternoon_count + item.evening_count + item.night_count
    fractional = item.dose_denominator > 1
    liquid_ml = item.dose_amount_ml is not None
    special_freq = item.frequency_type != "daily"
    raw_low = (item.raw_line or "").lower()
    if (
        item.duration_days is None
        or item.duration_days > 60
        or item.food_timing == "any_time"
        or item.dosage_form == "injection"
        or total_doses == 0
        or total_doses > 4
        or fractional
        or liquid_ml
        or special_freq
        or "[?]" in raw_low
        or "illegible" in raw_low
        or "unclear" in raw_low
    ):
        return True

    cat = drug_catalog.lookup_drug(item.medicine_name) or drug_catalog.lookup_drug(item.raw_line)
    if not cat:
        return True
    if cat.get("high_alert") or cat.get("drug_class") in _HIGH_RISK_CLASSES:
        return True
    if cat.get("drug_class") in ("imported_generic", "imported_fdc") and cat.get("max_daily_mg") is None:
        return True
    if re.search(r"\b(?:60k|60,?000\s*(?:iu|units?)?)\b", f"{item.medicine_name} {raw_low}") and item.frequency_type == "daily":
        return True

    strength_mg = _extract_strength_mg_for_safety(f"{item.medicine_name} {item.raw_line}")
    if cat.get("drug_class") == "statin" and (total_doses > 1 or (item.morning_count + item.afternoon_count) > 0):
        return True
    if strength_mg is not None:
        max_daily = cat.get("max_daily_mg")
        if max_daily and (strength_mg * total_doses) > float(max_daily):
            return True
        salt = cat.get("canonical_salt", "")
        if salt in _IMPLAUSIBLE_HIGH_MG and strength_mg > _IMPLAUSIBLE_HIGH_MG[salt]:
            return True
        if salt in _IMPLAUSIBLE_LOW_MG and strength_mg < _IMPLAUSIBLE_LOW_MG[salt]:
            return True
    return False


def _normalize_ocr_dosing_tokens(text: str) -> str:
    """Normalize OCR-garbled digit tuples like '1-O-1', 'l-0-l', '0-0-I', and '+' South Asian notation."""
    def _fix_tuple(m: re.Match) -> str:
        trans = str.maketrans({"o": "0", "O": "0", "l": "1", "I": "1", "i": "1"})
        parts = [m.group(i).translate(trans) for i in range(1, m.lastindex + 1)]
        return "-".join(parts)

    s = re.sub(
        r"\b([0-9oOlIi])\s*[-+—–•]+\s*([0-9oOlIi])\s*[-+—–•]+\s*([0-9oOlIi])\s*[-+—–•]+\s*([0-9oOlIi])\b",
        _fix_tuple,
        text,
    )
    s = re.sub(
        r"\b([0-9oOlIi])\s*[-+—–•]+\s*([0-9oOlIi])\s*[-+—–•]+\s*([0-9oOlIi])\b",
        _fix_tuple,
        s,
    )
    return s


def _deglue_ocr_medical_tokens(text: str) -> str:
    """Repair common RapidOCR/CV missing spaces and digit-letter confusion (1O->10, rng->mg)."""
    s = re.sub(r"\bday\s*[iIl]\b", "Day 1", text.strip(), flags=re.IGNORECASE)
    s = re.sub(r"mg/sm[lL]", "mg/5mL", s)
    s = re.sub(r"(\d+)[Oo](?=\d|\s*(?:mg|mcg|gm|ml|rng|days?|d\b))", r"\g<1>0", s)
    s = re.sub(r"(\d+)[Oo](?=\d|\s*(?:mg|mcg|gm|ml|rng|days?|d\b))", r"\g<1>0", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*rng\b", r"\g<1>mg", s, flags=re.IGNORECASE)
    s = re.sub(r"\bx\s*(\d+)[Oo]\s*(days?|d\b)", r"x \g<1>0 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"^(tab|cap|syp|inj)\.?\s*([A-Za-z]{3,})", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"([A-Za-z]{3,})(\d+(?:\.\d+)?\s*(?:mg|mcg|gm|ml))", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|gm|ml))([A-Za-z])", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\baweek", "a week ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bonce\s*weekly\b|\bonceweekly", "Once Weekly ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bpo(bid|tid|qid|qd|od|bd|tds|hs|qam|qhs|q\d+h)", r"PO \1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", r" \1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(od|bd|tds|bid|tid|qid|hs)(ac|pc|bf|af)", r"\1 \2 ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(od|bd|tds|bid|tid|qid|hs|ac|pc|bf|af)x(?=\d|\s|$)", r"\1 x ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bx(\d+)\s*(days?|d|wks?|weeks?)\b", r"x \1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)(wks?|weeks?|days?)\b", r"\1 \2", s, flags=re.IGNORECASE)
    return _normalize_ocr_dosing_tokens(" ".join(s.split()))


def parse_line_with_rules(raw_line: str) -> DosingItem:
    """Deterministic medical shorthand parser supporting 1/2 tabs, mL, weekly, PRN/SOS, and taper."""
    normalized_raw = _deglue_ocr_medical_tokens(raw_line)
    low = normalized_raw.lower()

    dosage_form = "tablet"
    if re.search(r"\b(syrup|syp|solution|suspension|elixir)\b", low) or (
        re.search(r"\b\d+(?:\.\d+)?\s*ml\b", low) and not re.search(r"\b(tab|cap|inj|drops?|inhaler)\b", low)
    ):
        dosage_form = "syrup"
    elif re.search(r"\b(capsule|cap|caps)\b", low):
        dosage_form = "capsule"
    elif re.search(r"\b(drop|drops)\b", low):
        dosage_form = "drops"
    elif re.search(r"\b(inj|injection|iv|im)\b", low):
        dosage_form = "injection"
    elif re.search(r"\b(inhaler|puff|rotacap|mdi)\b", low):
        dosage_form = "inhaler"
    elif re.search(r"\b(sachet|pouch|powder|gargle|cream|gel|ointment|lotion)\b", low) or re.search(r"\bother\b", low):
        dosage_form = "other"

    name_clean = re.sub(
        r"^(tab|tablet|tablets|cap|capsule|syp|syrup|inj|e/d|n/d|ear\s*drops|drops|mdi|rotacap|sachet|powder|gargle|cream|gel|rx)\.?\s*",
        "",
        normalized_raw,
        flags=re.IGNORECASE,
    )
    name_split = re.split(
        r"\s+(?:\d+\s*[-+—–•]+\s*\d+|1/2\b|half\b|\d+\s+(?:tabs?|caps?|drops?)\b|sig\s*:|day\s*\d+\b|tablets?\s+da\b|dispense\b|po\b|sl\b|sc\b|iv(?:/im)?\b|im\b|od\b|qd\b|qam\b|bd\b|bid\b|tds\b|tid\b|qid\b|hs\b|qhs\b|q\d+h\b|ac\b|pc\b|bf\b|af\b|after\s+(?:food|meal|meals|lunch)|before\s+(?:food|meal|meals|breakfast)|with\s+(?:food|meal|meals)|weekly\b|once\s+a\s+week\b|sos\b|prn\b|\b(?:tablet|capsule|injection|other|drops(?=\s+\d|\s+po\b|\s+bd\b|\s+tds\b|\s+od\b|\s+qid\b|\s+q\d+h\b))\b|\d+(?:\.\d+)?\s*(?:ml|puffs?|gtts?)|x\s*\d+)",
        name_clean,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    med_name = re.sub(r"\s+\b(?:tab|cap|caps|tablet|capsule|injection|other)\b\s*$", "", name_split[0].strip(" ,;:-"), flags=re.IGNORECASE).strip() or normalized_raw
    med_name = re.sub(r"\b(inhaler)\s+inhaler\b", r"\1", med_name, flags=re.IGNORECASE)
    med_name = re.sub(r"\b(drops)\s+drops\b", r"\1", med_name, flags=re.IGNORECASE)

    dose_numerator, dose_denominator = 1, 1
    if re.search(r"\b(1/2|0\.5|half)\b", low):
        dose_numerator, dose_denominator = 1, 2
    elif re.search(r"\b(1/4|0\.25|quarter)\b", low):
        dose_numerator, dose_denominator = 1, 4

    freq_type, weekly_days, ml_val, special_rev = _detect_special_schedule(normalized_raw)

    # For tablets/capsules/drops, leading numeric unit quantity scales count; for inhalers/syrups,
    # '2 puffs BD' means 1 scheduled administration event morning + 1 night (unit qty is puffs per actuation).
    unit_qty = 1
    if dosage_form != "inhaler":
        qty_match = re.search(r"(?<![/\d.])(\d+)\s*(?:tabs?|tablets?|caps?|capsules?|drops?|gtts?)\b", low)
        if qty_match:
            q_val = int(qty_match.group(1))
            if 1 <= q_val <= 6:
                unit_qty = q_val

    m_cnt = a_cnt = e_cnt = n_cnt = 0
    # Normalize fractional dose tokens (1/2, 1/4) into '1' BEFORE tuple matching so '1/2-0-1/2' parses as (1, 0, 1), never (2, 0, 1)
    low_tuple = re.sub(r"\b\d+\s*/\s*[24]\b", "1", low)
    dash4 = re.search(r"\b(\d+)\s*[-+—–•.]+\s*(\d+)\s*[-+—–•.]+\s*(\d+)\s*[-+—–•.]+\s*(\d+)\b", low_tuple)
    dash3 = re.search(r"\b(\d+)\s*[-+—–•.]+\s*(\d+)\s*[-+—–•.]+\s*(\d+)\b", low_tuple)
    dash2 = re.search(r"\b(\d+)\s*(?:[-—–_]{2,}|[-—–]\s+[-—–](?:\s+[-—–])?|[—–])\s*(\d+)\b", low_tuple)
    if dash4:
        m_cnt, a_cnt, e_cnt, n_cnt = (int(dash4.group(i)) for i in range(1, 5))
    elif dash3:
        m_cnt, a_cnt, n_cnt = (int(dash3.group(i)) for i in range(1, 4))
    elif dash2:
        m_cnt, n_cnt = int(dash2.group(1)), int(dash2.group(2))
    elif re.search(r"\b(tds|tid|q8h|thrice)\b", low):
        m_cnt = a_cnt = n_cnt = unit_qty
    elif re.search(r"\b(bd|bid|q12h|twice)\b", low):
        m_cnt = n_cnt = unit_qty
    elif re.search(r"\b(qid|q6h)\b", low):
        m_cnt = a_cnt = e_cnt = n_cnt = unit_qty
    elif re.search(r"\b(hs|qhs|nocte|bedtime)\b", low):
        n_cnt = unit_qty
    elif re.search(r"\b(?:od|after)\s+afternoon\b|\bafter\s+lunch\b", low):
        a_cnt = unit_qty
    elif re.search(r"\b(od|qd|qam|q24h|once|1\s*dd\s*1|day\s*1|weekly|once\s+a\s+week)\b", low):
        m_cnt = unit_qty

    food_timing = "any_time"
    is_fasting_drug = bool(re.search(r"\b(thyronorm|eltroxin|levothyroxine|alendronate|thyrox)\b", low))
    if re.search(r"\b(empty\s*stomach)\b", low) or (is_fasting_drug and re.search(r"\bbefore\s*breakfast\b", low)):
        food_timing = "empty_stomach"
    elif re.search(r"\b(ac|bf|before\s*food|before\s*meals?|before\s*breakfast)\b", low):
        food_timing = "before_food"
    elif re.search(r"\b(pc|af|after\s*food|after\s*meals?|after\s*lunch|after\s*breakfast)\b", low):
        food_timing = "after_food"
    elif re.search(r"\b(with\s*food|with\s*meals?|cc)\b", low):
        food_timing = "with_food"

    # Strip dosage strengths (e.g., 500mg, 20mg, 500rng) before scanning duration so 'Mox 500mg x 5d' -> 5, not 500
    low_dur = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|gm|ml|rng|iu|%)\b", " ", low.replace("×", "x"))
    duration_days: Optional[int] = None
    wk_match = re.search(r"\b(\d+)\s*(?:wks?|weeks?)\b", low_dur)
    slash7_match = re.search(r"\b(\d+)\s*/\s*7\b", low_dur)
    dur_match = re.search(
        r"(?:\b(?:x|for|da\s*no\.?)\s*(\d+)\s*(?:days?|d\b)?|\b(\d+)\s*(?:days?|d)\b)",
        low_dur,
    )
    if wk_match:
        duration_days = int(wk_match.group(1)) * 7
    elif slash7_match:
        duration_days = int(slash7_match.group(1))
    elif dur_match:
        val = int(dur_match.group(1) or dur_match.group(2))
        if val > 0:
            duration_days = val
    elif "day 2" in low_dur or "day 1" in low_dur:
        day_nums = [int(d) for d in re.findall(r"\bday\s*(\d+)\b", low_dur)]
        if day_nums:
            duration_days = max(day_nums)
    if duration_days is None:
        hash_qty = re.search(r"#\s*(\d+)\b", low_dur)
        daily_tot = max(1, m_cnt + a_cnt + e_cnt + n_cnt)
        if hash_qty and int(hash_qty.group(1)) > 0:
            duration_days = max(1, int(hash_qty.group(1)) // daily_tot)

    item = DosingItem(
        raw_line=normalized_raw,
        medicine_name=med_name,
        dosage_form=dosage_form,  # type: ignore[arg-type]
        pill_color="other",
        pill_shape="capsule" if dosage_form == "capsule" else "other",
        morning_count=m_cnt,
        afternoon_count=a_cnt,
        evening_count=e_cnt,
        night_count=n_cnt,
        dose_numerator=dose_numerator,
        dose_denominator=dose_denominator,
        dose_amount_ml=ml_val,
        frequency_type=freq_type,  # type: ignore[arg-type]
        weekly_days=weekly_days,
        food_timing=food_timing,  # type: ignore[arg-type]
        duration_days=duration_days,
        needs_pharmacist_review=True,
    )
    has_risk = (
        dosage_form in ("syrup", "drops", "injection", "inhaler", "other")
        or dose_denominator > 1
        or special_rev
        or "day 2" in low
        or "sos" in low
        or "prn" in low
    )
    item.needs_pharmacist_review = has_risk or compute_needs_pharmacist_review(item)
    return item


def _norm_name(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())


def _match_best_item(target: DosingItem, candidates: List[DosingItem], used: set) -> Optional[Tuple[int, DosingItem]]:
    t_norm = _norm_name(target.medicine_name)
    best_idx = -1
    best_score = 0.0
    for idx, cand in enumerate(candidates):
        if idx in used:
            continue
        c_norm = _norm_name(cand.medicine_name)
        score = SequenceMatcher(None, t_norm, c_norm).ratio()
        if t_norm and c_norm and (t_norm in c_norm or c_norm in t_norm):
            score = max(score, 0.85)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx >= 0 and best_score >= 0.55:
        used.add(best_idx)
        return best_idx, candidates[best_idx]
    return None


def cross_verify_items(
    adaption_items: List[DosingItem],
    gemini_items: List[DosingItem],
) -> Tuple[List[DosingItem], Dict[str, Any]]:
    """Cross-verify Adaption predictions against Gemini Vision using fuzzy alignment & safety fields."""
    refined: List[DosingItem] = []
    item_reports: List[Dict[str, Any]] = []
    matched_count = 0
    mismatch_count = 0
    used_gem: set = set()

    for idx, adp in enumerate(adaption_items):
        # Prefer positional alignment when name matches reasonably, otherwise fuzzy search
        gem: Optional[DosingItem] = None
        if idx < len(gemini_items) and idx not in used_gem:
            pos_cand = gemini_items[idx]
            if SequenceMatcher(None, _norm_name(adp.medicine_name), _norm_name(pos_cand.medicine_name)).ratio() >= 0.5:
                gem = pos_cand
                used_gem.add(idx)
        if gem is None:
            matched = _match_best_item(adp, gemini_items, used_gem)
            gem = matched[1] if matched else None

        if gem is None:
            flagged = adp.model_copy(update={"needs_pharmacist_review": True})
            refined.append(flagged)
            mismatch_count += 1
            item_reports.append(
                {
                    "raw_line": adp.raw_line,
                    "medicine_name": adp.medicine_name,
                    "match_status": "mismatch",
                    "mismatches": [{"field": "line_alignment", "adaption": adp.medicine_name, "gemini_vision": None}],
                }
            )
            continue

        mismatches: List[Dict[str, Any]] = []
        if _norm_name(adp.medicine_name) != _norm_name(gem.medicine_name):
            mismatches.append(
                {"field": "medicine_name", "adaption": adp.medicine_name, "gemini_vision": gem.medicine_name}
            )
        for field in (
            "dosage_form",
            "morning_count",
            "afternoon_count",
            "evening_count",
            "night_count",
            "dose_numerator",
            "dose_denominator",
            "frequency_type",
            "food_timing",
            "duration_days",
        ):
            adp_val = getattr(adp, field)
            gem_val = getattr(gem, field)
            if adp_val != gem_val:
                mismatches.append({"field": field, "adaption": adp_val, "gemini_vision": gem_val})

        refined_color = gem.pill_color if adp.pill_color == "other" and gem.pill_color != "other" else adp.pill_color
        refined_shape = gem.pill_shape if adp.pill_shape == "other" and gem.pill_shape != "other" else adp.pill_shape

        candidate = adp.model_copy(
            update={"pill_color": refined_color, "pill_shape": refined_shape}
        )
        if mismatches:
            mismatch_count += 1
            candidate = candidate.model_copy(update={"needs_pharmacist_review": True})
            status = "mismatch"
        else:
            matched_count += 1
            candidate = candidate.model_copy(
                update={"needs_pharmacist_review": compute_needs_pharmacist_review(candidate)}
            )
            status = "verified_match"

        refined.append(candidate)
        item_reports.append(
            {
                "raw_line": adp.raw_line,
                "medicine_name": candidate.medicine_name,
                "match_status": status,
                "mismatches": mismatches,
            }
        )

    summary = {
        "mode": "dual_model_cross_verified",
        "overall_status": "mismatch_detected" if mismatch_count else "verified_match",
        "matched_count": matched_count,
        "mismatch_count": mismatch_count,
        "items": item_reports,
    }
    return refined, summary


def cross_verify_pixel_paths(
    vision_items: List[DosingItem],
    pixel_ocr_lines: List[str],
    pixel_engine: str,
    pixel_items_override: Optional[List[DosingItem]] = None,
) -> Tuple[List[DosingItem], Dict[str, Any]]:
    """True independent pixel-to-pixel cross-check: compare Vision items vs independent Pixel-VLM/CV items."""
    if not pixel_ocr_lines and not pixel_items_override:
        return vision_items, {
            "pixel_engine": pixel_engine,
            "pixel_lines_count": 0,
            "pixel_disagreements": [],
            "missed_by_vision": [],
            "unmatched_vision_items": [],
            "status": "no_pixel_lines",
        }

    pixel_items = list(pixel_items_override) if pixel_items_override is not None else [
        parse_line_with_rules(line) for line in pixel_ocr_lines
    ]
    used_pixel: set = set()
    disagreements: List[Dict[str, Any]] = []
    unmatched_vision: List[str] = []
    updated_items: List[DosingItem] = []

    for v_item in vision_items:
        matched = _match_best_item(v_item, pixel_items, used_pixel)
        if not matched:
            # Vision extracted a drug name not seen in independent pixel OCR (potential hallucination / misread)
            unmatched_vision.append(v_item.medicine_name)
            updated_items.append(v_item.model_copy(update={"needs_pharmacist_review": True}))
            continue
        _, p_item = matched
        diffs: List[Dict[str, Any]] = []
        v_tot = v_item.morning_count + v_item.afternoon_count + v_item.evening_count + v_item.night_count
        p_tot = p_item.morning_count + p_item.afternoon_count + p_item.evening_count + p_item.night_count
        if p_tot > 0 and v_tot != p_tot:
            diffs.append({"field": "total_daily_doses", "vision": v_tot, "pixel_ocr": p_tot})
        if p_item.dose_denominator > 1 and v_item.dose_denominator != p_item.dose_denominator:
            diffs.append({"field": "dose_fraction", "vision": f"{v_item.dose_numerator}/{v_item.dose_denominator}", "pixel_ocr": f"{p_item.dose_numerator}/{p_item.dose_denominator}"})
        if p_item.duration_days is not None and v_item.duration_days != p_item.duration_days:
            diffs.append({"field": "duration_days", "vision": v_item.duration_days, "pixel_ocr": p_item.duration_days})

        if diffs:
            disagreements.append(
                {
                    "medicine_name": v_item.medicine_name,
                    "pixel_raw_line": p_item.raw_line,
                    "diffs": diffs,
                }
            )
            updated_items.append(v_item.model_copy(update={"needs_pharmacist_review": True}))
        else:
            updated_items.append(v_item)

    missed_by_vision = [
        p.raw_line for idx, p in enumerate(pixel_items) if idx not in used_pixel and p.raw_line.strip()
    ]
    has_issue = bool(disagreements or missed_by_vision or unmatched_vision)
    return updated_items, {
        "pixel_engine": pixel_engine,
        "pixel_lines_count": len(pixel_ocr_lines) if pixel_ocr_lines else len(pixel_items),
        "pixel_disagreements": disagreements,
        "missed_by_vision": missed_by_vision,
        "unmatched_vision_items": unmatched_vision,
        "status": "disagreement_detected" if has_issue else "pixel_aligned",
    }
