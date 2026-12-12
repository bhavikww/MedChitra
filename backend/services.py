import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from io import BytesIO
from typing import Any, Dict, List, Literal, Optional, Tuple
import httpx
from PIL import Image, ImageFilter, ImageOps
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel
from schemas import DEFAULT_SLOT_TIMES, DosingItem

logger = logging.getLogger("medchitra")

SLOT_ORDER = ("morning", "afternoon", "evening", "night")
SLOT_FIELD_MAP = {
    "morning": "morning_count",
    "afternoon": "afternoon_count",
    "evening": "evening_count",
    "night": "night_count",
}

_AUDIO_CACHE: Dict[str, bytes] = {}
_PILL_LOOKUP_CACHE: Dict[str, Tuple[str, str]] = {}

# Built-in fallback catalog for common prescriptions (used offline or alongside OpenFDA/Gemini)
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
1. raw_ocr_line: exact text/shorthand as written (preserve BF/AF, AC/PC, 1-0-1, 1 --- 1, 1 dd 1 tablet, OD/BD/TDS/QID/HS, q8h/q12h, PO, gtt, puffs, x 5/7, x 3d, etc.).
2. normalized: strict 10-field JSON following these rules:
- Food timing: BF / AC / empty stomach -> before_food; AF / PC -> after_food; with food / with meals -> with_food; unstated -> unknown.
- Frequency & shorthand:
  * Dash dosing: 1-0-1 or 1 --- 1 -> M=1, A=0, N=1; 1-1-1 -> M=1, A=1, N=1; 1-0-0-1 -> M=1, A=0, N=1.
  * Indian/Latin/US shorthand: OD / qd / q24h / 1 dd 1 -> M=1, A=0, N=0; BD / BID / q12h -> M=1, A=0, N=1; TDS / TID / q8h -> M=1, A=1, N=1; QID / q6h -> M=1, A=1, N=2; HS / qhs / nocte -> M=0, A=0, N=1.
  * Roman numerals: i = 1, ii = 2, iii = 3; fractions like 1/2 = 0.5.
- Duration: x 5/7 or x 5d -> 5; x 2 wks -> 14; da no. 7 -> 7; Day 1..Day N -> N; unstated -> null.
- Appearance: Use "unknown" for pill_color/pill_shape if not visibly specified; "liquid" for syrups/drops.
- Set needs_pharmacist_review = true for: syrups/drops/mL volumes, injections/IV/IM/stat, inhalers, tapering/multi-day regimens, fractional (0.5) doses, SOS/PRN, illegible handwriting, missing duration/food timing, or non-standard dosing.
If the image has no medications (e.g., lab report or certificate), return an empty items list."""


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
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if "messages" in obj and len(obj["messages"]) >= 2:
                        u = str(obj["messages"][0].get("content", ""))
                        raw_line = u.split("Line:", 1)[1].strip() if "Line:" in u else u.strip()
                        asst = obj["messages"][-1].get("content", "{}")
                        norm = asst if isinstance(asst, dict) else json.loads(asst)
                        recent_real.append({"raw_ocr_line": raw_line, "normalized": norm})
            if recent_real:
                # Prioritize up to 2 most recent pharmacist-verified real examples alongside diverse seeds
                examples = recent_real[-2:] + examples
        except Exception:
            pass

    chosen = examples[:max_examples]
    if not chosen:
        return VISION_PROMPT

    demo_lines = [
        f"Example {i + 1}: raw={ex['raw_ocr_line']!r} -> {json.dumps(ex['normalized'], ensure_ascii=False)}"
        for i, ex in enumerate(chosen)
        if "raw_ocr_line" in ex and "normalized" in ex
    ]
    return VISION_PROMPT + "\n\nReference examples:\n" + "\n".join(demo_lines)


class Medication10Field(BaseModel):
    medicine_name: str
    dosage_form: Literal[
        "tablet", "capsule", "syrup", "drops", "injection", "cream", "inhaler", "other"
    ]
    pill_color: str
    pill_shape: str
    morning_count: float
    afternoon_count: float
    night_count: float
    food_timing: Literal["before_food", "with_food", "after_food", "anytime", "unknown"]
    duration_days: Optional[int]
    needs_pharmacist_review: bool


class ExtractedLine(BaseModel):
    raw_ocr_line: str
    normalized: Medication10Field


class PrescriptionBatch(BaseModel):
    items: List[ExtractedLine]


def _prepare_image_part(image_bytes: bytes, enhance_handwriting: bool = True) -> types.Part:
    """Normalize EXIF/alpha/palette modes and gently sharpen faint handwritten ink for OCR."""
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

    if enhance_handwriting and min(rgb.size) >= 64:
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))

    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=93)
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


def _coerce_slot_count(raw_val: float) -> Tuple[int, bool]:
    val = max(0.0, float(raw_val))
    if val == 0.0:
        return 0, False
    is_fractional = (val % 1.0) != 0.0
    if 0.0 < val < 1.0:
        return 1, True
    return int(round(val)), is_fractional


def _coerce_extracted_line(entry: ExtractedLine) -> DosingItem:
    norm = entry.normalized
    dosage_form = norm.dosage_form if norm.dosage_form in VALID_DOSAGE_FORMS else "other"
    food_map = {
        "before_food": "before_food",
        "with_food": "with_food",
        "after_food": "after_food",
        "anytime": "any_time",
        "unknown": "any_time",
    }
    food_timing = food_map.get(norm.food_timing, "any_time")
    m_cnt, m_frac = _coerce_slot_count(norm.morning_count)
    a_cnt, a_frac = _coerce_slot_count(norm.afternoon_count)
    n_cnt, n_frac = _coerce_slot_count(norm.night_count)
    item = DosingItem(
        raw_line=entry.raw_ocr_line.strip(),
        medicine_name=norm.medicine_name.strip() or entry.raw_ocr_line.strip(),
        dosage_form=dosage_form,  # type: ignore[arg-type]
        pill_color=_normalize_color(norm.pill_color),  # type: ignore[arg-type]
        pill_shape=_normalize_shape(norm.pill_shape),  # type: ignore[arg-type]
        morning_count=m_cnt,
        afternoon_count=a_cnt,
        evening_count=0,
        night_count=n_cnt,
        food_timing=food_timing,  # type: ignore[arg-type]
        duration_days=norm.duration_days if (norm.duration_days is None or norm.duration_days > 0) else None,
        needs_pharmacist_review=bool(norm.needs_pharmacist_review) or m_frac or a_frac or n_frac,
    )
    if compute_needs_pharmacist_review(item):
        item.needs_pharmacist_review = True
    return item


def build_adaption_prompt(raw_line: str) -> str:
    return (
        "Extract structured dosing JSON from this prescription line. "
        "Fields: medicine_name, dosage_form, pill_color, pill_shape, "
        "morning_count, afternoon_count, night_count, food_timing, "
        "duration_days, needs_pharmacist_review.\n"
        f"Line: {raw_line}"
    )


def extract_lines_with_gemini(image_bytes: bytes, mime_type: str = "image/jpeg") -> List[str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = genai.Client(api_key=api_key)
    img_part = _prepare_image_part(image_bytes)
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
    instruction = (
        "Read this medical prescription image and extract ONLY the medication dosing lines "
        "(medicine name, form, strength, frequency like 1-0-1/OD/BD/TDS/HS, food timing like AC/PC, duration). "
        "Ignore patient names, clinic headers, and doctor signatures. "
        "Return a JSON array of strings only."
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=[img_part, instruction],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    data = json.loads(resp.text)
    return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []


def _format_gemini_error(exc: Exception) -> str:
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        if "'quota_limit_value': '0'" in msg or '"quota_limit_value": "0"' in msg:
            return "Gemini API quota is 0 for this project/key (replace GEMINI_API_KEY with an AI Studio key or enable quota)."
        return "Gemini API rate limit exceeded (429 RESOURCE_EXHAUSTED)."
    return msg[:240]


def extract_structured_batch_with_gemini(
    image_bytes: bytes,
) -> Tuple[List[str], List[DosingItem]]:
    """Run single-pass structured Gemini Vision extraction with model fallback & fast zero-quota abort."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = genai.Client(api_key=api_key)
    img_part = _prepare_image_part(image_bytes)
    primary = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
    candidates = [primary] + [
        m
        for m in (
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-3.5-flash",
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
                    contents=[img_part, vision_prompt],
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
                # Fast-fail to next model or local OCR on auth errors or zero-quota 429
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
                    time.sleep(1.0)
    assert last_exc is not None
    raise last_exc


def _extract_color_shape_from_text(text: str) -> Tuple[str, str]:
    low = text.lower()
    color = "other"
    for candidate in (
        "white", "off-white", "yellow", "orange", "red", "pink", "blue", "purple", "green", "brown"
    ):
        if re.search(rf"\b{re.escape(candidate)}\b", low):
            color = _normalize_color(candidate)
            break

    shape = "other"
    for candidate in ("capsule", "oval", "oblong", "caplet", "biconvex", "round", "circular"):
        if re.search(rf"\b{re.escape(candidate)}\b", low):
            if candidate == "biconvex":
                shape = "oval"
            else:
                shape = _normalize_shape(candidate)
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

    for field in ("openfda.generic_name", "openfda.brand_name"):
        try:
            r = httpx.get(
                "https://api.fda.gov/drug/label.json",
                params={"search": f"{field}:{drug_token}", "limit": 5},
                timeout=6.0,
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
    """Look up pill color & shape via cache -> built-in catalog -> OpenFDA -> Gemini Search."""
    cache_key = f"{_norm_name(medicine_name)}|{dosage_form}"
    if cache_key in _PILL_LOOKUP_CACHE:
        return _PILL_LOOKUP_CACHE[cache_key]

    low_name = medicine_name.lower()
    for known_key, (kc, ks) in COMMON_MEDICINE_APPEARANCE.items():
        if known_key in low_name:
            _PILL_LOOKUP_CACHE[cache_key] = (kc, ks if dosage_form in ("tablet", "capsule", "other") else "other")
            return _PILL_LOOKUP_CACHE[cache_key]

    color, shape = lookup_pill_appearance_openfda(medicine_name, dosage_form)
    if color != "other" or shape != "other":
        _PILL_LOOKUP_CACHE[cache_key] = (color, shape)
        return color, shape

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not medicine_name.strip():
        return "other", "other"

    client = genai.Client(api_key=api_key)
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


def extract_lines_with_macos_vision(image_bytes: bytes) -> List[str]:
    """Run native macOS Vision OCR on normalized RGB image bytes."""
    bin_path = _get_macos_ocr_binary()
    if not bin_path:
        raise RuntimeError("Local macOS Vision OCR binary is unavailable.")

    img_part = _prepare_image_part(image_bytes)
    img = Image.open(BytesIO(img_part.inline_data.data))
    if img.width < 650:
        scale = 2
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.LANCZOS)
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


_HEADER_NOISE_RE = re.compile(
    r"^(date|patient\s*name|name|address|dob|allergies|weight|refills|rx:?|tel\.?|phone|dr\.?|"
    r"request\s*#|status:|uploaded|start review|reject photo|ai extracted|ocr error)\b",
    re.IGNORECASE,
)
_CONTINUATION_RE = re.compile(
    r"^(day\s*[0-9ilI]+|dispense|take|sig|s\s+\d|tablets?\s+da|da\s+no|\d+\s*ml|\d+\s*[-—]+\s*\d+|"
    r"before|after|with|morning|night|od\b|bd\b|tds\b|hs\b|bid\b|tid\b)",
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
        # Ignore clinician/patient name lines like "C.O. Jones", "C.O. Jones, ARNP"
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


def parse_line_with_rules(raw_line: str) -> DosingItem:
    """Deterministic medical shorthand parser used when local OCR runs without Gemini/Adaption."""
    normalized_raw = re.sub(r"\bday\s*[iIl]\b", "Day 1", raw_line.strip(), flags=re.IGNORECASE)
    normalized_raw = re.sub(r"mg/sm[lL]", "mg/5mL", normalized_raw)
    low = normalized_raw.lower()

    # 1. Dosage form
    dosage_form = "tablet"
    if re.search(r"\b(syrup|syp|solution|suspension|elixir|ml)\b", low):
        dosage_form = "syrup"
    elif re.search(r"\b(capsule|cap|caps)\b", low):
        dosage_form = "capsule"
    elif re.search(r"\b(drop|drops)\b", low):
        dosage_form = "drops"
    elif re.search(r"\b(inj|injection|iv|im)\b", low):
        dosage_form = "injection"
    elif re.search(r"\b(inhaler|puff)\b", low):
        dosage_form = "inhaler"

    # 2. Medicine name (keep name + strength, strip trailing dosing instructions)
    name_clean = re.sub(
        r"^(tab|tablet|tablets|cap|capsule|syp|syrup|inj|rx)\.?\s*",
        "",
        normalized_raw,
        flags=re.IGNORECASE,
    )
    name_split = re.split(
        r"\s+(?:\d+\s*[-—•.]+\s*\d+|day\s*\d+\b|tablets?\s+da\b|dispense\b|po\b|sl\b|od\b|qd\b|bd\b|bid\b|tds\b|tid\b|qid\b|hs\b|qhs\b|q\d+h\b|ac\b|pc\b|bf\b|af\b|\d+\s*(?:puffs?|gtts?)|x\s*\d+)",
        name_clean,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    med_name = name_split[0].strip(" ,;:-") or normalized_raw

    # 3. Frequency counts & optional per-dose unit multiplier (e.g. "2 puffs", "2 tabs")
    unit_qty = 1
    qty_match = re.search(r"\b(\d+)\s*(?:puffs?|tabs?|tablets?|caps?|capsules?|drops?|gtts?)\b", low)
    if qty_match:
        q_val = int(qty_match.group(1))
        if 1 <= q_val <= 6:
            unit_qty = q_val

    m_cnt = a_cnt = e_cnt = n_cnt = 0
    dash4 = re.search(r"\b(\d+)\s*[-—–•.]+\s*(\d+)\s*[-—–•.]+\s*(\d+)\s*[-—–•.]+\s*(\d+)\b", low)
    dash3 = re.search(r"\b(\d+)\s*[-—–•.]+\s*(\d+)\s*[-—–•.]+\s*(\d+)\b", low)
    dash2 = re.search(r"\b(\d+)\s*(?:[-—–_]{2,}|[-—–]\s+[-—–](?:\s+[-—–])?|[—–])\s*(\d+)\b", low)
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
    elif re.search(r"\b(od|qd|q24h|once|1\s*dd\s*1|day\s*1)\b", low):
        m_cnt = unit_qty

    # 4. Food timing
    food_timing = "any_time"
    if re.search(r"\b(empty\s*stomach)\b", low):
        food_timing = "empty_stomach"
    elif re.search(r"\b(ac|bf|before\s*food|before\s*meal|before\s*breakfast)\b", low):
        food_timing = "before_food"
    elif re.search(r"\b(pc|af|after\s*food|after\s*meal|after\s*breakfast)\b", low):
        food_timing = "after_food"
    elif re.search(r"\b(with\s*food|with\s*meal|with\s*meals)\b", low):
        food_timing = "with_food"

    # 5. Duration (supports x 7d, × 10 days, x 5/7, x 2 wks, da no. 7, standalone 7d / 10 days)
    low_dur = low.replace("×", "x")
    duration_days: Optional[int] = None
    wk_match = re.search(r"\b(\d+)\s*(?:wks?|weeks?)\b", low_dur)
    slash7_match = re.search(r"\b(\d+)\s*/\s*7\b", low_dur)
    dur_match = re.search(r"(?:(?:x|for|da\s*no\.?)\s*(\d+)\s*(?:days?|d\b)?|\b(\d+)\s*(?:days?|d)\b)", low_dur)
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
        food_timing=food_timing,  # type: ignore[arg-type]
        duration_days=duration_days,
        needs_pharmacist_review=True,
    )
    has_risk = (
        dosage_form in ("syrup", "drops", "injection", "inhaler")
        or "day 2" in low
        or "1/2" in low
        or "half" in low
        or "sos" in low
        or "prn" in low
    )
    item.needs_pharmacist_review = has_risk or compute_needs_pharmacist_review(item)
    return item


def enrich_pill_appearance_via_web(items: List[DosingItem]) -> Tuple[List[DosingItem], int]:
    """Fill missing pill_color / pill_shape gaps via Gemini Search grounding without failing uploads."""
    enriched: List[DosingItem] = []
    enriched_count = 0
    for item in items:
        needs_color = item.pill_color == "other"
        needs_shape = item.pill_shape == "other" and item.dosage_form in ("tablet", "capsule", "other")
        if not (needs_color or needs_shape):
            enriched.append(item)
            continue
        try:
            web_color, web_shape = lookup_pill_appearance_online(item.medicine_name, item.dosage_form)
            new_color = web_color if needs_color and web_color != "other" else item.pill_color
            new_shape = web_shape if needs_shape and web_shape != "other" else item.pill_shape
            if new_color != item.pill_color or new_shape != item.pill_shape:
                enriched_count += 1
            enriched.append(
                item.model_copy(update={"pill_color": new_color, "pill_shape": new_shape})
            )
        except Exception as exc:
            logger.info("Web pill appearance lookup skipped for %s: %s", item.medicine_name, exc)
            enriched.append(item)
    return enriched, enriched_count


def compute_needs_pharmacist_review(item: DosingItem) -> bool:
    """Deterministic safety flag: review whenever dosing, food timing, or duration is missing/ambiguous."""
    total_doses = (
        item.morning_count + item.afternoon_count + item.evening_count + item.night_count
    )
    return (
        item.duration_days is None
        or item.food_timing == "any_time"
        or total_doses == 0
    )


def parse_line_with_adaption(raw_line: str) -> DosingItem:
    api_key = os.getenv("ADAPTION_API_KEY")
    base_url = os.getenv("ADAPTION_BASE_URL")
    model_id = os.getenv("ADAPTION_MODEL_ID")
    if not (api_key and base_url and model_id):
        raise RuntimeError("Adaption model not configured.")
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model_id,
        temperature=0.0,
        messages=[{"role": "user", "content": build_adaption_prompt(raw_line)}],
    )
    parsed = json.loads(resp.choices[0].message.content.strip())
    parsed["raw_line"] = raw_line
    item = DosingItem(**parsed)
    item.needs_pharmacist_review = compute_needs_pharmacist_review(item)
    return item


def parse_lines_with_gemini_fallback(lines: List[str]) -> List[DosingItem]:
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    prompt = (
        "Convert each prescription line into a JSON list of objects with keys: "
        "medicine_name, dosage_form (tablet|capsule|syrup|drops|injection|inhaler|other), "
        "pill_color (white|yellow|red|blue|green|orange|brown|other), pill_shape (round|oval|capsule|other), "
        "morning_count (int), afternoon_count (int), night_count (int), "
        "food_timing (before_food|after_food|with_food|any_time|empty_stomach), "
        "duration_days (int or null), needs_pharmacist_review (bool).\n"
        f"Lines: {json.dumps(lines)}"
    )
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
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


def process_prescription_lines(lines: List[str]) -> Tuple[List[DosingItem], str]:
    if not lines:
        return [], "none"
    has_adaption = bool(
        os.getenv("ADAPTION_API_KEY")
        and os.getenv("ADAPTION_BASE_URL")
        and os.getenv("ADAPTION_MODEL_ID")
    )
    if has_adaption:
        out = []
        for line in lines:
            try:
                out.append(parse_line_with_adaption(line))
            except Exception:
                fb = parse_lines_with_gemini_fallback([line])[0]
                fb.needs_pharmacist_review = True
                out.append(fb)
        return out, "adaption_finetuned"
    return parse_lines_with_gemini_fallback(lines), "gemini_fallback"


def parse_lines_with_gemini_vision(image_bytes: bytes, lines: List[str]) -> List[DosingItem]:
    """Use Gemini Vision directly against the uploaded image to verify extracted dosing lines."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    client = genai.Client(api_key=api_key)
    img_part = _prepare_image_part(image_bytes)
    model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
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


def _norm_name(name: str) -> str:
    return " ".join(name.lower().split())


def cross_verify_items(
    adaption_items: List[DosingItem],
    gemini_items: List[DosingItem],
) -> Tuple[List[DosingItem], Dict[str, Any]]:
    """Cross-verify Adaption predictions against Gemini Vision and refine visual attributes."""
    refined: List[DosingItem] = []
    item_reports: List[Dict[str, Any]] = []
    matched_count = 0
    mismatch_count = 0

    for idx, adp in enumerate(adaption_items):
        gem = gemini_items[idx] if idx < len(gemini_items) else None
        if gem is None:
            flagged = adp.model_copy(update={"needs_pharmacist_review": True})
            refined.append(flagged)
            mismatch_count += 1
            item_reports.append(
                {
                    "raw_line": adp.raw_line,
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
            "food_timing",
            "duration_days",
        ):
            adp_val = getattr(adp, field)
            gem_val = getattr(gem, field)
            if adp_val != gem_val:
                mismatches.append({"field": field, "adaption": adp_val, "gemini_vision": gem_val})

        # Refine missing visual attributes when one model has a concrete pill color/shape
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


def extract_and_cross_verify(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
) -> Tuple[List[str], List[DosingItem], str, Dict[str, Any]]:
    """Run Gemini Vision OCR (with macOS Vision fallback), Adaption cross-verify, and pill enrichment."""
    gemini_exc: Optional[Exception] = None
    lines: List[str] = []
    gemini_items: List[DosingItem] = []

    try:
        lines, gemini_items = extract_structured_batch_with_gemini(image_bytes)
    except Exception as exc:
        gemini_exc = exc
        logger.warning("Gemini Vision OCR unavailable (%s); trying local macOS Vision OCR.", _format_gemini_error(exc))

    has_adaption = bool(
        os.getenv("ADAPTION_API_KEY")
        and os.getenv("ADAPTION_BASE_URL")
        and os.getenv("ADAPTION_MODEL_ID")
    )

    if gemini_exc is not None:
        raw_ocr_lines: List[str] = []
        try:
            raw_ocr_lines = extract_lines_with_macos_vision(image_bytes)
        except Exception as local_exc:
            logger.warning("Local macOS Vision OCR unavailable: %s", local_exc)
            raise RuntimeError(_format_gemini_error(gemini_exc)) from gemini_exc

        lines = filter_and_group_rx_lines(raw_ocr_lines)
        if not lines:
            raise RuntimeError(_format_gemini_error(gemini_exc)) from gemini_exc

        if has_adaption:
            adaption_items, _ = process_prescription_lines(lines)
            parsed_items = adaption_items
            engine_label = "macos_vision+adaption"
        else:
            parsed_items = [parse_line_with_rules(line) for line in lines]
            engine_label = "macos_vision+rules"

        enriched_items, web_enriched_count = enrich_pill_appearance_via_web(parsed_items)
        summary = {
            "mode": engine_label,
            "overall_status": "local_ocr_fallback",
            "fallback_reason": _format_gemini_error(gemini_exc),
            "matched_count": len(enriched_items),
            "mismatch_count": 0,
            "web_enriched_count": web_enriched_count,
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
            "matched_count": 0,
            "mismatch_count": 0,
            "web_enriched_count": 0,
            "items": [],
        }

    if has_adaption:
        adaption_items, engine = process_prescription_lines(lines)
        refined_items, summary = cross_verify_items(adaption_items, gemini_items)
        refined_items, web_enriched_count = enrich_pill_appearance_via_web(refined_items)
        summary["web_enriched_count"] = web_enriched_count
        return lines, refined_items, f"{engine}+gemini_cross_verified", summary

    enriched_items, web_enriched_count = enrich_pill_appearance_via_web(gemini_items)
    summary = {
        "mode": "gemini_vision_with_web_lookup" if web_enriched_count else "gemini_vision_only",
        "overall_status": "single_engine",
        "matched_count": len(enriched_items),
        "mismatch_count": 0,
        "web_enriched_count": web_enriched_count,
        "items": [
            {
                "raw_line": it.raw_line,
                "medicine_name": it.medicine_name,
                "match_status": "single_engine",
                "mismatches": [],
            }
            for it in enriched_items
        ],
    }
    engine_label = "gemini_vision+web_lookup" if web_enriched_count else "gemini_vision"
    return lines, enriched_items, engine_label, summary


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


def _slot_items(items: List[Dict[str, Any]], slot: str) -> List[Dict[str, Any]]:
    field = SLOT_FIELD_MAP[slot]
    out: List[Dict[str, Any]] = []
    for item in items:
        cnt = int(item.get(field, 0) or 0)
        if cnt > 0:
            out.append(
                {
                    "medicine_name": item.get("medicine_name", ""),
                    "dosage_form": item.get("dosage_form", "tablet"),
                    "pill_color": item.get("pill_color", "white"),
                    "pill_shape": item.get("pill_shape", "other"),
                    "count": cnt,
                    "food_timing": item.get("food_timing", "any_time"),
                }
            )
    return out


def build_slot_cue_text(
    slot: str,
    slot_items: List[Dict[str, Any]],
    language: str = "en",
) -> str:
    total = sum(int(i.get("count", 0)) for i in slot_items)
    if total == 0:
        hi_slot = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[slot]
        ta_slot = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[slot]
        empty_msgs = {
            "en": f"No medicine scheduled for {slot}.",
            "hi": f"{hi_slot} के लिए कोई दवा नहीं है।",
            "ta": f"{ta_slot} நேரம் மருந்து எதுவும் இல்லை.",
        }
        return empty_msgs.get(language, empty_msgs["en"])

    primary_food = slot_items[0].get("food_timing", "any_time")
    if language == "hi":
        slot_label = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[slot]
        food_label = {
            "before_food": "खाने से पहले",
            "after_food": "खाने के बाद",
            "with_food": "खाने के साथ",
            "empty_stomach": "खाली पेट",
            "any_time": "",
        }.get(primary_food, "")
        return f"{slot_label}: {food_label} {total} दवा लें।".replace("  ", " ").strip()

    if language == "ta":
        slot_label = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[slot]
        food_label = {
            "before_food": "சாப்பிடுவதற்கு முன்",
            "after_food": "சாப்பிட்ட பிறகு",
            "with_food": "சாப்பாட்டுடன்",
            "empty_stomach": "வெறும் வயிற்றில்",
            "any_time": "",
        }.get(primary_food, "")
        return f"{slot_label}: {food_label} {total} மருந்து எடுத்துக்கொள்ளுங்கள்.".replace("  ", " ").strip()

    food_en = primary_food.replace("_", " ")
    unit = "dose" if total == 1 else "doses"
    if primary_food == "any_time":
        return f"{slot.capitalize()}: take {total} {unit}."
    return f"{slot.capitalize()}: take {total} {unit}, {food_en}."


def _parse_hhmm_today(hhmm: str, ref_now: datetime) -> datetime:
    hour_s, min_s = hhmm.split(":")
    return ref_now.replace(hour=int(hour_s), minute=int(min_s), second=0, microsecond=0)


def compute_schedule_state(
    plan: Dict[str, Any],
    adherence: Dict[str, Dict[str, Any]],
    now: Optional[datetime] = None,
    alarm_window_minutes: int = 90,
) -> Dict[str, Any]:
    ref_now = now or datetime.now()
    slot_times = {**DEFAULT_SLOT_TIMES, **(plan.get("slot_times") or {})}
    items = plan.get("items") or []
    language = plan.get("language", "en")

    slots_detail: Dict[str, Dict[str, Any]] = {}
    scheduled_slots: List[str] = []

    for slot in SLOT_ORDER:
        s_items = _slot_items(items, slot)
        total_count = sum(i["count"] for i in s_items)
        if total_count > 0:
            scheduled_slots.append(slot)
        adh = adherence.get(slot, {"status": "pending"})
        alarm_dt = _parse_hhmm_today(slot_times[slot], ref_now)
        snooze_until_str = adh.get("snooze_until")
        snooze_elapsed = True
        if adh.get("status") == "snoozed" and snooze_until_str:
            try:
                snooze_elapsed = ref_now >= datetime.fromisoformat(snooze_until_str)
            except ValueError:
                snooze_elapsed = True

        in_window = alarm_dt <= ref_now < (alarm_dt + timedelta(minutes=alarm_window_minutes))
        is_due = (
            total_count > 0
            and in_window
            and (
                adh.get("status") == "pending"
                or (adh.get("status") == "snoozed" and snooze_elapsed)
            )
        )

        slots_detail[slot] = {
            "slot": slot,
            "alarm_time": slot_times[slot],
            "total_count": total_count,
            "items": s_items,
            "status": adh.get("status", "pending"),
            "device_type": adh.get("device_type"),
            "snooze_until": snooze_until_str,
            "recorded_at": adh.get("recorded_at"),
            "is_due": is_due,
            "voice_cue_text": build_slot_cue_text(slot, s_items, language),
        }

    # Pick due slot first, otherwise nearest upcoming pending slot today, else first scheduled slot
    active_slot = next((s for s in scheduled_slots if slots_detail[s]["is_due"]), None)

    next_slot: Optional[str] = active_slot
    minutes_until_next: Optional[int] = 0 if active_slot else None
    if not next_slot and scheduled_slots:
        upcoming_candidates: List[Tuple[int, str]] = []
        for s in scheduled_slots:
            if slots_detail[s]["status"] == "taken":
                continue
            alarm_dt = _parse_hhmm_today(slot_times[s], ref_now)
            diff_min = int((alarm_dt - ref_now).total_seconds() // 60)
            if diff_min >= 0:
                upcoming_candidates.append((diff_min, s))
        if upcoming_candidates:
            upcoming_candidates.sort()
            minutes_until_next, next_slot = upcoming_candidates[0]
        else:
            # Wrap to first scheduled slot tomorrow
            first_s = scheduled_slots[0]
            tomorrow_dt = _parse_hhmm_today(slot_times[first_s], ref_now) + timedelta(days=1)
            next_slot = first_s
            minutes_until_next = int((tomorrow_dt - ref_now).total_seconds() // 60)

    if not active_slot:
        active_slot = next_slot or "morning"

    return {
        "server_time": ref_now.isoformat(timespec="seconds"),
        "dose_date": ref_now.strftime("%Y-%m-%d"),
        "active_slot": active_slot,
        "next_slot": next_slot,
        "next_alarm_time": slot_times.get(next_slot, "08:00") if next_slot else None,
        "minutes_until_next": minutes_until_next,
        "is_alarm_ringing": any(slots_detail[s]["is_due"] for s in scheduled_slots),
        "slots": slots_detail,
    }


def build_assistant_reply(
    plan: Dict[str, Any],
    adherence: Dict[str, Dict[str, Any]],
    intent: str,
    requested_slot: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    state = compute_schedule_state(plan, adherence, now=now)
    target_slot = requested_slot or state["active_slot"] or "morning"
    slot_info = state["slots"][target_slot]
    language = plan.get("language", "en")

    if intent == "daily_summary":
        parts = []
        for s in SLOT_ORDER:
            d = state["slots"][s]
            if d["total_count"] > 0:
                parts.append(f"{s}: {d['total_count']} ({d['status']})")
        speech = (
            "Today's MedChitra plan: " + ", ".join(parts)
            if parts
            else "No medicines scheduled in this plan."
        )
        return {
            "speech_text": speech,
            "slot": target_slot,
            "schedule_state": state,
        }

    if intent == "mark_taken":
        hi_slot = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[target_slot]
        ta_slot = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[target_slot]
        confirm = {
            "en": f"Marked your {target_slot} medicine as taken.",
            "hi": f"{hi_slot} की दवा दर्ज हो गई है।",
            "ta": f"{ta_slot} மருந்து பதிவு செய்யப்பட்டது.",
        }
        return {
            "speech_text": confirm.get(language, confirm["en"]),
            "slot": target_slot,
            "schedule_state": state,
        }

    if intent == "snooze":
        snooze_msg = {
            "en": f"Snoozed your {target_slot} medicine reminder.",
            "hi": "दवा की याद दिलाने का समय आगे बढ़ा दिया गया है।",
            "ta": "மருந்து நினைவூட்டல் தள்ளிவைக்கப்பட்டது.",
        }
        return {
            "speech_text": snooze_msg.get(language, snooze_msg["en"]),
            "slot": target_slot,
            "schedule_state": state,
        }

    return {
        "speech_text": slot_info["voice_cue_text"],
        "slot": target_slot,
        "items": slot_info["items"],
        "voice_cue_url": f"/api/device/voice-cue/{plan['plan_id']}/{target_slot}",
        "schedule_state": state,
    }


def get_dataset_dir() -> str:
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
    return os.getenv("MEDCHITRA_DATASET_DIR", default_dir)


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


def build_zero_word_payload(
    plan_id: str,
    items: List[Dict[str, Any]],
    adherence: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compile verified items into strict zero-word icon/audio tokens (no names or text)."""
    slot_icon_map = {
        "morning": "sunrise",
        "afternoon": "noon_sun",
        "evening": "sunset",
        "night": "moon",
    }
    slots_out: Dict[str, Dict[str, Any]] = {}
    for slot in SLOT_ORDER:
        field = SLOT_FIELD_MAP[slot]
        groups: List[Dict[str, Any]] = []
        for item in items:
            cnt = int(item.get(field, 0) or 0)
            if cnt <= 0:
                continue
            pill_color = item.get("pill_color", "white")
            pill_shape = item.get("pill_shape", "other")
            groups.append(
                {
                    "food_icon": item.get("food_timing", "any_time"),
                    "form_icon": item.get("dosage_form", "tablet"),
                    "pills": [{"color": pill_color, "shape": pill_shape} for _ in range(cnt)],
                }
            )
        slot_status = (adherence or {}).get(slot, {}).get("status", "pending")
        slots_out[slot] = {
            "slot_icon": slot_icon_map[slot],
            "bg_image": f"/assets/bg-{slot}.jpg",
            "status": slot_status,
            "voice_cue_url": f"/api/device/voice-cue/{plan_id}/{slot}",
            "groups": groups,
        }
    return {
        "plan_id": plan_id,
        "format": "zero_word_v1",
        "slots": slots_out,
    }
