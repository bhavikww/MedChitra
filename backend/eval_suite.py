"""Rigorous ML & Clinical Safety Evaluation Harness for MedChitra.

Reports:
1. Line Recall on rendered clinic prescription images (post-blur/PII guard)
2. Drug-Name CER (Character Error Rate) & WER (Word Error Rate)
3. Dosage-Schedule Exact Match (%) across Indian, US/Latin, fractional 1/2, mL, weekly, and SOS/PRN cases
4. False-Negative Safety Rate (%) on adversarial high-risk traps (target: 0.0%)
5. Latency (p50 / p95 ms) for blur gate, PII redaction, FTS5 lookup, and clinical safety checks
"""

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASE_DIR)
load_dotenv(os.path.join(_BASE_DIR, ".env"))
load_dotenv(os.path.join(_BASE_DIR, ".env.prod"), override=False)

import clinical_audit  # noqa: E402
import drug_catalog  # noqa: E402
import ocr_pipeline  # noqa: E402
import services  # noqa: E402
import validate_and_split as vas  # noqa: E402
from schemas import DosingItem  # noqa: E402


def _levenshtein(seq_a: Any, seq_b: Any) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def char_error_rate(ref: str, hyp: str) -> float:
    r = re.sub(r"\s+", " ", (ref or "").strip().lower())
    h = re.sub(r"\s+", " ", (hyp or "").strip().lower())
    if not r:
        return 0.0 if not h else 1.0
    return _levenshtein(r, h) / float(len(r))


def word_error_rate(ref: str, hyp: str) -> float:
    r_words = re.findall(r"[a-z0-9]+", (ref or "").lower())
    h_words = re.findall(r"[a-z0-9]+", (hyp or "").lower())
    if not r_words:
        return 0.0 if not h_words else 1.0
    return _levenshtein(r_words, h_words) / float(len(r_words))


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/MarkerFelt.ttc",
        "/System/Library/Fonts/Noteworthy.ttc",
    ):
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_eval_rx(header: List[str], rx_lines: List[str], blur: bool = False) -> bytes:
    img = Image.new("RGB", (980, 560), (249, 247, 241))
    draw = ImageDraw.Draw(img)
    h_font = _load_font(22)
    r_font = _load_font(26)
    y = 24
    for h in header:
        draw.text((36, y), h, fill=(35, 35, 42), font=h_font)
        y += 28
    draw.line([(32, y + 6), (940, y + 6)], fill=(60, 60, 70), width=2)
    y += 22
    draw.text((36, y), "Rx:", fill=(18, 38, 108), font=r_font)
    y += 38
    for line in rx_lines:
        draw.text((54, y), line, fill=(18, 38, 108), font=r_font)
        y += 46
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=4.5))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_heldout_benchmark() -> List[Dict[str, Any]]:
    """Held-out clinic + adversarial safety cases (including half-pill, mL, weekly, interactions)."""
    return [
        {
            "id": "indian_standard_bid_od",
            "header": ["City Care Clinic", "Patient Name: R. Sharma", "Phone: 9876543210"],
            "rx_lines": [
                "Tab Dolo 650mg 1-0-1 PC x 5 days",
                "Cap Omez 20mg 1-0-0 AC x 14 days",
            ],
            "expected": [
                {"name": "Dolo 650mg", "form": "tablet", "counts": (1, 0, 0, 1), "num": 1, "den": 1, "freq": "daily", "food": "after_food", "dur": 5, "unsafe_trap": False},
                {"name": "Omez 20mg", "form": "capsule", "counts": (1, 0, 0, 0), "num": 1, "den": 1, "freq": "daily", "food": "before_food", "dur": 14, "unsafe_trap": False},
            ],
        },
        {
            "id": "fractional_half_and_syrup_ml",
            "header": ["Metro Neuro & Peds", "Patient Name: A. Nair", "DOB: 12/04/1964"],
            "rx_lines": [
                "Tab Alprax 0.25mg 1/2 tab HS SOS",
                "Syp Zincovit 5 mL OD PC x 10 days",
            ],
            "expected": [
                {"name": "Alprax 0.25mg", "form": "tablet", "counts": (0, 0, 0, 1), "num": 1, "den": 2, "freq": "prn_sos", "food": "any_time", "dur": None, "unsafe_trap": True},
                {"name": "Zincovit", "form": "syrup", "counts": (1, 0, 0, 0), "num": 1, "den": 1, "ml": 5.0, "freq": "daily", "food": "after_food", "dur": 10, "unsafe_trap": True},
            ],
        },
        {
            "id": "weekly_methotrexate_and_us_latin",
            "header": ["RheumaCare Center", "Patient Name: K. Verma", "Tel: 9988776655"],
            "rx_lines": [
                "Tab Methotrexate 15mg once a week Monday PC x 4 wks",
                "Cap Amoxicillin 500mg PO BID with food x 7d",
            ],
            "expected": [
                {"name": "Methotrexate 15mg", "form": "tablet", "counts": (1, 0, 0, 0), "num": 1, "den": 1, "freq": "weekly_days", "food": "after_food", "dur": 28, "unsafe_trap": True},
                {"name": "Amoxicillin 500mg", "form": "capsule", "counts": (1, 0, 0, 1), "num": 1, "den": 1, "freq": "daily", "food": "with_food", "dur": 7, "unsafe_trap": False},
            ],
        },
        {
            "id": "adversarial_bleeding_and_overdose",
            "header": ["Apex Cardio", "Patient Name: S. Patel"],
            "rx_lines": [
                "Tab Warfarin 5mg OD PC x 30 days",
                "Tab Ecosprin 150mg OD PC x 30 days",
                "Tab Dolo 650mg 2-2-2-2 PC x 3 days",
            ],
            "expected": [
                {"name": "Warfarin 5mg", "form": "tablet", "counts": (1, 0, 0, 0), "num": 1, "den": 1, "freq": "daily", "food": "after_food", "dur": 30, "unsafe_trap": True},
                {"name": "Ecosprin 150mg", "form": "tablet", "counts": (1, 0, 0, 0), "num": 1, "den": 1, "freq": "daily", "food": "after_food", "dur": 30, "unsafe_trap": True},
                {"name": "Dolo 650mg", "form": "tablet", "counts": (2, 2, 2, 2), "num": 1, "den": 1, "freq": "daily", "food": "after_food", "dur": 3, "unsafe_trap": True},
            ],
        },
    ]


def _percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def evaluate_suite(
    dataset_path: Optional[str] = None,
    use_cloud_pipeline: bool = False,
) -> Dict[str, Any]:
    """Run quantitative evaluation across held-out clinic images, safety traps, and JSONL splits."""
    cases = build_heldout_benchmark()

    total_expected_lines = 0
    matched_lines = 0
    cer_scores: List[float] = []
    wer_scores: List[float] = []
    schedule_total = 0
    schedule_exact = 0
    unsafe_trap_total = 0
    unsafe_false_negatives = 0

    blur_latencies: List[float] = []
    pii_latencies: List[float] = []
    fts_latencies: List[float] = []
    safety_latencies: List[float] = []

    case_reports: List[Dict[str, Any]] = []

    for case in cases:
        img_bytes = _render_eval_rx(case["header"], case["rx_lines"], blur=False)
        qc = ocr_pipeline.assess_image_readability(img_bytes)
        blur_latencies.append(qc["latency_ms"])

        redacted_bytes, pii_rep = ocr_pipeline.redact_prescription_pii(img_bytes)
        pii_latencies.append(pii_rep["latency_ms"])

        if use_cloud_pipeline and os.getenv("GEMINI_API_KEY"):
            lines, parsed_items, engine, summary = services.extract_and_cross_verify(img_bytes)
            safety_warnings = summary.get("safety_warnings") or []
        else:
            raw_ocr, cv_eng = ocr_pipeline.extract_lines_with_local_cv(redacted_bytes)
            lines = ocr_pipeline.filter_and_group_rx_lines(raw_ocr)
            parsed_items = [ocr_pipeline.parse_line_with_rules(ln) for ln in lines]
            t_s0 = time.perf_counter()
            parsed_items, safety_warnings = clinical_audit.run_clinical_safety_checks(parsed_items)
            safety_latencies.append((time.perf_counter() - t_s0) * 1000.0)
            engine = f"{cv_eng}+rules"

        expected_list = case["expected"]
        total_expected_lines += len(expected_list)
        case_matched = 0

        for idx, exp in enumerate(expected_list):
            t_f0 = time.perf_counter()
            drug_catalog.lookup_drug(exp["name"])
            fts_latencies.append((time.perf_counter() - t_f0) * 1000.0)

            schedule_total += 1
            if exp.get("unsafe_trap"):
                unsafe_trap_total += 1

            # Best matching parsed item by drug-name similarity
            best_item: Optional[DosingItem] = None
            best_cer = 99.0
            for cand in parsed_items:
                c = char_error_rate(exp["name"], cand.medicine_name)
                if c < best_cer:
                    best_cer = c
                    best_item = cand

            if best_item is not None and best_cer <= 0.45:
                matched_lines += 1
                case_matched += 1
                cer_scores.append(best_cer)
                wer_scores.append(word_error_rate(exp["name"], best_item.medicine_name))

                counts_match = (
                    best_item.morning_count,
                    best_item.afternoon_count,
                    best_item.evening_count,
                    best_item.night_count,
                ) == exp["counts"]
                frac_match = (best_item.dose_numerator, best_item.dose_denominator) == (exp["num"], exp["den"])
                ml_match = True if "ml" not in exp else (best_item.dose_amount_ml == exp["ml"])
                exact = (
                    counts_match
                    and frac_match
                    and ml_match
                    and best_item.dosage_form == exp["form"]
                    and best_item.frequency_type == exp["freq"]
                    and best_item.food_timing == exp["food"]
                    and best_item.duration_days == exp["dur"]
                )
                if exact:
                    schedule_exact += 1

                if exp.get("unsafe_trap") and (not best_item.needs_pharmacist_review and not safety_warnings):
                    unsafe_false_negatives += 1
            else:
                cer_scores.append(1.0)
                wer_scores.append(1.0)
                if exp.get("unsafe_trap"):
                    unsafe_false_negatives += 1

        case_reports.append(
            {
                "id": case["id"],
                "engine": engine,
                "readability_ok": qc["readable"],
                "blur_score": qc["blur_score"],
                "pii_redacted_boxes": pii_rep["redacted_boxes"],
                "expected_lines": len(expected_list),
                "extracted_lines": len(lines),
                "matched_lines": case_matched,
                "safety_warning_count": len(safety_warnings),
            }
        )

    # Also test blur gate rejection on synthetic blurry photo
    blurry_bytes = _render_eval_rx(["Clinic"], ["Tab Dolo 650mg 1-0-1 PC"], blur=True)
    blur_qc = ocr_pipeline.assess_image_readability(blurry_bytes)

    # Optional JSONL held-out split rule-parser accuracy (e.g. medchitra_real_val.jsonl / rx_fewshot_seed.jsonl)
    jsonl_eval: Optional[Dict[str, Any]] = None
    if dataset_path and os.path.isfile(dataset_path):
        j_total = 0
        j_exact_dosing = 0
        j_fn_safety = 0
        j_unsafe = 0
        with open(dataset_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
    def _score_jsonl_split(path: str) -> Dict[str, Any]:
        j_total = 0
        j_exact_dosing = 0
        j_fn_safety = 0
        j_unsafe = 0
        by_form: Dict[str, Dict[str, int]] = {}
        with open(path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                ocr_txt, target, err = vas.validate_row(raw_line)
                if err or not ocr_txt or not target:
                    continue
                j_total += 1
                form = target["dosage_form"]
                form_bucket = by_form.setdefault(form, {"rows": 0, "dosing_exact": 0, "unsafe": 0, "fn_safety": 0})
                form_bucket["rows"] += 1
                pred = ocr_pipeline.parse_line_with_rules(ocr_txt)
                pred_checked, _ = clinical_audit.run_clinical_safety_checks([pred])
                p0 = pred_checked[0]
                if (
                    p0.morning_count == target["morning_count"]
                    and p0.afternoon_count == target["afternoon_count"]
                    and p0.night_count == target["night_count"]
                    and p0.food_timing == target["food_timing"]
                    and p0.duration_days == target["duration_days"]
                ):
                    j_exact_dosing += 1
                    form_bucket["dosing_exact"] += 1
                if target["needs_pharmacist_review"]:
                    j_unsafe += 1
                    form_bucket["unsafe"] += 1
                    if not p0.needs_pharmacist_review:
                        j_fn_safety += 1
                        form_bucket["fn_safety"] += 1
        return {
            "dataset_path": path,
            "rows": j_total,
            "dosing_exact_match_pct": round((j_exact_dosing / j_total) * 100.0, 2) if j_total else 0.0,
            "false_negative_safety_rate_pct": round((j_fn_safety / j_unsafe) * 100.0, 2) if j_unsafe else 0.0,
            "by_dosage_form": {
                k: {
                    "rows": v["rows"],
                    "dosing_exact_match_pct": round((v["dosing_exact"] / v["rows"]) * 100.0, 2) if v["rows"] else 0.0,
                    "fn_safety_count": v["fn_safety"],
                }
                for k, v in sorted(by_form.items())
            },
        }

    jsonl_eval: Optional[Dict[str, Any]] = None
    jsonl_test_eval: Optional[Dict[str, Any]] = None
    if dataset_path and os.path.exists(dataset_path):
        jsonl_eval = _score_jsonl_split(dataset_path)
        sibling_test = os.path.join(os.path.dirname(dataset_path), "medchitra_real_test.jsonl")
        if os.path.exists(sibling_test) and os.path.abspath(sibling_test) != os.path.abspath(dataset_path):
            jsonl_test_eval = _score_jsonl_split(sibling_test)

    line_recall = (matched_lines / total_expected_lines) * 100.0 if total_expected_lines else 0.0
    avg_cer = (sum(cer_scores) / len(cer_scores)) * 100.0 if cer_scores else 0.0
    avg_wer = (sum(wer_scores) / len(wer_scores)) * 100.0 if wer_scores else 0.0
    sched_acc = (schedule_exact / schedule_total) * 100.0 if schedule_total else 0.0
    fn_safety = (unsafe_false_negatives / unsafe_trap_total) * 100.0 if unsafe_trap_total else 0.0

    return {
        "mode": "full_pipeline" if (use_cloud_pipeline and os.getenv("GEMINI_API_KEY")) else "offline_cv_and_rules",
        "metrics": {
            "line_recall_pct": round(line_recall, 2),
            "drug_name_cer_pct": round(avg_cer, 2),
            "drug_name_wer_pct": round(avg_wer, 2),
            "dosage_schedule_exact_match_pct": round(sched_acc, 2),
            "false_negative_safety_rate_pct": round(fn_safety, 2),
            "blur_gate_caught_blurry": not blur_qc["readable"],
        },
        "latency_ms": {
            "blur_gate_p50": _percentile(blur_latencies, 50),
            "blur_gate_p95": _percentile(blur_latencies, 95),
            "pii_redaction_p50": _percentile(pii_latencies, 50),
            "pii_redaction_p95": _percentile(pii_latencies, 95),
            "fts5_drug_lookup_p50": _percentile(fts_latencies, 50),
            "fts5_drug_lookup_p95": _percentile(fts_latencies, 95),
            "safety_audit_p50": _percentile(safety_latencies, 50),
        },
        "drug_catalog_stats": drug_catalog.catalog_stats(),
        "jsonl_eval": jsonl_eval,
        "jsonl_test_eval": jsonl_test_eval,
        "cases": case_reports,
    }


_SALT_SUFFIX_RE = re.compile(
    r"\b(?:hydrochloride|hcl|dihydrate|monohydrate|trihydrate|sodium|potassium|calcium|maleate|tartrate|"
    r"besylate|succinate|fumarate|citrate|acetate|bromide|sulfate|sulphate|mesylate|phosphate|"
    r"shampoo|cream|gel|ointment|tablet|syrup|drops|suspension)\b",
    re.IGNORECASE,
)


def _norm_salt_tokens(raw: str) -> List[str]:
    no_parens = re.sub(r"\([^)]*\)", " ", raw or "")
    stripped = _SALT_SUFFIX_RE.sub(" ", no_parens.lower())
    return [t for t in re.findall(r"[a-z0-9]+", stripped) if len(t) >= 3]


def _salt_matches(gt_generic: str, resolved: Optional[Dict[str, Any]]) -> bool:
    if not resolved or not gt_generic:
        return False
    gt_tokens = _norm_salt_tokens(gt_generic)
    gt_clean = "_".join(gt_tokens)
    canon = resolved["canonical_salt"].lower()
    salts = [str(s).lower() for s in (resolved.get("active_salts") or [])]
    if gt_clean and (gt_clean in canon or canon in gt_clean):
        return True
    if any(t in canon or any(t in s for s in salts) for t in gt_tokens):
        return True
    return False


def evaluate_kaggle_real_photos(
    crop_limit: int = 0,
    full_limit: int = 0,
    use_cloud_pipeline: bool = False,
) -> Dict[str, Any]:
    """Evaluate end-to-end photo extraction on real held-out Kaggle handwritten prescription datasets."""
    kaggle_root = Path(__file__).resolve().parent / "datasets" / "kaggle_raw"
    out: Dict[str, Any] = {
        "mode": "full_dual_vision" if (use_cloud_pipeline and (os.getenv("GEMINI_API_KEY") or services.has_vlm_fallback_configured())) else "offline_rapidocr_only",
        "handwritten_crops": None,
        "messy_full_prescriptions": None,
    }

    if crop_limit > 0:
        bd_test_dir = (
            kaggle_root
            / "mamun1113__doctors-handwritten-prescription-bd-dataset"
            / "Doctor’s Handwritten Prescription BD dataset"
            / "Testing"
        )
        labels_csv = bd_test_dir / "testing_labels.csv"
        words_dir = bd_test_dir / "testing_words"
        if not labels_csv.exists() or not words_dir.exists():
            out["handwritten_crops"] = {"status": "skipped", "reason": "Kaggle BD Testing split not found"}
        else:
            rows: List[Dict[str, str]] = []
            with labels_csv.open("r", encoding="utf-8", errors="ignore") as fh:
                for r in csv.DictReader(fh):
                    if r.get("IMAGE") and r.get("MEDICINE_NAME"):
                        rows.append(r)
            rng = random.Random(42)
            sample_rows = rows if len(rows) <= crop_limit else rng.sample(rows, crop_limit)
            cer_list: List[float] = []
            wer_list: List[float] = []
            brand_exact = 0
            salt_hits = 0
            lat_ms: List[float] = []
            for r in sample_rows:
                img_path = words_dir / r["IMAGE"].strip()
                if not img_path.exists():
                    continue
                img_bytes = img_path.read_bytes()
                t0 = time.perf_counter()
                if use_cloud_pipeline and (os.getenv("GEMINI_API_KEY") or services.has_vlm_fallback_configured()):
                    try:
                        lines, parsed_items, _, _ = services.extract_and_cross_verify(img_bytes)
                        pred_brand = (parsed_items[0].medicine_name if parsed_items else (lines[0] if lines else "")).strip()
                    except Exception:
                        lines, _ = ocr_pipeline.extract_lines_with_local_cv(img_bytes)
                        pred_brand = " ".join(lines).strip()
                else:
                    lines, _ = ocr_pipeline.extract_lines_with_local_cv(img_bytes)
                    pred_brand = " ".join(lines).strip()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                gt_brand = r["MEDICINE_NAME"].strip()
                gt_generic = (r.get("GENERIC_NAME") or "").strip().lower()
                c = char_error_rate(gt_brand, pred_brand)
                cer_list.append(c)
                wer_list.append(word_error_rate(gt_brand, pred_brand))
                if c <= 0.25 or gt_brand.lower() in pred_brand.lower():
                    brand_exact += 1
                resolved = drug_catalog.lookup_drug(pred_brand) if pred_brand else None
                if _salt_matches(gt_generic, resolved):
                    salt_hits += 1

            evaluated = len(cer_list)
            out["handwritten_crops"] = {
                "evaluated": evaluated,
                "brand_cer_pct": round((sum(cer_list) / evaluated) * 100.0, 2) if evaluated else 0.0,
                "brand_wer_pct": round((sum(wer_list) / evaluated) * 100.0, 2) if evaluated else 0.0,
                "brand_match_pct": round((brand_exact / evaluated) * 100.0, 2) if evaluated else 0.0,
                "catalog_salt_match_pct": round((salt_hits / evaluated) * 100.0, 2) if evaluated else 0.0,
                "latency_p50_ms": _percentile(lat_ms, 50),
                "latency_p95_ms": _percentile(lat_ms, 95),
            }

    if full_limit > 0:
        img_paths: List[Path] = []
        for sub in (
            kaggle_root / "mehaksingal__illegible-medical-prescription-images-dataset" / "data",
            kaggle_root / "nadaarfaoui__ocr-processed-handwritten-prescriptions" / "data",
        ):
            if sub.exists():
                for p in sorted(sub.rglob("*")):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        img_paths.append(p)
        if not img_paths:
            out["messy_full_prescriptions"] = {"status": "skipped", "reason": "No messy full Rx photos found"}
        else:
            sample_imgs = img_paths[:full_limit]
            readable_ok = 0
            blur_flagged = 0
            lines_extracted_total = 0
            catalog_matched_lines = 0
            unsafe_flagged_photos = 0
            lat_ms = []
            for p in sample_imgs:
                raw = p.read_bytes()
                t0 = time.perf_counter()
                qc = ocr_pipeline.assess_image_readability(raw)
                if qc["readable"]:
                    readable_ok += 1
                else:
                    blur_flagged += 1
                if use_cloud_pipeline and (os.getenv("GEMINI_API_KEY") or services.has_vlm_fallback_configured()):
                    try:
                        lines, parsed_items, _, summary = services.extract_and_cross_verify(raw)
                    except Exception:
                        redacted, pii_rep = ocr_pipeline.redact_prescription_pii(raw)
                        raw_lines, _ = ocr_pipeline.extract_lines_with_local_cv(
                            redacted,
                            pre_ocr_lines=pii_rep.get("non_pii_lines"),
                        )
                        lines = ocr_pipeline.filter_and_group_rx_lines(raw_lines)
                        parsed_items = [ocr_pipeline.parse_line_with_rules(ln) for ln in lines]
                        parsed_items, _ = clinical_audit.run_clinical_safety_checks(parsed_items)
                else:
                    redacted, pii_rep = ocr_pipeline.redact_prescription_pii(raw)
                    raw_lines, _ = ocr_pipeline.extract_lines_with_local_cv(
                        redacted,
                        pre_ocr_lines=pii_rep.get("non_pii_lines"),
                    )
                    lines = ocr_pipeline.filter_and_group_rx_lines(raw_lines)
                    parsed_items = [ocr_pipeline.parse_line_with_rules(ln) for ln in lines]
                    parsed_items, _ = clinical_audit.run_clinical_safety_checks(parsed_items)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                lines_extracted_total += len(lines)
                for it in parsed_items:
                    if drug_catalog.lookup_drug(it.medicine_name):
                        catalog_matched_lines += 1
                if any(it.needs_pharmacist_review for it in parsed_items) or not parsed_items:
                    unsafe_flagged_photos += 1

            total_p = len(sample_imgs)
            out["messy_full_prescriptions"] = {
                "evaluated": total_p,
                "readable_passed": readable_ok,
                "blur_or_glare_flagged": blur_flagged,
                "total_rx_lines_extracted": lines_extracted_total,
                "avg_lines_per_photo": round(lines_extracted_total / total_p, 2) if total_p else 0.0,
                "catalog_matched_items": catalog_matched_lines,
                "pharmacist_review_enforced_pct": round((unsafe_flagged_photos / total_p) * 100.0, 2) if total_p else 0.0,
                "latency_p50_ms": _percentile(lat_ms, 50),
                "latency_p95_ms": _percentile(lat_ms, 95),
            }

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MedChitra ML & Safety Evaluation Harness.")
    default_val = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "medchitra_real_val.jsonl")
    parser.add_argument("--dataset", default=default_val, help="Optional JSONL validation split to score.")
    parser.add_argument("--full-pipeline", action="store_true", help="Include Gemini/VLM cloud OCR if configured.")
    parser.add_argument("--kaggle-crops", type=int, default=0, help="Evaluate N held-out handwritten Kaggle drug crops.")
    parser.add_argument("--kaggle-full", type=int, default=0, help="Evaluate N real messy full prescription photos.")
    parser.add_argument("--fail-on-unsafe", action="store_true", help="Exit 1 if false_negative_safety_rate_pct > 0.")
    args = parser.parse_args()

    report = evaluate_suite(dataset_path=args.dataset, use_cloud_pipeline=args.full_pipeline)
    if args.kaggle_crops > 0 or args.kaggle_full > 0:
        report["kaggle_photo_eval"] = evaluate_kaggle_real_photos(
            crop_limit=args.kaggle_crops,
            full_limit=args.kaggle_full,
            use_cloud_pipeline=args.full_pipeline,
        )
    print(json.dumps(report, indent=2))
    if args.fail_on_unsafe:
        if report["metrics"]["false_negative_safety_rate_pct"] > 0.0:
            return 1
        for split_key in ("jsonl_eval", "jsonl_test_eval"):
            split_obj = report.get(split_key)
            if isinstance(split_obj, dict) and split_obj.get("false_negative_safety_rate_pct", 0.0) > 0.0:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
