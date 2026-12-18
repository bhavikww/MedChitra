"""Multi-style handwritten prescription OCR benchmark, batch dataset builder, and Adaption trainer prep."""

import argparse
import io
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from schemas import DosingItem  # noqa: E402
import services  # noqa: E402
from validate_and_split import validate_and_split  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Noteworthy.ttc",
        "/System/Library/Fonts/MarkerFelt.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_handwritten_style_rx(
    header_lines: List[str],
    rx_lines: List[str],
    footer_lines: List[str],
    ink_color: Tuple[int, int, int] = (20, 40, 110),
    paper_color: Tuple[int, int, int] = (246, 243, 232),
    tilt_deg: float = 0.0,
) -> bytes:
    """Render a realistic clinic prescription PNG with ink tint, ruled lines, and slight skew."""
    img = Image.new("RGB", (960, 560), paper_color)
    draw = ImageDraw.Draw(img)
    hdr_font = _load_font(22)
    rx_font = _load_font(27)

    # Light notebook rules
    for y in range(110, 520, 44):
        draw.line([(36, y), (924, y)], fill=(215, 222, 234), width=1)

    y = 26
    for hline in header_lines:
        draw.text((40, y), hline, fill=(35, 35, 40), font=hdr_font)
        y += 28
    draw.line([(36, y + 6), (924, y + 6)], fill=(60, 60, 70), width=2)

    y += 24
    draw.text((40, y), "Rx:", fill=ink_color, font=rx_font)
    y += 40
    for rline in rx_lines:
        draw.text((62, y), rline, fill=ink_color, font=rx_font)
        y += 46

    y = max(y + 18, 455)
    for fline in footer_lines:
        draw.text((600, y), fline, fill=(50, 50, 60), font=hdr_font)
        y += 26

    if abs(tilt_deg) > 0.1:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=paper_color)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_multistyle_benchmark_cases() -> List[Dict[str, Any]]:
    """Create 5 diverse multi-convention prescription test cases with ground-truth targets."""
    return [
        {
            "id": "indian_shorthand_skewed",
            "style": "Indian shorthand (1-0-1, AC/PC, x 5/7, skewed blue ink)",
            "image_bytes": render_handwritten_style_rx(
                header_lines=["Dr. R. Kulkarni, MD", "Patient: A. Verma  Age: 62  Date: 12/12/2026"],
                rx_lines=[
                    "Tab Dolo 650mg   1-0-1  PC  x 5/7",
                    "Cap Omez 20mg   1-0-0  AC  x 14 days",
                ],
                footer_lines=["Dr. R. Kulkarni"],
                ink_color=(22, 48, 128),
                tilt_deg=-1.8,
            ),
            "expected": [
                {
                    "medicine_name": "Dolo",
                    "dosage_form": "tablet",
                    "counts": (1, 0, 1),
                    "food_timing": "after_food",
                    "duration_days": 5,
                    "needs_pharmacist_review": False,
                },
                {
                    "medicine_name": "Omez",
                    "dosage_form": "capsule",
                    "counts": (1, 0, 0),
                    "food_timing": "before_food",
                    "duration_days": 14,
                    "needs_pharmacist_review": False,
                },
            ],
        },
        {
            "id": "us_latin_q12h_bid",
            "style": "US/Latin sig (PO, q12h, BID, qhs, faint ink)",
            "image_bytes": render_handwritten_style_rx(
                header_lines=["City General Clinic", "Name: M. Patel   DOB: 04/05/1971"],
                rx_lines=[
                    "Amoxicillin 500 mg caps PO q12h with food x 7d",
                    "Cetirizine 10 mg tabs 1 tab PO qhs x 5d",
                ],
                footer_lines=["M. Rao, MD"],
                ink_color=(75, 82, 95),
                tilt_deg=1.4,
            ),
            "expected": [
                {
                    "medicine_name": "Amoxicillin",
                    "dosage_form": "capsule",
                    "counts": (1, 0, 1),
                    "food_timing": "with_food",
                    "duration_days": 7,
                    "needs_pharmacist_review": False,
                },
                {
                    "medicine_name": "Cetirizine",
                    "dosage_form": "tablet",
                    "counts": (0, 0, 1),
                    "food_timing": "any_time",
                    "duration_days": 5,
                    "needs_pharmacist_review": True,
                },
            ],
        },
        {
            "id": "dash_spacer_and_weeks",
            "style": "Spaced dash dosing (1 --- 1, BF, x 2 wks)",
            "image_bytes": render_handwritten_style_rx(
                header_lines=["Apex Diabetes Care", "Patient: S. Iyer"],
                rx_lines=[
                    "Tab Metformin 500mg  1 --- 1  BF  x 2 wks",
                    "Tab Atorvastatin 10mg  0-0-1  AF  x 30 days",
                ],
                footer_lines=["Dr. K. Nair"],
                ink_color=(28, 32, 38),
                tilt_deg=0.8,
            ),
            "expected": [
                {
                    "medicine_name": "Metformin",
                    "dosage_form": "tablet",
                    "counts": (1, 0, 1),
                    "food_timing": "before_food",
                    "duration_days": 14,
                    "needs_pharmacist_review": False,
                },
                {
                    "medicine_name": "Atorvastatin",
                    "dosage_form": "tablet",
                    "counts": (0, 0, 1),
                    "food_timing": "after_food",
                    "duration_days": 30,
                    "needs_pharmacist_review": False,
                },
            ],
        },
        {
            "id": "syrup_and_inhaler_high_risk",
            "style": "High-risk forms (syrup + inhaler + PRN -> review required)",
            "image_bytes": render_handwritten_style_rx(
                header_lines=["PulmoCare OPD", "Patient: R. Das   Weight: 18 kg"],
                rx_lines=[
                    "Syp Zincovit 5 mL OD PC x 10 days",
                    "Budecort 200 mcg inhaler 2 puffs BD PRN",
                ],
                footer_lines=["Dr. P. Sen"],
                ink_color=(30, 50, 100),
            ),
            "expected": [
                {
                    "medicine_name": "Zincovit",
                    "dosage_form": "syrup",
                    "counts": (1, 0, 0),
                    "food_timing": "after_food",
                    "duration_days": 10,
                    "needs_pharmacist_review": True,
                },
                {
                    "medicine_name": "Budecort",
                    "dosage_form": "inhaler",
                    "counts": (2, 0, 2),
                    "food_timing": "any_time",
                    "duration_days": None,
                    "needs_pharmacist_review": True,
                },
            ],
        },
        {
            "id": "fractional_sos_dose",
            "style": "Fractional dose (1/2 tab HS SOS -> must preserve non-zero slot & review)",
            "image_bytes": render_handwritten_style_rx(
                header_lines=["Neuro Wellness Center", "Patient: V. Joshi"],
                rx_lines=[
                    "Tab Alprax 0.25mg 1/2 tab HS SOS",
                ],
                footer_lines=["Dr. N. Kapoor"],
                ink_color=(25, 25, 30),
            ),
            "expected": [
                {
                    "medicine_name": "Alprax",
                    "dosage_form": "tablet",
                    "counts": (0, 0, 1),
                    "food_timing": "any_time",
                    "duration_days": None,
                    "needs_pharmacist_review": True,
                },
            ],
        },
    ]


def score_prediction(
    predicted: List[DosingItem],
    expected: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare predicted DosingItems against ground-truth expectations."""
    total_exp = len(expected)
    matched_names = 0
    matched_forms = 0
    matched_schedules = 0
    matched_food = 0
    matched_duration = 0
    matched_review = 0
    details: List[str] = []

    for idx, exp in enumerate(expected):
        pred = next(
            (p for p in predicted if exp["medicine_name"].lower() in p.medicine_name.lower()),
            predicted[idx] if idx < len(predicted) else None,
        )
        if pred is None:
            details.append(f"MISSING {exp['medicine_name']}")
            continue
        if exp["medicine_name"].lower() in pred.medicine_name.lower():
            matched_names += 1
        else:
            details.append(f"name: got={pred.medicine_name!r}, exp={exp['medicine_name']!r}")
        if pred.dosage_form == exp["dosage_form"]:
            matched_forms += 1
        else:
            details.append(f"{exp['medicine_name']} form: got={pred.dosage_form}, exp={exp['dosage_form']}")
        pred_counts = (pred.morning_count, pred.afternoon_count, pred.night_count)
        if pred_counts == exp["counts"]:
            matched_schedules += 1
        else:
            details.append(f"{exp['medicine_name']} counts: got={pred_counts}, exp={exp['counts']}")
        if pred.food_timing == exp["food_timing"]:
            matched_food += 1
        else:
            details.append(f"{exp['medicine_name']} food: got={pred.food_timing}, exp={exp['food_timing']}")
        if pred.duration_days == exp["duration_days"]:
            matched_duration += 1
        else:
            details.append(f"{exp['medicine_name']} dur: got={pred.duration_days}, exp={exp['duration_days']}")
        if pred.needs_pharmacist_review == exp["needs_pharmacist_review"]:
            matched_review += 1
        else:
            details.append(f"{exp['medicine_name']} review: got={pred.needs_pharmacist_review}, exp={exp['needs_pharmacist_review']}")

    return {
        "expected_items": total_exp,
        "predicted_items": len(predicted),
        "name_ok": matched_names,
        "form_ok": matched_forms,
        "schedule_ok": matched_schedules,
        "food_ok": matched_food,
        "duration_ok": matched_duration,
        "review_ok": matched_review,
        "mismatches": details,
    }


def run_benchmark(
    local_only: bool = False,
    export_training: bool = False,
    dataset_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run multi-style prescription benchmark and optionally export validated Adaption splits."""
    cases = build_multistyle_benchmark_cases()
    totals = {
        "cases": len(cases),
        "expected_items": 0,
        "name_ok": 0,
        "form_ok": 0,
        "schedule_ok": 0,
        "food_ok": 0,
        "duration_ok": 0,
        "review_ok": 0,
    }
    case_results: List[Dict[str, Any]] = []
    export_items: List[DosingItem] = []

    orig_key = os.environ.get("GEMINI_API_KEY")
    if local_only:
        os.environ.pop("GEMINI_API_KEY", None)

    try:
        for case in cases:
            if local_only:
                raw_lines, cv_engine = services.extract_lines_with_local_cv(case["image_bytes"])
                lines = services.filter_and_group_rx_lines(raw_lines)
                items = [services.parse_line_with_rules(l) for l in lines]
                items, _ = services.enrich_pill_appearance_via_web(items)
                engine = f"{cv_engine}+rules"
            else:
                lines, items, engine, _ = services.extract_and_cross_verify(
                    case["image_bytes"], "image/png"
                )
            scored = score_prediction(items, case["expected"])
            for k in ("expected_items", "name_ok", "form_ok", "schedule_ok", "food_ok", "duration_ok", "review_ok"):
                totals[k] += scored[k]
            case_results.append({"id": case["id"], "style": case["style"], "engine": engine, **scored})
            for it in items:
                if it.raw_line.strip():
                    export_items.append(it)
    finally:
        if local_only and orig_key is not None:
            os.environ["GEMINI_API_KEY"] = orig_key

    n = max(1, totals["expected_items"])
    accuracy = {
        "name_accuracy_pct": round(100 * totals["name_ok"] / n, 1),
        "form_accuracy_pct": round(100 * totals["form_ok"] / n, 1),
        "schedule_accuracy_pct": round(100 * totals["schedule_ok"] / n, 1),
        "food_accuracy_pct": round(100 * totals["food_ok"] / n, 1),
        "duration_accuracy_pct": round(100 * totals["duration_ok"] / n, 1),
        "review_flag_accuracy_pct": round(100 * totals["review_ok"] / n, 1),
    }

    split_report = None
    if export_training and export_items:
        out_dir = dataset_dir or services.get_dataset_dir()
        target_jsonl = os.path.join(out_dir, "medchitra_real.jsonl")
        services.append_verified_items_to_dataset(export_items, dataset_path=target_jsonl)
        split_report = validate_and_split(target_jsonl, out_dir=out_dir)

    return {
        "totals": totals,
        "accuracy": accuracy,
        "cases": case_results,
        "split_report": split_report,
    }


def batch_extract_folder(folder: Path, out_dir: Path, delay_sec: float = 0.5) -> Dict[str, Any]:
    """Batch-extract a folder of handwritten prescription photos into validated Adaption splits."""
    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "medchitra_real.jsonl"
    done_log = out_dir / ".processed_images.txt"
    done = set(done_log.read_text(encoding="utf-8").splitlines()) if done_log.exists() else set()

    processed = 0
    errors: List[str] = []
    with done_log.open("a", encoding="utf-8") as log_fh:
        for img_path in images:
            if img_path.name in done:
                continue
            try:
                _, items, _, _ = services.extract_and_cross_verify(img_path.read_bytes())
                written = services.append_verified_items_to_dataset(items, dataset_path=str(jsonl_path))
                processed += written
                log_fh.write(img_path.name + "\n")
                log_fh.flush()
            except Exception as exc:
                errors.append(f"{img_path.name}: {exc}")
            time.sleep(delay_sec)

    split_report = validate_and_split(str(jsonl_path), out_dir=str(out_dir)) if jsonl_path.exists() else None
    return {"images_found": len(images), "rows_appended": processed, "errors": errors, "split_report": split_report}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train, benchmark, and export MedChitra handwritten prescription OCR datasets."
    )
    parser.add_argument("--local-only", action="store_true", help="Benchmark offline macOS Vision + rule parser only.")
    parser.add_argument("--export-training", action="store_true", help="Append benchmark results and build 90/10 Adaption splits.")
    parser.add_argument("--folder", default=None, help="Optional folder of handwritten Rx images to batch-extract.")
    parser.add_argument("--out-dir", default=None, help="Output directory for training JSONL splits.")
    args = parser.parse_args(argv)

    if args.folder:
        out_dir = Path(args.out_dir or services.get_dataset_dir())
        report = batch_extract_folder(Path(args.folder), out_dir)
        print(json.dumps(report, indent=2))
        return 0

    report = run_benchmark(
        local_only=args.local_only,
        export_training=args.export_training,
        dataset_dir=args.out_dir,
    )
    print("=== MedChitra Multi-Style OCR Benchmark ===")
    print("Accuracy:", json.dumps(report["accuracy"], indent=2))
    for c in report["cases"]:
        status = "PASS" if not c["mismatches"] else f"DIFFS({len(c['mismatches'])})"
        print(f"  [{status}] {c['id']} ({c['engine']}): {c['mismatches'] or 'all fields exact'}")
    if report["split_report"]:
        print("Dataset Split:", json.dumps(report["split_report"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
