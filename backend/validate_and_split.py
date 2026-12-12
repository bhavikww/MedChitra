"""Quality-control validator and stratified 90/10 splitter for MedChitra Adaption datasets."""

import argparse
import json
import os
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_FIELDS = frozenset(
    {
        "medicine_name",
        "dosage_form",
        "pill_color",
        "pill_shape",
        "morning_count",
        "afternoon_count",
        "night_count",
        "food_timing",
        "duration_days",
        "needs_pharmacist_review",
    }
)

VALID_DOSAGE_FORMS = frozenset(
    {"tablet", "capsule", "syrup", "drops", "injection", "inhaler", "other"}
)
VALID_PILL_COLORS = frozenset(
    {"white", "yellow", "red", "blue", "green", "orange", "brown", "other"}
)
VALID_PILL_SHAPES = frozenset({"round", "oval", "capsule", "other"})
VALID_FOOD_TIMINGS = frozenset(
    {"before_food", "after_food", "with_food", "any_time", "empty_stomach"}
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_ocr_and_target(obj: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Support flat rows, input/output rows, and OpenAI/Adaption messages rows."""
    if "messages" in obj:
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            raise ValueError("messages must contain at least user and assistant turns")
        user_msg = msgs[0].get("content", "") if isinstance(msgs[0], dict) else ""
        asst_raw = msgs[-1].get("content", "") if isinstance(msgs[-1], dict) else ""
        if not isinstance(user_msg, str) or not user_msg.strip():
            raise ValueError("messages[0].content (OCR input) must be a non-empty string")
        # Extract text after 'Line:' if wrapped by build_adaption_prompt
        ocr_text = user_msg.split("Line:", 1)[1].strip() if "Line:" in user_msg else user_msg.strip()
        if isinstance(asst_raw, dict):
            target = asst_raw
        elif isinstance(asst_raw, str):
            target = json.loads(asst_raw)
            if not isinstance(target, dict):
                raise ValueError("assistant content JSON must be an object")
        else:
            raise ValueError("assistant content must be a JSON string or object")
        return ocr_text, target

    if "input" in obj and "output" in obj:
        ocr_text = obj.get("input")
        target = obj.get("output")
        if not isinstance(ocr_text, str) or not ocr_text.strip():
            raise ValueError("input (OCR text) must be a non-empty string")
        if not isinstance(target, dict):
            raise ValueError("output must be a JSON object")
        return ocr_text.strip(), target

    ocr_text = obj.get("raw_line", "")
    if not isinstance(ocr_text, str) or not ocr_text.strip():
        raise ValueError("raw_line (OCR input) must be a non-empty string")
    target = {k: v for k, v in obj.items() if k != "raw_line"}
    return ocr_text.strip(), target


def validate_row(raw_text: str) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """Validate one JSONL row strictly against all 10 schema fields.

    Returns (ocr_input, validated_10_fields, error_message).
    """
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, None, f"Invalid JSON: {exc.msg}"

    if not isinstance(obj, dict):
        return None, None, "Row must be a JSON object"

    try:
        ocr_input, target = _extract_ocr_and_target(obj)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, None, str(exc)

    if not ocr_input:
        return None, None, "OCR input is empty"

    actual_keys = set(target.keys())
    if actual_keys != EXPECTED_FIELDS:
        missing = sorted(EXPECTED_FIELDS - actual_keys)
        extra = sorted(actual_keys - EXPECTED_FIELDS)
        parts = []
        if missing:
            parts.append(f"missing fields: {', '.join(missing)}")
        if extra:
            parts.append(f"unexpected fields: {', '.join(extra)}")
        return None, None, "; ".join(parts)

    med_name = target["medicine_name"]
    if not isinstance(med_name, str) or not med_name.strip():
        return None, None, "medicine_name must be a non-empty string"

    if target["dosage_form"] not in VALID_DOSAGE_FORMS:
        return None, None, f"Invalid dosage_form: {target['dosage_form']!r}"

    if target["pill_color"] not in VALID_PILL_COLORS:
        return None, None, f"Invalid pill_color: {target['pill_color']!r}"

    if target["pill_shape"] not in VALID_PILL_SHAPES:
        return None, None, f"Invalid pill_shape: {target['pill_shape']!r}"

    for count_field in ("morning_count", "afternoon_count", "night_count"):
        val = target[count_field]
        if not _is_strict_int(val) or val < 0:
            return None, None, f"{count_field} must be a non-negative integer, got {val!r}"

    if target["food_timing"] not in VALID_FOOD_TIMINGS:
        return None, None, f"Invalid food_timing: {target['food_timing']!r}"

    dur = target["duration_days"]
    if dur is not None and (not _is_strict_int(dur) or dur <= 0):
        return None, None, f"duration_days must be null or positive integer, got {dur!r}"

    if not isinstance(target["needs_pharmacist_review"], bool):
        return None, None, "needs_pharmacist_review must be a boolean"

    return ocr_input, target, None


def _stratified_split(
    clean_rows: List[Tuple[str, Dict[str, Any], str]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Shuffle and split clean rows into train/val preserving needs_pharmacist_review ratio."""
    rng = random.Random(seed)
    true_bucket = [raw for raw, target, _ in clean_rows if target["needs_pharmacist_review"]]
    false_bucket = [raw for raw, target, _ in clean_rows if not target["needs_pharmacist_review"]]
    rng.shuffle(true_bucket)
    rng.shuffle(false_bucket)

    def _slice_bucket(bucket: List[str]) -> Tuple[List[str], List[str]]:
        if not bucket:
            return [], []
        if len(bucket) == 1:
            return bucket, []
        val_n = max(1, round(len(bucket) * val_ratio))
        if val_n >= len(bucket):
            val_n = len(bucket) - 1
        return bucket[val_n:], bucket[:val_n]

    tr_t, va_t = _slice_bucket(true_bucket)
    tr_f, va_f = _slice_bucket(false_bucket)

    train_lines = tr_t + tr_f
    val_lines = va_t + va_f
    rng.shuffle(train_lines)
    rng.shuffle(val_lines)
    return train_lines, val_lines


def compute_balance_stats(targets: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(targets)
    review_true = sum(1 for t in targets if t["needs_pharmacist_review"])
    review_false = total - review_true
    dosage_counts = dict(sorted(Counter(t["dosage_form"] for t in targets).items()))
    food_counts = dict(sorted(Counter(t["food_timing"] for t in targets).items()))
    return {
        "valid_rows": total,
        "needs_pharmacist_review_true": review_true,
        "needs_pharmacist_review_false": review_false,
        "needs_pharmacist_review_true_pct": round((review_true / total) * 100, 1) if total else 0.0,
        "needs_pharmacist_review_false_pct": round((review_false / total) * 100, 1) if total else 0.0,
        "dosage_form_counts": dosage_counts,
        "food_timing_counts": food_counts,
    }


def validate_and_split(
    input_path: str,
    out_dir: Optional[str] = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Validate input JSONL, write invalid rows if any, and output stratified 90/10 train/val files."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be strictly between 0 and 1.")

    target_dir = out_dir or os.path.dirname(os.path.abspath(input_path))
    os.makedirs(target_dir, exist_ok=True)

    train_path = os.path.join(target_dir, "medchitra_real_train.jsonl")
    val_path = os.path.join(target_dir, "medchitra_real_val.jsonl")
    invalid_path = os.path.join(target_dir, "medchitra_invalid.jsonl")

    clean_rows: List[Tuple[str, Dict[str, Any], str]] = []
    invalid_rows: List[Dict[str, Any]] = []
    total_lines = 0

    with open(input_path, "r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            total_lines += 1
            ocr_input, target, err = validate_row(stripped)
            if err or target is None or ocr_input is None:
                invalid_rows.append(
                    {
                        "line_number": line_num,
                        "error": err or "Unknown validation error",
                        "raw": stripped,
                    }
                )
            else:
                # Re-serialize cleanly as single-line JSON preserving original structure
                clean_rows.append((stripped, target, ocr_input))

    if invalid_rows:
        with open(invalid_path, "w", encoding="utf-8") as inv_fh:
            for item in invalid_rows:
                inv_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    elif os.path.exists(invalid_path):
        os.remove(invalid_path)

    train_lines, val_lines = _stratified_split(clean_rows, val_ratio=val_ratio, seed=seed)

    with open(train_path, "w", encoding="utf-8") as tr_fh:
        for raw_line in train_lines:
            tr_fh.write(raw_line + "\n")

    with open(val_path, "w", encoding="utf-8") as va_fh:
        for raw_line in val_lines:
            va_fh.write(raw_line + "\n")

    stats = compute_balance_stats([t for _, t, _ in clean_rows])
    return {
        "input_path": os.path.abspath(input_path),
        "total_rows": total_lines,
        "invalid_rows": len(invalid_rows),
        "train_rows": len(train_lines),
        "val_rows": len(val_lines),
        "train_path": train_path,
        "val_path": val_path,
        "invalid_path": invalid_path if invalid_rows else None,
        "invalid_samples": invalid_rows[:10],
        **stats,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    print(f"Input:   {report['input_path']}")
    print(
        f"Rows:    total={report['total_rows']} | valid={report['valid_rows']} | invalid={report['invalid_rows']}"
    )
    print(
        "Review:  "
        f"true={report['needs_pharmacist_review_true']} ({report['needs_pharmacist_review_true_pct']}%) | "
        f"false={report['needs_pharmacist_review_false']} ({report['needs_pharmacist_review_false_pct']}%)"
    )
    print(f"Forms:   {report['dosage_form_counts']}")
    print(
        f"Split:   train={report['train_rows']} -> {report['train_path']} | "
        f"val={report['val_rows']} -> {report['val_path']}"
    )
    if report["invalid_path"]:
        print(f"Invalid: {report['invalid_rows']} -> {report['invalid_path']}")


def main(argv: Optional[List[str]] = None) -> int:
    default_input = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "datasets", "medchitra_real.jsonl"
    )
    if not os.path.exists(default_input) and os.path.exists("medchitra_real.jsonl"):
        default_input = "medchitra_real.jsonl"

    parser = argparse.ArgumentParser(
        description="Validate medchitra_real.jsonl and create stratified 90/10 train/val splits."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=default_input,
        help="Path to medchitra_real.jsonl",
    )
    parser.add_argument("--out-dir", default=None, help="Directory for output JSONL files")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction (default 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random shuffle seed (default 42)")
    args = parser.parse_args(argv)

    try:
        report = validate_and_split(
            input_path=args.input,
            out_dir=args.out_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
