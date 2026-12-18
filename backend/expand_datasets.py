"""
Expand MedChitra's clinical prescription datasets from tiny seed files into a
comprehensive, deduplicated, leakage-free, stratified corpus (2,000+ lines)
covering Indian, South Asian (BD/Kaggle), US/UK, and Latin prescription conventions,
all 7 dosage forms, OCR noise, high-alert drugs, FDCs, and ambiguous/safety-flagged lines.

Outputs:
  - backend/datasets/rx_fewshot_seed.jsonl         (~54 multi-convention few-shot exemplars)
  - backend/datasets/medchitra_real.jsonl          (~2,100+ deduplicated 10-field chat rows)
  - backend/datasets/medchitra_real_train.jsonl    (~80% stratified train split)
  - backend/datasets/medchitra_real_val.jsonl      (~10% stratified validation split)
  - backend/datasets/medchitra_real_test.jsonl     (~10% held-out stratified test split)
  - backend/datasets/dataset_manifest.json         (summary counts, strata & leakage checks)

Run:
  backend/venv/bin/python backend/expand_datasets.py
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import drug_catalog
import validate_and_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
KAGGLE_RAW = DATA_DIR / "kaggle_raw"

SEED_PATH = DATA_DIR / "rx_fewshot_seed.jsonl"
REAL_PATH = DATA_DIR / "medchitra_real.jsonl"
TRAIN_PATH = DATA_DIR / "medchitra_real_train.jsonl"
VAL_PATH = DATA_DIR / "medchitra_real_val.jsonl"
TEST_PATH = DATA_DIR / "medchitra_real_test.jsonl"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"


def build_10field_prompt(raw_line: str) -> str:
    """Exact 10-field prompt expected by validate_and_split.py & Colab trainer."""
    return (
        "Extract structured dosing JSON from this prescription line. "
        "Fields: medicine_name, dosage_form, pill_color, pill_shape, "
        "morning_count, afternoon_count, night_count, food_timing, "
        "duration_days, needs_pharmacist_review.\n"
        f"Line: {raw_line}"
    )


def extract_raw_line(user_content: str) -> str:
    if "\nLine:" in user_content:
        return user_content.split("\nLine:", 1)[1].strip()
    if "Line:" in user_content:
        return user_content.split("Line:", 1)[1].strip()
    return user_content.strip()


def normalize_line_key(raw_line: str) -> str:
    return re.sub(r"\s+", " ", (raw_line or "").strip().lower())


def make_chat_row(raw_line: str, target: Dict[str, Any]) -> Dict[str, Any]:
    clean_target = {
        "medicine_name": str(target["medicine_name"]).strip(),
        "dosage_form": target["dosage_form"],
        "pill_color": target["pill_color"],
        "pill_shape": target["pill_shape"],
        "morning_count": int(target["morning_count"]),
        "afternoon_count": int(target["afternoon_count"]),
        "night_count": int(target["night_count"]),
        "food_timing": target["food_timing"],
        "duration_days": int(target["duration_days"]) if target["duration_days"] is not None else None,
        "needs_pharmacist_review": bool(target["needs_pharmacist_review"]),
    }
    return {
        "messages": [
            {"role": "user", "content": build_10field_prompt(raw_line.strip())},
            {"role": "assistant", "content": json.dumps(clean_target, ensure_ascii=False)},
        ]
    }


def _color_shape_for_form(dosage_form: str, catalog_entry: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    default_color = (catalog_entry or {}).get("default_color") or "white"
    default_shape = (catalog_entry or {}).get("default_shape") or "round"
    if default_color not in validate_and_split.VALID_PILL_COLORS:
        default_color = "other"
    if default_shape not in validate_and_split.VALID_PILL_SHAPES:
        default_shape = "other"

    if dosage_form in {"syrup", "drops", "injection", "inhaler", "other"}:
        return (default_color if default_color != "white" else "other", "other")
    if dosage_form == "capsule":
        return (default_color, "capsule")
    return (default_color, default_shape if default_shape != "capsule" else "oval")


def _compute_review_flag(
    medicine_name: str,
    dosage_form: str,
    morning: int,
    afternoon: int,
    night: int,
    duration_days: Optional[int],
    raw_line: str,
    strength_mg: Optional[float] = None,
) -> bool:
    low = f"{raw_line} {medicine_name}".lower()
    if "[?]" in raw_line or "illegible" in low or "unclear" in low:
        return True
    if any(tok in low for tok in ("1/2", "half", "0.5", "taper", "stat", "sos", "prn", "if needed")):
        return True
    if dosage_form == "injection":
        return True
    total_doses = morning + afternoon + night
    if total_doses == 0 or total_doses > 4:
        return True
    if duration_days is not None and duration_days > 60:
        return True

    cat = drug_catalog.lookup_drug(medicine_name)
    if cat:
        if cat.get("high_alert"):
            return True
        if cat.get("drug_class") in {
            "antihistamine",
            "anticoagulant",
            "antiplatelet",
            "opioid_analgesic",
            "benzodiazepine",
            "insulin",
            "sulfonylurea",
            "thyroid_hormone",
            "corticosteroid",
            "cardiac_glycoside",
            "dmard",
        }:
            return True
        max_daily = cat.get("max_daily_mg")
        if strength_mg and max_daily and (strength_mg * total_doses) > max_daily:
            return True
        # Plausibility check for Kaggle synthetic dose anomalies (e.g., Cetirizine 250mg or Atorvastatin 500mg)
        salt = cat.get("canonical_salt", "")
        if strength_mg is not None:
            implausible_high = {
                "cetirizine": 20,
                "atorvastatin": 80,
                "pantoprazole": 80,
                "omeprazole": 80,
                "diclofenac": 150,
            }
            implausible_low = {
                "metformin": 100,
                "amoxicillin": 100,
                "azithromycin": 100,
                "paracetamol": 100,
                "ibuprofen": 100,
            }
            if salt in implausible_high and strength_mg > implausible_high[salt]:
                return True
            if salt in implausible_low and strength_mg < implausible_low[salt]:
                return True
    else:
        return True

    return False


# ---------------------------------------------------------------------------
# 1. Expanded Multi-Convention Few-Shot Seed (~54 rows)
# ---------------------------------------------------------------------------

EXPANDED_FEWSHOT_SEEDS: List[Dict[str, Any]] = [
    # Indian Standard Shorthand
    {
        "style": "indian_shorthand",
        "raw_ocr_line": "Tab Dolo 650mg 1-0-1 PC x 5 days",
        "normalized": {
            "medicine_name": "Dolo 650mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "indian_shorthand",
        "raw_ocr_line": "Cap Pan-D 1-0-0 AC x 14 days",
        "normalized": {
            "medicine_name": "Pan-D", "dosage_form": "capsule", "pill_color": "yellow",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 14, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "indian_shorthand",
        "raw_ocr_line": "Tab Augmentin 625 Duo 1-0-1 PC x 5d",
        "normalized": {
            "medicine_name": "Augmentin 625 Duo", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "indian_shorthand",
        "raw_ocr_line": "Tab Azithral 500mg 1-0-0 PC x 3 days",
        "normalized": {
            "medicine_name": "Azithral 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "indian_shorthand",
        "raw_ocr_line": "Tab Glycomet-GP 1 1-0-0 AC x 30 days",
        "normalized": {
            "medicine_name": "Glycomet-GP 1", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "indian_spaced_dash",
        "raw_ocr_line": "Tab Combiflam 1 - 1 - 1 PC x 3 days",
        "normalized": {
            "medicine_name": "Combiflam", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "indian_spaced_dash",
        "raw_ocr_line": "Tab Shelcal 500mg 0 - 1 - 0 after lunch x 30d",
        "normalized": {
            "medicine_name": "Shelcal 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 0, "afternoon_count": 1, "night_count": 0,
            "food_timing": "after_food", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    # BD / TDS / OD / QID / HS Conventions
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Telma 40mg OD morning x 30 days",
        "normalized": {
            "medicine_name": "Telma 40mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Atorva 20mg HS x 30d",
        "normalized": {
            "medicine_name": "Atorva 20mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Zerodol-SP BD PC x 5 days",
        "normalized": {
            "medicine_name": "Zerodol-SP", "dosage_form": "tablet", "pill_color": "yellow",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Metrogyl 400mg TDS PC x 5 days",
        "normalized": {
            "medicine_name": "Metrogyl 400mg", "dosage_form": "tablet", "pill_color": "yellow",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Montair LC 1 tab HS x 10 days",
        "normalized": {
            "medicine_name": "Montair LC", "dosage_form": "tablet", "pill_color": "yellow",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 10, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "bd_tds_od",
        "raw_ocr_line": "Tab Rantac 150mg BD AC x 7 days",
        "normalized": {
            "medicine_name": "Rantac 150mg", "dosage_form": "tablet", "pill_color": "orange",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "before_food", "duration_days": 7, "needs_pharmacist_review": False,
        },
    },
    # South Asian / BD Real Kaggle Brand Exemplars
    {
        "style": "bd_kaggle_brand",
        "raw_ocr_line": "Tab Napa 500mg 1+0+1 PC x 5 days",
        "normalized": {
            "medicine_name": "Napa 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_kaggle_brand",
        "raw_ocr_line": "Cap Sergel 20mg 1+0+0 AC x 14 days",
        "normalized": {
            "medicine_name": "Sergel 20mg", "dosage_form": "capsule", "pill_color": "yellow",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 14, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_kaggle_brand",
        "raw_ocr_line": "Cap Maxpro 40mg 1+0+1 before meal x 14 days",
        "normalized": {
            "medicine_name": "Maxpro 40mg", "dosage_form": "capsule", "pill_color": "yellow",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "before_food", "duration_days": 14, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "bd_kaggle_brand",
        "raw_ocr_line": "Tab Monas 10mg 0+0+1 x 30 days",
        "normalized": {
            "medicine_name": "Monas 10mg", "dosage_form": "tablet", "pill_color": "yellow",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    # US / UK / Global Clinical Abbreviations
    {
        "style": "us_global",
        "raw_ocr_line": "Amoxicillin 500mg cap PO q8h x 7 days",
        "normalized": {
            "medicine_name": "Amoxicillin 500mg", "dosage_form": "capsule", "pill_color": "red",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "any_time", "duration_days": 7, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "us_global",
        "raw_ocr_line": "Metformin 500mg tab PO BID with meals #60",
        "normalized": {
            "medicine_name": "Metformin 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "with_food", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "us_global",
        "raw_ocr_line": "Omeprazole 20mg cap PO QAM 30min AC x 30d",
        "normalized": {
            "medicine_name": "Omeprazole 20mg", "dosage_form": "capsule", "pill_color": "blue",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "us_global",
        "raw_ocr_line": "Lisinopril 10mg tab PO daily x 90d",
        "normalized": {
            "medicine_name": "Lisinopril 10mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "any_time", "duration_days": 90, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "us_global",
        "raw_ocr_line": "Tab Rosuvastatin 10mg PO qhs x 30 days",
        "normalized": {
            "medicine_name": "Rosuvastatin 10mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    # Latin Sig / Traditional
    {
        "style": "latin_sig",
        "raw_ocr_line": "Sig: i tab PO bid pc x 10 days",
        "normalized": {
            "medicine_name": "Tablet (unspecified)", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 10, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "latin_sig",
        "raw_ocr_line": "Tab Ciprofloxacin 500mg Sig: i tab bid da no. 10",
        "normalized": {
            "medicine_name": "Ciprofloxacin 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "latin_sig",
        "raw_ocr_line": "Tab Diclofenac 50mg ii tab stat then i tab tid cc x 5d",
        "normalized": {
            "medicine_name": "Diclofenac 50mg", "dosage_form": "tablet", "pill_color": "orange",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "with_food", "duration_days": 5, "needs_pharmacist_review": True,
        },
    },
    # Empty stomach / special timing
    {
        "style": "empty_stomach",
        "raw_ocr_line": "Tab Thyronorm 50mcg 1-0-0 empty stomach x 30 days",
        "normalized": {
            "medicine_name": "Thyronorm 50mcg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "empty_stomach", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "empty_stomach",
        "raw_ocr_line": "Tab Eltroxin 75mcg 1 tab QAM 45min before breakfast",
        "normalized": {
            "medicine_name": "Eltroxin 75mcg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "empty_stomach", "duration_days": None, "needs_pharmacist_review": True,
        },
    },
    # Syrups, Drops, Inhalers, Injections, Other
    {
        "style": "liquid_syrup",
        "raw_ocr_line": "Syp Ascoril LS 5ml 1-1-1 PC x 5 days",
        "normalized": {
            "medicine_name": "Ascoril LS Syrup", "dosage_form": "syrup", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "liquid_syrup",
        "raw_ocr_line": "Syp Cremaffin 15ml HS x 7 days",
        "normalized": {
            "medicine_name": "Cremaffin Syrup", "dosage_form": "syrup", "pill_color": "other",
            "pill_shape": "other", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 7, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "liquid_syrup",
        "raw_ocr_line": "Syp Duphalac 10ml BD x 10 days",
        "normalized": {
            "medicine_name": "Duphalac Syrup", "dosage_form": "syrup", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 10, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "eye_ear_drops",
        "raw_ocr_line": "E/D Refresh Tears 2 drops QID both eyes x 14 days",
        "normalized": {
            "medicine_name": "Refresh Tears Eye Drops", "dosage_form": "drops", "pill_color": "other",
            "pill_shape": "other", "morning_count": 2, "afternoon_count": 1, "night_count": 1,
            "food_timing": "any_time", "duration_days": 14, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "eye_ear_drops",
        "raw_ocr_line": "Moxifloxacin 0.5% eye drops 1 drop TDS x 7d",
        "normalized": {
            "medicine_name": "Moxifloxacin Eye Drops", "dosage_form": "drops", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 1, "night_count": 1,
            "food_timing": "any_time", "duration_days": 7, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "inhaler_respiratory",
        "raw_ocr_line": "Asthalin Inhaler 2 puffs BD & SOS x 30 days",
        "normalized": {
            "medicine_name": "Asthalin Inhaler", "dosage_form": "inhaler", "pill_color": "blue",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "inhaler_respiratory",
        "raw_ocr_line": "Foracort 200 Rotacap 1 cap inhale BD x 30 days",
        "normalized": {
            "medicine_name": "Foracort 200", "dosage_form": "inhaler", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "injection_high_alert",
        "raw_ocr_line": "Inj Lantus 14 units SC HS daily x 30 days",
        "normalized": {
            "medicine_name": "Lantus Insulin", "dosage_form": "injection", "pill_color": "other",
            "pill_shape": "other", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "injection_high_alert",
        "raw_ocr_line": "Inj Ceftriaxone 1g IV BD x 5 days",
        "normalized": {
            "medicine_name": "Ceftriaxone 1g", "dosage_form": "injection", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 5, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "other_topical_sachet",
        "raw_ocr_line": "ORS Sachet 1 pouch in 1L water SOS x 3 days",
        "normalized": {
            "medicine_name": "ORS Sachet", "dosage_form": "other", "pill_color": "other",
            "pill_shape": "other", "morning_count": 1, "afternoon_count": 1, "night_count": 0,
            "food_timing": "any_time", "duration_days": 3, "needs_pharmacist_review": True,
        },
    },
    # High-Alert & Safety Edge Cases
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Warfarin 5mg 0-0-1 daily INR check",
        "normalized": {
            "medicine_name": "Warfarin 5mg", "dosage_form": "tablet", "pill_color": "orange",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Methotrexate 7.5mg once weekly Sunday morning",
        "normalized": {
            "medicine_name": "Methotrexate 7.5mg", "dosage_form": "tablet", "pill_color": "yellow",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "after_food", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Alprazolam 0.25mg 0-0-1 HS x 7 days",
        "normalized": {
            "medicine_name": "Alprazolam 0.25mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 0, "afternoon_count": 0, "night_count": 1,
            "food_timing": "any_time", "duration_days": 7, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Ecosprin 75mg 0-1-0 after lunch x 30 days",
        "normalized": {
            "medicine_name": "Ecosprin 75mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 1, "night_count": 0,
            "food_timing": "after_food", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Clopidogrel 75mg 0-1-0 PC x 30 days",
        "normalized": {
            "medicine_name": "Clopidogrel 75mg", "dosage_form": "tablet", "pill_color": "orange",
            "pill_shape": "round", "morning_count": 0, "afternoon_count": 1, "night_count": 0,
            "food_timing": "after_food", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "high_alert",
        "raw_ocr_line": "Tab Digoxin 0.25mg 1-0-0 daily (5d/week) x 30d",
        "normalized": {
            "medicine_name": "Digoxin 0.25mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "any_time", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "taper_fractional",
        "raw_ocr_line": "Tab Wysolone 10mg 1 tab BD x 5d then 1/2 tab OD x 5d",
        "normalized": {
            "medicine_name": "Wysolone 10mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 10, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "taper_fractional",
        "raw_ocr_line": "Tab Metoprolol XL 25mg 1/2 tab OD morning x 30d",
        "normalized": {
            "medicine_name": "Metoprolol XL 25mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "after_food", "duration_days": 30, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "illegible_unclear",
        "raw_ocr_line": "Tab Azith[?] 500mg [illegible dose] x 3d",
        "normalized": {
            "medicine_name": "Azithromycin 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "any_time", "duration_days": 3, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "illegible_unclear",
        "raw_ocr_line": "Cap [?] 20mg 1-0-0 AC x 14 days",
        "normalized": {
            "medicine_name": "Unknown Capsule 20mg", "dosage_form": "capsule", "pill_color": "other",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 14, "needs_pharmacist_review": True,
        },
    },
    {
        "style": "ocr_noisy",
        "raw_ocr_line": "Tab DoIo 65Omg 1-O-1 PC x 5days",
        "normalized": {
            "medicine_name": "Dolo 650mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "ocr_noisy",
        "raw_ocr_line": "Cap PanD 1-O-O before food x 7d",
        "normalized": {
            "medicine_name": "Pan-D", "dosage_form": "capsule", "pill_color": "yellow",
            "pill_shape": "capsule", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 7, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "ocr_noisy",
        "raw_ocr_line": "Tab Paracetmol 500rng l-0-l after meal x 5 d",
        "normalized": {
            "medicine_name": "Paracetamol 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 0, "night_count": 1,
            "food_timing": "after_food", "duration_days": 5, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "four_slot_schedule",
        "raw_ocr_line": "Tab Paracetamol 500mg 1-1-1-1 PC x 3 days",
        "normalized": {
            "medicine_name": "Paracetamol 500mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "oval", "morning_count": 1, "afternoon_count": 2, "night_count": 1,
            "food_timing": "after_food", "duration_days": 3, "needs_pharmacist_review": False,
        },
    },
    {
        "style": "prn_sos",
        "raw_ocr_line": "Tab Ondem 4mg SOS for nausea x 3 days",
        "normalized": {
            "medicine_name": "Ondem 4mg", "dosage_form": "tablet", "pill_color": "white",
            "pill_shape": "round", "morning_count": 1, "afternoon_count": 0, "night_count": 0,
            "food_timing": "before_food", "duration_days": 3, "needs_pharmacist_review": True,
        },
    },
]


def _apply_ocr_noise(line: str, rng: random.Random) -> str:
    """Apply realistic camera/handwriting OCR artifacts while keeping clinical meaning."""
    out = line
    transforms = [
        lambda s: re.sub(r"\b1-0-1\b", "1-O-1", s),
        lambda s: re.sub(r"\b1-0-0\b", "l-0-0", s),
        lambda s: re.sub(r"\b0-0-1\b", "0-0-I", s),
        lambda s: s.replace("mg", "rng") if "mg" in s else s,
        lambda s: re.sub(r"\s+", " ", s).replace("Tab ", "Tab. "),
        lambda s: re.sub(r"\s+", " ", s).replace("Cap ", "Cap. "),
        lambda s: s.replace(" x ", " X "),
        lambda s: re.sub(r"(\d+)\s*days", r"\1d", s),
        lambda s: re.sub(r"\bTab\s+([A-Z][a-z]+)", r"Tab\1", s),
        lambda s: s.replace("0", "O", 1) if "0" in s else s,
    ]
    chosen = rng.sample(transforms, k=rng.choice([1, 2]))
    for fn in chosen:
        out = fn(out)
    return re.sub(r"\s+", " ", out).strip()


# ---------------------------------------------------------------------------
# 2. Source Loaders & Multi-Convention Generators
# ---------------------------------------------------------------------------

def _collect_existing_real_rows(seen: set) -> List[Dict[str, Any]]:
    """Preserve existing verified unique rows from medchitra_real.jsonl."""
    collected: List[Dict[str, Any]] = []
    if not REAL_PATH.exists():
        return collected
    for raw in REAL_PATH.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        ocr_line, ans, err = validate_and_split.validate_row(raw)
        if err or not ocr_line or not ans:
            continue
        line = ocr_line
        # Skip legacy 1-0-1-0 broken night_count=0 bug if present
        if "1-0-1-0" in line and ans.get("night_count") == 0 and ans.get("afternoon_count") == 0:
            continue
        key = normalize_line_key(line)
        if key in seen:
            continue
        seen.add(key)
        collected.append({
            "raw_line": line,
            "target": ans,
            "style": "existing_real",
            "source": "existing_medchitra_real",
        })
    return collected


def _collect_kaggle_synthetic_combos(seen: set, rng: random.Random) -> List[Dict[str, Any]]:
    """
    Use all 250 unique (medicine, dosage, frequency) combos from Kaggle
    priyanshuyav13 synthetic prescription dataset + realistic variants (~750 rows).
    """
    csv_path = KAGGLE_RAW / "priyanshuyav13__synthetic-medical-prescription-ocr-dataset" / "synthetic_prescription_dataset" / "labels.csv"
    if not csv_path.exists():
        return []

    combos = sorted({
        (r["medicine"].strip(), r["dosage"].strip(), r["frequency"].strip())
        for r in csv.DictReader(csv_path.open(encoding="utf-8"))
        if r.get("medicine") and r.get("dosage") and r.get("frequency")
    })

    food_by_salt = {
        "omeprazole": "before_food",
        "pantoprazole": "before_food",
        "metformin": "with_food",
        "ibuprofen": "after_food",
        "diclofenac": "after_food",
        "paracetamol": "after_food",
        "amoxicillin": "after_food",
        "azithromycin": "after_food",
        "atorvastatin": "any_time",
        "cetirizine": "any_time",
    }
    form_by_salt = {
        "omeprazole": "capsule",
        "pantoprazole": "tablet",
        "amoxicillin": "capsule",
    }
    freq_variants = {
        "1-0-1": [("1-0-1", "PC"), ("BD", "PC"), ("PO q12h", "with food"), ("1+0+1", "after meal")],
        "0-1-0": [("0-1-0", "PC"), ("OD afternoon", "after lunch"), ("0+1+0", "")],
        "1-1-1": [("1-1-1", "PC"), ("TDS", "PC"), ("PO q8h", "after meal"), ("1+1+1", "")],
        "0-0-1": [("0-0-1", ""), ("HS", ""), ("1 tab qhs", ""), ("0+0+1", "")],
        "1-0-0": [("1-0-0", "AC"), ("OD morning", "before meal"), ("1 tab qam", ""), ("1+0+0", "")],
    }

    rows: List[Dict[str, Any]] = []
    for med, dose, freq in combos:
        m_num = re.match(r"(\d+(?:\.\d+)?)", dose)
        strength_mg = float(m_num.group(1)) if m_num else None
        parts = [int(x) for x in freq.split("-")]
        morning, afternoon, night = parts[0], parts[1], parts[2]
        salt_low = med.lower()
        dosage_form = form_by_salt.get(salt_low, "tablet")
        prefix = "Cap" if dosage_form == "capsule" else "Tab"
        cat = drug_catalog.lookup_drug(med)
        pill_color, pill_shape = _color_shape_for_form(dosage_form, cat)
        default_food = food_by_salt.get(salt_low, "after_food")
        durations = [3, 5, 7, 10, 14, 30]

        variants = freq_variants.get(freq, [(freq, "")])
        for idx, (freq_tok, food_tok) in enumerate(variants):
            dur = rng.choice(durations)
            dur_str = f" x {dur} days" if idx % 2 == 0 else f" x {dur}d"
            ft = default_food if food_tok else "any_time"
            if food_tok == "before meal":
                ft = "before_food"
            elif food_tok in {"with food", "after meal", "PC", "after lunch"}:
                ft = "after_food" if food_tok != "with food" else "with_food"
            elif food_tok == "AC":
                ft = "before_food"

            if "PO" in freq_tok or "qhs" in freq_tok or "qam" in freq_tok:
                raw_line = f"{med} {dose} {dosage_form[:3]} {freq_tok}" + (f" {food_tok}" if food_tok else "") + dur_str
                style = "kaggle_us_variant"
            else:
                raw_line = f"{prefix} {med} {dose} {freq_tok}" + (f" {food_tok}" if food_tok else "") + dur_str
                style = "kaggle_indian_variant"

            if idx == 2 and rng.random() < 0.45:
                raw_line = _apply_ocr_noise(raw_line, rng)
                style = "kaggle_ocr_noisy"

            key = normalize_line_key(raw_line)
            if key in seen:
                continue
            seen.add(key)

            needs_rev = _compute_review_flag(
                f"{med} {dose}", dosage_form, morning, afternoon, night, dur, raw_line, strength_mg=strength_mg
            )
            rows.append({
                "raw_line": raw_line,
                "target": {
                    "medicine_name": f"{med} {dose}",
                    "dosage_form": dosage_form,
                    "pill_color": pill_color,
                    "pill_shape": pill_shape,
                    "morning_count": morning,
                    "afternoon_count": afternoon,
                    "night_count": night,
                    "food_timing": ft,
                    "duration_days": dur,
                    "needs_pharmacist_review": needs_rev,
                },
                "style": style,
                "source": "kaggle_priyanshuyav13",
            })
    return rows


def _collect_kaggle_bd_brands(seen: set, rng: random.Random) -> List[Dict[str, Any]]:
    """
    Generate realistic prescription lines for all 78 unique South Asian handwritten
    brand -> generic pairs from mamun1113/doctors-handwritten-prescription-bd-dataset (~468 rows).
    """
    bd_root = (
        KAGGLE_RAW
        / "mamun1113__doctors-handwritten-prescription-bd-dataset"
        / "Doctor’s Handwritten Prescription BD dataset"
    )
    if not bd_root.exists():
        return []

    pairs = sorted({
        (r["MEDICINE_NAME"].strip(), r["GENERIC_NAME"].strip())
        for p in bd_root.rglob("*_labels.csv")
        for r in csv.DictReader(p.open(encoding="utf-8"))
        if r.get("MEDICINE_NAME") and r.get("GENERIC_NAME")
    })

    # Typical strengths / dosage forms for the 15 BD dataset generics
    generic_defaults = {
        "paracetamol": ("500mg", "tablet", "after_food", [(1, 0, 1, 5), (1, 1, 1, 3)]),
        "aceclofenac": ("100mg", "tablet", "after_food", [(1, 0, 1, 5), (1, 0, 0, 7)]),
        "cetirizine": ("10mg", "tablet", "any_time", [(0, 0, 1, 7), (0, 0, 1, 10)]),
        "fexofenadine": ("120mg", "tablet", "any_time", [(0, 0, 1, 10), (1, 0, 0, 14)]),
        "montelukast": ("10mg", "tablet", "any_time", [(0, 0, 1, 30), (0, 0, 1, 15)]),
        "omeprazole": ("20mg", "capsule", "before_food", [(1, 0, 0, 14), (1, 0, 1, 14)]),
        "esomeprazole": ("20mg", "capsule", "before_food", [(1, 0, 0, 14), (1, 0, 1, 14)]),
        "pantoprazole": ("40mg", "tablet", "before_food", [(1, 0, 0, 14), (1, 0, 1, 28)]),
        "rabeprazole": ("20mg", "tablet", "before_food", [(1, 0, 0, 14), (1, 0, 1, 21)]),
        "domperidone": ("10mg", "tablet", "before_food", [(1, 1, 1, 7), (1, 0, 1, 10)]),
        "azithromycin": ("500mg", "tablet", "after_food", [(1, 0, 0, 3), (1, 0, 0, 5)]),
        "amoxicillin": ("500mg", "capsule", "after_food", [(1, 1, 1, 7), (1, 0, 1, 7)]),
        "ciprofloxacin": ("500mg", "tablet", "any_time", [(1, 0, 1, 7), (1, 0, 1, 5)]),
        "cefixime": ("200mg", "capsule", "after_food", [(1, 0, 1, 7), (1, 0, 1, 10)]),
        "amoxicillin+clavulanic acid": ("625mg", "tablet", "after_food", [(1, 0, 1, 7), (1, 0, 1, 5)]),
        "calcium": ("500mg", "tablet", "after_food", [(0, 1, 0, 30), (1, 0, 1, 30)]),
    }

    rows: List[Dict[str, Any]] = []
    for brand, generic in pairs:
        gen_low = generic.lower().strip()
        strength, form, food, scheds = generic_defaults.get(
            gen_low, ("500mg", "tablet", "after_food", [(1, 0, 1, 5)])
        )
        prefix = "Cap" if form == "capsule" else "Tab"
        cat = drug_catalog.lookup_drug(brand) or drug_catalog.lookup_drug(generic)
        pill_color, pill_shape = _color_shape_for_form(form, cat)

        m_num = re.match(r"(\d+(?:\.\d+)?)", strength)
        strength_mg = float(m_num.group(1)) if m_num else None

        templates = [
            lambda b, s, m, a, n, f, d: (f"{prefix} {b} {s} {m}-{a}-{n} {'PC' if f=='after_food' else ('AC' if f=='before_food' else '')} x {d} days", "kaggle_bd_dash"),
            lambda b, s, m, a, n, f, d: (f"{prefix} {b} {s} {m}+{a}+{n} {'after meal' if f=='after_food' else ('before meal' if f=='before_food' else '')} x {d}d", "kaggle_bd_plus"),
            lambda b, s, m, a, n, f, d: (f"{prefix} {b} {s} {'TDS' if m+a+n==3 else ('BD' if m+a+n==2 else ('HS' if n==1 else 'OD'))} {'PC' if f=='after_food' else ('AC' if f=='before_food' else '')} x {d} days", "kaggle_bd_latin"),
            lambda b, s, m, a, n, f, d: (_apply_ocr_noise(f"{prefix} {b} {s} {m}-{a}-{n} x {d} days", rng), "kaggle_bd_ocr_noisy"),
        ]
        for idx, tmpl in enumerate(templates):
            m, a, n, dur = scheds[idx % len(scheds)]
            ft = food if (idx < 3 or rng.random() < 0.7) else "any_time"
            raw_line, style = tmpl(brand, strength, m, a, n, ft, dur)
            raw_line = re.sub(r"\s+", " ", raw_line).strip()
            # Keep food_timing faithful to line wording
            if "PC" not in raw_line and "after" not in raw_line and "AC" not in raw_line and "before" not in raw_line:
                ft = "any_time"
            key = normalize_line_key(raw_line)
            if key in seen:
                continue
            seen.add(key)

            med_full = f"{brand} {strength}"
            needs_rev = _compute_review_flag(
                med_full, form, m, a, n, dur, raw_line, strength_mg=strength_mg
            )
            rows.append({
                "raw_line": raw_line,
                "target": {
                    "medicine_name": med_full,
                    "dosage_form": form,
                    "pill_color": pill_color,
                    "pill_shape": pill_shape,
                    "morning_count": m,
                    "afternoon_count": a,
                    "night_count": n,
                    "food_timing": ft,
                    "duration_days": dur,
                    "needs_pharmacist_review": needs_rev,
                },
                "style": style,
                "source": "kaggle_bd_handwritten_brands",
            })
    return rows


def _collect_comprehensive_clinical_corpus(seen: set, rng: random.Random) -> List[Dict[str, Any]]:
    """
    Generate diverse multi-formulation, multi-convention, FDC, high-alert,
    pediatric/syrup/drops/inhaler/injection, tapering, and noisy clinical rows (~950 rows)
    drawn from MedChitra's 151-drug catalog.
    """
    specs: List[Tuple[str, str, str, int, int, int, str, Optional[int], bool, str]] = [
        # (medicine_name, form, prefix, m, a, n, food, dur, force_review, category)
        # Tablets - chronic & acute Indian/global
        ("Telma 40mg", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "cardio"),
        ("Telma-H", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "fdc"),
        ("Telma-AM", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "fdc"),
        ("Amlopress 5mg", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "cardio"),
        ("Concor 5mg", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "cardio"),
        ("Metolar XR 25mg", "tablet", "Tab", 1, 0, 0, "after_food", 30, False, "cardio"),
        ("Lasix 40mg", "tablet", "Tab", 1, 0, 0, "any_time", 14, True, "diuretic"),
        ("Dytor 10mg", "tablet", "Tab", 1, 0, 0, "any_time", 14, True, "diuretic"),
        ("Atorva 10mg", "tablet", "Tab", 0, 0, 1, "any_time", 30, False, "lipid"),
        ("Rosuvas 10mg", "tablet", "Tab", 0, 0, 1, "any_time", 30, False, "lipid"),
        ("Ecosprin 75mg", "tablet", "Tab", 0, 1, 0, "after_food", 30, True, "antiplatelet"),
        ("Ecosprin AV 75", "tablet", "Tab", 0, 0, 1, "after_food", 30, True, "fdc"),
        ("Clopilet 75mg", "tablet", "Tab", 0, 1, 0, "after_food", 30, True, "antiplatelet"),
        ("Brilinta 90mg", "tablet", "Tab", 1, 0, 1, "any_time", 30, True, "antiplatelet"),
        ("Glycomet 500mg", "tablet", "Tab", 1, 0, 1, "with_food", 30, False, "diabetes"),
        ("Glycomet-GP 2", "tablet", "Tab", 1, 0, 0, "before_food", 30, True, "fdc"),
        ("Janumet 50/500mg", "tablet", "Tab", 1, 0, 1, "with_food", 30, False, "fdc"),
        ("Jardiance 10mg", "tablet", "Tab", 1, 0, 0, "any_time", 30, False, "diabetes"),
        ("Thyronorm 25mcg", "tablet", "Tab", 1, 0, 0, "empty_stomach", 30, True, "thyroid"),
        ("Thyronorm 50mcg", "tablet", "Tab", 1, 0, 0, "empty_stomach", 30, True, "thyroid"),
        ("Thyronorm 100mcg", "tablet", "Tab", 1, 0, 0, "empty_stomach", 30, True, "thyroid"),
        ("Eltroxin 50mcg", "tablet", "Tab", 1, 0, 0, "empty_stomach", 30, True, "thyroid"),
        ("Dolo 650mg", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "analgesic"),
        ("Crocin Advance 500mg", "tablet", "Tab", 1, 1, 1, "after_food", 3, False, "analgesic"),
        ("Combiflam", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "fdc"),
        ("Zerodol-P", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "fdc"),
        ("Zerodol-SP", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "fdc"),
        ("Ultracet", "tablet", "Tab", 1, 0, 1, "after_food", 5, True, "opioid_fdc"),
        ("Augmentin 625 Duo", "tablet", "Tab", 1, 0, 1, "after_food", 7, False, "antibiotic_fdc"),
        ("Clavam 625", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "antibiotic_fdc"),
        ("Azithral 500mg", "tablet", "Tab", 1, 0, 0, "after_food", 3, False, "antibiotic"),
        ("Taxim-O 200mg", "tablet", "Tab", 1, 0, 1, "after_food", 5, False, "antibiotic"),
        ("Ciplox 500mg", "tablet", "Tab", 1, 0, 1, "any_time", 7, False, "antibiotic"),
        ("Levoflox 500mg", "tablet", "Tab", 1, 0, 0, "any_time", 5, False, "antibiotic"),
        ("Flagyl 400mg", "tablet", "Tab", 1, 1, 1, "after_food", 5, False, "antibiotic"),
        ("Montair LC", "tablet", "Tab", 0, 0, 1, "any_time", 10, True, "resp_fdc"),
        ("Allegra 120mg", "tablet", "Tab", 0, 0, 1, "any_time", 10, False, "antihistamine"),
        ("Okacet 10mg", "tablet", "Tab", 0, 0, 1, "any_time", 5, True, "antihistamine"),
        ("Rantac 150mg", "tablet", "Tab", 1, 0, 1, "before_food", 7, False, "gi"),
        ("Dolo 500mg", "tablet", "Tab", 1, 1, 1, "after_food", 3, False, "analgesic"),
        ("Shelcal 500mg", "tablet", "Tab", 0, 1, 0, "after_food", 30, False, "supplement"),
        ("Neurobion Forte", "tablet", "Tab", 1, 0, 0, "after_food", 30, False, "supplement"),
        ("Limcee 500mg", "tablet", "Tab", 1, 0, 0, "after_food", 14, False, "supplement"),
        ("Orofer XT", "tablet", "Tab", 0, 1, 0, "after_food", 30, False, "supplement"),
        ("Ondem 4mg", "tablet", "Tab", 1, 0, 1, "before_food", 3, False, "gi"),
        ("Warfarin 5mg", "tablet", "Tab", 0, 0, 1, "any_time", 30, True, "high_alert"),
        ("Acitrom 2mg", "tablet", "Tab", 0, 0, 1, "any_time", 30, True, "high_alert"),
        ("Eliquis 5mg", "tablet", "Tab", 1, 0, 1, "any_time", 30, True, "high_alert"),
        ("Methotrexate 7.5mg", "tablet", "Tab", 1, 0, 0, "after_food", 30, True, "high_alert"),
        ("Digoxin 0.25mg", "tablet", "Tab", 1, 0, 0, "any_time", 30, True, "high_alert"),
        ("Alprazolam 0.25mg", "tablet", "Tab", 0, 0, 1, "any_time", 7, True, "high_alert"),
        ("Clonazepam 0.5mg", "tablet", "Tab", 0, 0, 1, "any_time", 14, True, "high_alert"),
        ("Wysolone 10mg", "tablet", "Tab", 1, 0, 0, "after_food", 7, True, "steroid"),
        # Capsules
        ("Pan-D", "capsule", "Cap", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Pan-40", "tablet", "Tab", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Omez 20mg", "capsule", "Cap", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Omez-D", "capsule", "Cap", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Razo-D", "capsule", "Cap", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Nexpro RD 40", "capsule", "Cap", 1, 0, 0, "before_food", 14, False, "gi"),
        ("Mox 500mg", "capsule", "Cap", 1, 1, 1, "after_food", 5, False, "antibiotic"),
        ("Doxycycline 100mg", "capsule", "Cap", 1, 0, 1, "after_food", 7, False, "antibiotic"),
        ("Becosules", "capsule", "Cap", 1, 0, 0, "after_food", 15, False, "supplement"),
        ("Evion 400mg", "capsule", "Cap", 0, 0, 1, "after_food", 30, False, "supplement"),
        ("D Rise 60K", "capsule", "Cap", 1, 0, 0, "after_food", 30, True, "weekly"),
        ("Pregabalin 75mg", "capsule", "Cap", 0, 0, 1, "any_time", 14, True, "cns"),
        ("Gabapentin 300mg", "capsule", "Cap", 0, 0, 1, "any_time", 14, True, "cns"),
        # Syrups
        ("Ascoril LS Syrup", "syrup", "Syp", 1, 1, 1, "after_food", 5, False, "syrup"),
        ("Grilinctus Syrup", "syrup", "Syp", 1, 1, 1, "after_food", 5, False, "syrup"),
        ("Benadryl Syrup", "syrup", "Syp", 1, 0, 1, "after_food", 5, True, "syrup"),
        ("Digene Gel", "syrup", "Syp", 1, 1, 1, "after_food", 7, False, "syrup"),
        ("Gelusil MPS", "syrup", "Syp", 1, 0, 1, "after_food", 7, False, "syrup"),
        ("Cremaffin Syrup", "syrup", "Syp", 0, 0, 1, "any_time", 7, False, "syrup"),
        ("Duphalac Syrup", "syrup", "Syp", 1, 0, 1, "any_time", 10, False, "syrup"),
        ("Zincovit Syrup", "syrup", "Syp", 0, 1, 0, "after_food", 15, False, "syrup"),
        ("Calpol 250 Suspension", "syrup", "Syp", 1, 1, 1, "after_food", 3, False, "syrup"),
        ("Azithral 200 Syrup", "syrup", "Syp", 1, 0, 0, "after_food", 3, False, "syrup"),
        ("Augmentin Duo Syrup", "syrup", "Syp", 1, 0, 1, "after_food", 5, False, "syrup"),
        ("Liv 52 Syrup", "syrup", "Syp", 1, 0, 1, "after_food", 15, False, "syrup"),
        # Drops
        ("Refresh Tears Eye Drops", "drops", "E/D", 2, 1, 1, "any_time", 14, False, "drops"),
        ("Moxifloxacin Eye Drops", "drops", "E/D", 1, 1, 1, "any_time", 7, False, "drops"),
        ("Ciplox Eye Drops", "drops", "E/D", 1, 1, 1, "any_time", 7, False, "drops"),
        ("Toba Eye Drops", "drops", "E/D", 1, 1, 1, "any_time", 7, False, "drops"),
        ("Otrivin Nasal Drops", "drops", "N/D", 1, 0, 1, "any_time", 5, False, "drops"),
        ("Nasivion Adult Drops", "drops", "N/D", 1, 0, 1, "any_time", 5, False, "drops"),
        ("Candibiotic Ear Drops", "drops", "Ear Drops", 1, 1, 1, "any_time", 7, False, "drops"),
        ("Solvin Cold Drops", "drops", "Drops", 1, 1, 1, "after_food", 5, False, "drops"),
        # Inhalers
        ("Asthalin Inhaler", "inhaler", "MDI", 1, 0, 1, "any_time", 30, True, "inhaler"),
        ("Budecort 200 Inhaler", "inhaler", "MDI", 1, 0, 1, "any_time", 30, False, "inhaler"),
        ("Foracort 200", "inhaler", "Rotacap", 1, 0, 1, "any_time", 30, False, "inhaler"),
        ("Seroflo 250 Inhaler", "inhaler", "MDI", 1, 0, 1, "any_time", 30, False, "inhaler"),
        ("Tiova Rotacap", "inhaler", "Rotacap", 1, 0, 0, "any_time", 30, False, "inhaler"),
        ("Duolin Inhaler", "inhaler", "MDI", 1, 0, 1, "any_time", 15, True, "inhaler"),
        # Injections
        ("Lantus Insulin", "injection", "Inj", 0, 0, 1, "any_time", 30, True, "injection"),
        ("Human Mixtard 30/70", "injection", "Inj", 1, 0, 1, "before_food", 30, True, "injection"),
        ("NovoRapid FlexPen", "injection", "Inj", 1, 1, 1, "before_food", 30, True, "injection"),
        ("Ceftriaxone 1g", "injection", "Inj", 1, 0, 1, "any_time", 5, True, "injection"),
        ("Pantop IV 40mg", "injection", "Inj", 1, 0, 0, "before_food", 3, True, "injection"),
        ("Emeset 4mg Inj", "injection", "Inj", 1, 0, 1, "any_time", 3, True, "injection"),
        ("Clexane 40mg", "injection", "Inj", 1, 0, 0, "any_time", 7, True, "injection"),
        ("Neurobion Inj", "injection", "Inj", 1, 0, 0, "any_time", 5, True, "injection"),
        # Other (Sachets, Powders, Creams, Gargles)
        ("ORS Sachet", "other", "Sachet", 1, 1, 0, "any_time", 3, True, "other"),
        ("Econorm Sachet", "other", "Sachet", 1, 0, 1, "after_food", 5, False, "other"),
        ("Uprise-D3 Sachet", "other", "Sachet", 1, 0, 0, "after_food", 30, True, "other"),
        ("Fybogel Husk", "other", "Powder", 0, 0, 1, "after_food", 14, False, "other"),
        ("Betadine Gargle", "other", "Gargle", 1, 1, 1, "after_food", 5, False, "other"),
        ("Candid-B Cream", "other", "Cream", 1, 0, 1, "any_time", 14, False, "other"),
        ("Volini Gel", "other", "Gel", 1, 0, 1, "any_time", 7, False, "other"),
    ]

    food_phrases = {
        "before_food": ["AC", "before food", "before meal", "1/2 hr AC"],
        "after_food": ["PC", "after food", "after meals", "after meal"],
        "with_food": ["CC", "with food", "with meals"],
        "empty_stomach": ["empty stomach", "early morning fasting"],
        "any_time": ["", "daily", ""]
    }

    rows: List[Dict[str, Any]] = []
    for med, form, prefix, m, a, n, food, dur, force_rev, cat_name in specs:
        cat = drug_catalog.lookup_drug(med)
        pill_color, pill_shape = _color_shape_for_form(form, cat)
        total = m + a + n

        # Determine shorthand variants per item
        freq_styles: List[Tuple[str, str]] = [
            (f"{m}-{a}-{n}", "indian_dash"),
            (f"{m} - {a} - {n}", "indian_spaced_dash"),
        ]
        if total == 1 and n == 1:
            freq_styles.append(("HS", "bd_tds_od"))
            freq_styles.append(("PO qhs", "us_global"))
        elif total == 1 and m == 1:
            freq_styles.append(("OD", "bd_tds_od"))
            freq_styles.append(("PO QAM", "us_global"))
        elif total == 1 and a == 1:
            freq_styles.append(("0-1-0 after lunch", "indian_dash"))
        elif total == 2 and m == 1 and n == 1:
            freq_styles.append(("BD", "bd_tds_od"))
            freq_styles.append(("PO q12h", "us_global"))
        elif total == 3:
            freq_styles.append(("TDS", "bd_tds_od"))
            freq_styles.append(("PO q8h", "us_global"))
        elif total >= 4:
            freq_styles.append(("QID", "bd_tds_od"))

        # Add extra formulation hints for syrups/drops/inhalers/injections/other
        dose_unit_hint = ""
        if form == "syrup":
            dose_unit_hint = " 5ml" if "15ml" not in med else ""
        elif form == "drops":
            dose_unit_hint = " 2 drops" if m == 2 else " 1 drop"
        elif form == "inhaler":
            dose_unit_hint = " 2 puffs" if prefix == "MDI" else " 1 cap inhale"
        elif form == "injection":
            dose_unit_hint = " SC" if "Insulin" in med or "Mixtard" in med or "FlexPen" in med or "Clexane" in med else " IV/IM"

        for idx, (ftok, style_name) in enumerate(freq_styles):
            food_tok = rng.choice(food_phrases[food])
            ft_actual = food if food_tok else "any_time"
            # Preserve empty_stomach wording
            if food == "empty_stomach":
                food_tok = "empty stomach" if idx % 2 == 0 else "30min before breakfast"
                ft_actual = "empty_stomach"

            dur_tok = f" x {dur} days" if dur and idx % 2 == 0 else (f" x {dur}d" if dur else "")
            if style_name == "us_global":
                raw_line = f"{med} {form}{dose_unit_hint} {ftok}" + (f" {food_tok}" if food_tok and food_tok not in ftok else "") + dur_tok
            else:
                raw_line = f"{prefix} {med}{dose_unit_hint} {ftok}" + (f" {food_tok}" if food_tok else "") + dur_tok
            raw_line = re.sub(r"\s+", " ", raw_line).strip()

            key = normalize_line_key(raw_line)
            if key not in seen:
                seen.add(key)
                needs_rev = force_rev or _compute_review_flag(med, form, m, a, n, dur, raw_line)
                rows.append({
                    "raw_line": raw_line,
                    "target": {
                        "medicine_name": med,
                        "dosage_form": form,
                        "pill_color": pill_color,
                        "pill_shape": pill_shape,
                        "morning_count": m,
                        "afternoon_count": a,
                        "night_count": n,
                        "food_timing": ft_actual,
                        "duration_days": dur,
                        "needs_pharmacist_review": needs_rev,
                    },
                    "style": style_name,
                    "source": f"clinical_catalog_{cat_name}",
                })

            # Create an OCR-noisy sibling for ~70% of entries
            if rng.random() < 0.70:
                noisy_line = _apply_ocr_noise(raw_line, rng)
                nkey = normalize_line_key(noisy_line)
                if nkey not in seen:
                    seen.add(nkey)
                    needs_rev_n = force_rev or _compute_review_flag(med, form, m, a, n, dur, noisy_line)
                    rows.append({
                        "raw_line": noisy_line,
                        "target": {
                            "medicine_name": med,
                            "dosage_form": form,
                            "pill_color": pill_color,
                            "pill_shape": pill_shape,
                            "morning_count": m,
                            "afternoon_count": a,
                            "night_count": n,
                            "food_timing": ft_actual,
                            "duration_days": dur,
                            "needs_pharmacist_review": needs_rev_n,
                        },
                        "style": "ocr_noisy",
                        "source": f"clinical_catalog_{cat_name}_noisy",
                    })

    # Additional dedicated high-risk / ambiguous / illegible / Latin / fractional / taper rows
    edge_cases = [
        ("Tab Warfarin 2mg [?] dose daily INR pending", "Warfarin 2mg", "tablet", "orange", "round", 0, 0, 1, "any_time", 30, True, "illegible_unclear"),
        ("Tab Acitrom 3mg alternate days 2mg/3mg HS x 30d", "Acitrom 3mg", "tablet", "white", "round", 0, 0, 1, "any_time", 30, True, "high_risk_taper"),
        ("Tab Prednisolone 10mg 2-0-0 x 5d then taper 1-0-0", "Prednisolone 10mg", "tablet", "white", "round", 2, 0, 0, "after_food", 10, True, "high_risk_taper"),
        ("Tab Defcort 6mg 1-0-1 PC x 5d taper", "Defcort 6mg", "tablet", "white", "round", 1, 0, 1, "after_food", 5, True, "high_risk_taper"),
        ("Tab Metoprolol 50mg 1/2 tab OD morning x 30d", "Metoprolol 50mg", "tablet", "white", "round", 1, 0, 0, "after_food", 30, True, "high_risk_fractional"),
        ("Tab Clonazepam 0.5mg 1/2 tab HS x 14 days", "Clonazepam 0.5mg", "tablet", "white", "round", 0, 0, 1, "any_time", 14, True, "high_risk_fractional"),
        ("Tab Lithium 300mg 1-0-1 PC x 30 days", "Lithium 300mg", "tablet", "white", "round", 1, 0, 1, "after_food", 30, True, "high_risk_narrow_ti"),
        ("Tab Amiodarone 200mg 1-0-0 PC x 30 days", "Amiodarone 200mg", "tablet", "white", "round", 1, 0, 0, "after_food", 30, True, "high_risk_narrow_ti"),
        ("Tab Carbamazepine 200mg 1-0-1 PC x 30d", "Carbamazepine 200mg", "tablet", "white", "round", 1, 0, 1, "after_food", 30, True, "high_risk_cns"),
        ("Tab Phenytoin 100mg 1-0-2 HS/PC x 30 days", "Phenytoin 100mg", "tablet", "white", "capsule", 1, 0, 2, "after_food", 30, True, "high_risk_narrow_ti"),
        ("Tab Methotrexate 15mg once weekly Saturday x 30d", "Methotrexate 15mg", "tablet", "yellow", "round", 1, 0, 0, "after_food", 30, True, "high_risk_weekly"),
        ("Tab Alendronate 70mg once weekly empty stomach", "Alendronate 70mg", "tablet", "white", "oval", 1, 0, 0, "empty_stomach", 30, True, "high_risk_weekly"),
        ("Tab [illegible] 500mg 1-0-1 PC x 5 days", "Unknown Medicine 500mg", "tablet", "white", "round", 1, 0, 1, "after_food", 5, True, "illegible_unclear"),
        ("Syp [?] 5ml TDS x 5 days", "Unknown Syrup", "syrup", "other", "other", 1, 1, 1, "any_time", 5, True, "illegible_unclear"),
        ("Inj [unclear] 10 units SC before dinner", "Unknown Insulin", "injection", "other", "other", 0, 0, 1, "before_food", 30, True, "illegible_unclear"),
        ("Tab Dolo 650mg SOS fever >101F (max 4/day)", "Dolo 650mg", "tablet", "white", "oval", 1, 0, 0, "after_food", 3, True, "prn_sos"),
        ("Tab Meftal-Spas SOS abdominal pain x 3 days", "Meftal-Spas", "tablet", "blue", "round", 1, 0, 0, "after_food", 3, True, "prn_sos"),
        ("Tab Nitrocontin 2.6mg 1-0-1 daily x 30 days", "Nitrocontin 2.6mg", "tablet", "red", "round", 1, 0, 1, "any_time", 30, True, "cardio_high_alert"),
        ("Tab Ivabradine 5mg 1-0-1 PC x 30 days", "Ivabradine 5mg", "tablet", "orange", "oval", 1, 0, 1, "after_food", 30, False, "cardio"),
        ("Tab Doxycycline 100mg Sig: i cap PO bid da no. 14", "Doxycycline 100mg", "capsule", "green", "capsule", 1, 0, 1, "any_time", 7, False, "latin_sig"),
        ("Tab Azithromycin 500mg Sig: i tab PO qd x 3d", "Azithromycin 500mg", "tablet", "white", "oval", 1, 0, 0, "any_time", 3, False, "latin_sig"),
        ("Cap Amoxicillin 500mg Sig: i cap PO tid #21", "Amoxicillin 500mg", "capsule", "red", "capsule", 1, 1, 1, "any_time", 7, False, "latin_sig"),
    ]
    for raw_line, med, form, color, shape, m, a, n, food, dur, rev, style in edge_cases:
        key = normalize_line_key(raw_line)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "raw_line": raw_line,
            "target": {
                "medicine_name": med,
                "dosage_form": form,
                "pill_color": color,
                "pill_shape": shape,
                "morning_count": m,
                "afternoon_count": a,
                "night_count": n,
                "food_timing": food,
                "duration_days": dur,
                "needs_pharmacist_review": rev,
            },
            "style": style,
            "source": "clinical_edge_cases",
        })

    return rows


# ---------------------------------------------------------------------------
# 3. Stratified Leakage-Free Splitting
# ---------------------------------------------------------------------------

def stratified_split(
    items: List[Dict[str, Any]],
    rng: random.Random,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Stratify by (dosage_form, style_bucket, needs_pharmacist_review) with exact
    80 / 10 / 10 allocation and zero shared raw_line keys between splits.
    """
    buckets: Dict[Tuple[str, str, bool], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        style = item["style"]
        if style.startswith("kaggle_bd"):
            style_bucket = "kaggle_bd"
        elif style.startswith("kaggle_"):
            style_bucket = "kaggle_synth"
        elif style in {"ocr_noisy"}:
            style_bucket = "ocr_noisy"
        elif style in {"us_global", "latin_sig"}:
            style_bucket = "global_latin"
        else:
            style_bucket = "indian_clinical"
        key = (item["target"]["dosage_form"], style_bucket, bool(item["target"]["needs_pharmacist_review"]))
        buckets[key].append(item)

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []
    test_items: List[Dict[str, Any]] = []

    for _, group in sorted(buckets.items()):
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            train_items.extend(group)
            continue
        if n == 2:
            train_items.append(group[0])
            val_items.append(group[1])
            continue
        if n < 8:
            val_n = 1
            test_n = 1
            train_n = n - 2
        else:
            val_n = max(1, round(n * val_ratio))
            test_n = max(1, round(n * (1.0 - train_ratio - val_ratio)))
            train_n = n - val_n - test_n

        train_items.extend(group[:train_n])
        val_items.extend(group[train_n : train_n + val_n])
        test_items.extend(group[train_n + val_n :])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)
    return train_items, val_items, test_items


def main() -> None:
    rng = random.Random(42)
    drug_catalog.init_drug_catalog()

    # 1. Write expanded rx_fewshot_seed.jsonl
    SEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    seed_lines = [json.dumps(row, ensure_ascii=False) for row in EXPANDED_FEWSHOT_SEEDS]
    SEED_PATH.write_text("\n".join(seed_lines) + "\n", encoding="utf-8")

    # 2. Collect all corpus items deterministically (idempotent across re-runs)
    #    Collect Kaggle & clinical catalog items first so their style/source strata
    #    remain exact, then preserve any custom human-verified rows from medchitra_real.jsonl.
    seen_keys: set = set()
    kaggle_synth_items = _collect_kaggle_synthetic_combos(seen_keys, rng)
    kaggle_bd_items = _collect_kaggle_bd_brands(seen_keys, rng)
    clinical_items = _collect_comprehensive_clinical_corpus(seen_keys, rng)
    existing_items = _collect_existing_real_rows(seen_keys)

    all_items = existing_items + kaggle_synth_items + kaggle_bd_items + clinical_items

    # Convert & strictly validate every row
    for item in all_items:
        chat_row = make_chat_row(item["raw_line"], item["target"])
        _, _, err = validate_and_split.validate_row(json.dumps(chat_row, ensure_ascii=False))
        if err:
            raise ValueError(f"Generated invalid row for {item['raw_line']!r}: {err}")
        item["chat_row"] = chat_row

    # 3. Stratified leakage-free split
    train_items, val_items, test_items = stratified_split(all_items, rng)

    # Assert 0 overlap between train/val/test
    train_keys = {normalize_line_key(x["raw_line"]) for x in train_items}
    val_keys = {normalize_line_key(x["raw_line"]) for x in val_items}
    test_keys = {normalize_line_key(x["raw_line"]) for x in test_items}
    assert not (train_keys & val_keys), "Leakage between train and val!"
    assert not (train_keys & test_keys), "Leakage between train and test!"
    assert not (val_keys & test_keys), "Leakage between val and test!"

    def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        text = "\n".join(json.dumps(x["chat_row"], ensure_ascii=False) for x in rows) + "\n"
        path.write_text(text, encoding="utf-8")

    _write_jsonl(REAL_PATH, all_items)
    _write_jsonl(TRAIN_PATH, train_items)
    _write_jsonl(VAL_PATH, val_items)
    _write_jsonl(TEST_PATH, test_items)

    manifest = {
        "fewshot_seed_count": len(EXPANDED_FEWSHOT_SEEDS),
        "total_unique_rows": len(all_items),
        "splits": {
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
        },
        "leakage_overlap_count": 0,
        "sources": dict(Counter(x["source"] for x in all_items)),
        "styles": dict(Counter(x["style"] for x in all_items)),
        "dosage_forms": {
            "all": dict(Counter(x["target"]["dosage_form"] for x in all_items)),
            "val": dict(Counter(x["target"]["dosage_form"] for x in val_items)),
            "test": dict(Counter(x["target"]["dosage_form"] for x in test_items)),
        },
        "review_flag_balance": {
            "all_true": sum(1 for x in all_items if x["target"]["needs_pharmacist_review"]),
            "val_true": sum(1 for x in val_items if x["target"]["needs_pharmacist_review"]),
            "test_true": sum(1 for x in test_items if x["target"]["needs_pharmacist_review"]),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
