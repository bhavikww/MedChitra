"""Offline SQLite FTS5 clinical safety checks, OpenAI chemistry/health audit & voice dictation/intent."""

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI

import drug_catalog
import security
from schemas import DosingItem

logger = logging.getLogger("medchitra")


def _extract_mg_strength(text: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mg|mcg)\b", text.lower())
    if not m:
        return None
    val = float(m.group(1))
    return (val / 1000.0) if m.group(2) == "mcg" else val


def run_clinical_safety_checks(items: List[DosingItem]) -> Tuple[List[DosingItem], List[Dict[str, Any]]]:
    """Check dosage sanity, FTS5 max daily mg, duplicate classes, high-alert meds & interactions (<5ms)."""
    warnings: List[Dict[str, Any]] = []
    flagged_indices: set = set()
    class_owners: Dict[str, List[int]] = {}
    salt_owners: Dict[str, List[int]] = {}
    resolved_entries: List[Tuple[int, str, Optional[Dict[str, Any]]]] = []

    for idx, item in enumerate(items):
        info = drug_catalog.lookup_drug(item.medicine_name) or drug_catalog.lookup_drug(item.raw_line)
        resolved_entries.append((idx, item.medicine_name, info))

        daily_doses = item.morning_count + item.afternoon_count + item.evening_count + item.night_count
        dose_scale = float(item.dose_numerator) / float(max(1, item.dose_denominator))
        effective_daily_units = daily_doses * dose_scale

        if daily_doses >= 8:
            flagged_indices.add(idx)
            warnings.append(
                {
                    "severity": "high",
                    "type": "dosage_outlier",
                    "medicine_name": item.medicine_name,
                    "message": f"Unusually high daily dose count ({daily_doses} doses/day).",
                }
            )

        if info:
            if info["drug_class"] not in ("vitamin_supplement", "mineral_supplement", "placeholder", "imported_generic"):
                class_owners.setdefault(info["drug_class"], []).append(idx)
            for s in info.get("active_salts") or []:
                s_low = str(s).lower()
                if s_low not in ("multivitamin", "zinc", "ascorbic_acid", "tocopherol"):
                    salt_owners.setdefault(s_low, []).append(idx)

            if info["high_alert"]:
                flagged_indices.add(idx)
                warnings.append(
                    {
                        "severity": "medium",
                        "type": "high_alert_medication",
                        "medicine_name": item.medicine_name,
                        "message": f"High-alert medicine ({info['canonical_salt']}): {info['clinical_note']}",
                    }
                )

            if info["canonical_salt"] == "methotrexate" and item.frequency_type == "daily":
                flagged_indices.add(idx)
                warnings.append(
                    {
                        "severity": "high",
                        "type": "weekly_schedule_risk",
                        "medicine_name": item.medicine_name,
                        "message": "Methotrexate flagged as daily — verify whether ONCE WEEKLY dosing was intended.",
                    }
                )

            if (
                re.search(r"\b(?:60k|60,?000\s*(?:iu|units?)?)\b", f"{item.medicine_name} {item.raw_line}".lower())
                and item.frequency_type == "daily"
            ):
                flagged_indices.add(idx)
                warnings.append(
                    {
                        "severity": "high",
                        "type": "weekly_schedule_risk",
                        "medicine_name": item.medicine_name,
                        "message": "High-dose 60,000 IU Vitamin D3 flagged as daily — verify whether ONCE WEEKLY dosing was intended.",
                    }
                )

            mg = _extract_mg_strength(item.medicine_name) or _extract_mg_strength(item.raw_line)
            max_mg = info.get("max_daily_mg")
            if mg and effective_daily_units > 0 and max_mg is not None:
                daily_mg = mg * effective_daily_units
                if daily_mg > float(max_mg):
                    flagged_indices.add(idx)
                    warnings.append(
                        {
                            "severity": "high",
                            "type": "max_daily_dose_exceeded",
                            "medicine_name": item.medicine_name,
                            "message": (
                                f"Estimated {daily_mg:g}mg/day of {info['canonical_salt']} "
                                f"exceeds typical max ({float(max_mg):g}mg/day)."
                            ),
                        }
                    )

    for salt_name, indices in salt_owners.items():
        if len(indices) > 1:
            names = ", ".join(items[i].medicine_name for i in indices)
            for i in indices:
                flagged_indices.add(i)
            warnings.append(
                {
                    "severity": "high",
                    "type": "duplicate_ingredient",
                    "medicine_name": names,
                    "message": f"Duplicate active ingredient '{salt_name}' across prescriptions ({names}).",
                }
            )

    for cls_name, indices in class_owners.items():
        if len(indices) > 1:
            names = ", ".join(items[i].medicine_name for i in indices)
            for i in indices:
                flagged_indices.add(i)
            warnings.append(
                {
                    "severity": "medium",
                    "type": "duplicate_therapy",
                    "medicine_name": names,
                    "message": f"Potential duplicate {cls_name.replace('_', ' ')} therapy detected ({names}).",
                }
            )

    for ix in drug_catalog.check_catalog_interactions(resolved_entries):
        for i in ix.get("indices", []):
            flagged_indices.add(i)
        warnings.append(
            {
                "severity": ix["severity"],
                "type": ix["type"],
                "medicine_name": ix["medicine_name"],
                "message": ix["message"],
            }
        )

    updated = [
        it.model_copy(update={"needs_pharmacist_review": True}) if idx in flagged_indices else it
        for idx, it in enumerate(items)
    ]
    return updated, warnings


def verify_clinical_chemistry_with_openai(
    items: List[DosingItem],
    extracted_lines: Optional[List[str]] = None,
    patient_health_context: Optional[str] = None,
    openai_cls: Callable[..., Any] = OpenAI,
) -> Dict[str, Any]:
    """Final clinical, chemical & patient-health audit using OpenAI."""
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    model_id = (os.getenv("OPENAI_CLINICAL_MODEL") or "gpt-4.1-mini").strip()
    timeout_s = float(os.getenv("OPENAI_CLINICAL_TIMEOUT_SECONDS", "18"))
    client = openai_cls(api_key=api_key, timeout=timeout_s, max_retries=0)

    scrubbed_ctx, scrub_count = security.scrub_text_phi(patient_health_context)
    payload_in = {
        "prescription_extracted_lines": extracted_lines or [it.raw_line for it in items if it.raw_line],
        "pharmacist_verified_items": [it.model_dump() for it in items],
        "patient_health_context": scrubbed_ctx or "No extra patient comorbidities/allergies provided.",
    }
    prompt = (
        "You are a clinical pharmacist and medicinal chemistry safety auditor.\n"
        "Verify:\n"
        "1. Prescription alignment: do the verified medicine names, dosage forms, strengths, and daily counts match the prescription_extracted_lines?\n"
        "2. Chemistry & pharmacology of each medicine: active ingredients, chemical class, pH/food/chelation absorption chemistry (e.g. PPI acid stability, NSAID gastric mucosal risk, divalent cation chelation, empty stomach rules), and dosage sanity.\n"
        "3. Combined regimen safety: can these medicines be safely taken together (chemical/metabolic CYP interactions, additive toxicity, QT/bleeding/renal/hepatic risks)?\n"
        "4. Patient health fit: evaluate safety against patient_health_context (age, allergies, renal/hepatic/GI/cardiac conditions, pregnancy if noted).\n\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "overall_risk": "safe" | "caution" | "high_risk",\n'
        '  "prescription_alignment_ok": true | false,\n'
        '  "alignment_notes": "short summary",\n'
        '  "patient_health_notes": "short summary taking patient health into account",\n'
        '  "medicine_chemistry_profiles": [\n'
        "    {\n"
        '      "medicine_name": "string",\n'
        '      "active_ingredients": ["string"],\n'
        '      "chemical_class": "string",\n'
        '      "ph_food_absorption_note": "string",\n'
        '      "patient_health_considerations": "string",\n'
        '      "dosage_verified": true | false\n'
        "    }\n"
        "  ],\n"
        '  "interactions": [\n'
        '    {"pair": "A + B", "severity": "low|medium|high", "chemistry_mechanism": "string", "recommendation": "string"}\n'
        "  ],\n"
        '  "warnings": [\n'
        '    {"severity": "medium|high", "type": "clinical_chemistry|drug_interaction|prescription_mismatch|patient_health", "medicine_name": "string", "message": "string"}\n'
        "  ]\n"
        "}\n\n"
        f"Input:\n{json.dumps(payload_in, ensure_ascii=False)}"
    )

    resp = client.chat.completions.create(
        model=model_id,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    raw_txt = (resp.choices[0].message.content or "{}").strip()
    report = json.loads(raw_txt)
    report["model_used"] = model_id
    report["phi_scrubbed_before_cloud"] = scrub_count
    report.setdefault("overall_risk", "safe")
    report.setdefault("prescription_alignment_ok", True)
    report.setdefault("alignment_notes", "")
    report.setdefault("patient_health_notes", "")
    report.setdefault("medicine_chemistry_profiles", [])
    report.setdefault("interactions", [])
    report.setdefault("warnings", [])
    return report


def build_full_clinical_audit(
    items: List[DosingItem],
    extracted_lines: Optional[List[str]] = None,
    patient_note: Optional[str] = None,
    run_openai_audit: bool = True,
    allow_cloud_ai: bool = True,
    openai_cls: Callable[..., Any] = OpenAI,
) -> Tuple[List[DosingItem], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Run deterministic safety checks plus optional OpenAI chemistry & patient-health verification."""
    checked_items, warnings = run_clinical_safety_checks(items)
    clinical_report: Optional[Dict[str, Any]] = None

    if not allow_cloud_ai:
        clinical_report = {
            "audit_mode": "local_offline_fts5_only",
            "cloud_audit_skipped_by_patient_privacy": True,
        }
        return checked_items, warnings, clinical_report

    if run_openai_audit and items and (os.getenv("OPENAI_API_KEY") or "").strip():
        try:
            clinical_report = verify_clinical_chemistry_with_openai(
                checked_items,
                extracted_lines=extracted_lines,
                patient_health_context=patient_note,
                openai_cls=openai_cls,
            )
            extra_warnings = list(clinical_report.get("warnings") or [])
            if not clinical_report.get("prescription_alignment_ok", True) and not any(
                w.get("type") == "prescription_mismatch" for w in extra_warnings
            ):
                extra_warnings.append(
                    {
                        "severity": "high",
                        "type": "prescription_mismatch",
                        "medicine_name": "Prescription Alignment",
                        "message": clinical_report.get("alignment_notes")
                        or "OpenAI verifier flagged a mismatch with raw prescription lines.",
                    }
                )
            seen_msgs = {(w.get("type"), w.get("message")) for w in warnings}
            for w in extra_warnings:
                key = (w.get("type"), w.get("message"))
                if key not in seen_msgs and w.get("message"):
                    seen_msgs.add(key)
                    warnings.append(
                        {
                            "severity": str(w.get("severity", "medium")).lower(),
                            "type": str(w.get("type", "clinical_chemistry")),
                            "medicine_name": str(w.get("medicine_name", "Regimen")),
                            "message": str(w.get("message")),
                        }
                    )

            if clinical_report.get("overall_risk") in ("caution", "high_risk") or not clinical_report.get(
                "prescription_alignment_ok", True
            ):
                warn_text = " ".join(w.get("medicine_name", "").lower() for w in extra_warnings)
                updated_items: List[DosingItem] = []
                for it in checked_items:
                    if (
                        not clinical_report.get("prescription_alignment_ok", True)
                        or it.medicine_name.lower() in warn_text
                        or clinical_report.get("overall_risk") == "high_risk"
                    ):
                        updated_items.append(it.model_copy(update={"needs_pharmacist_review": True}))
                    else:
                        updated_items.append(it)
                checked_items = updated_items
        except Exception as exc:
            logger.warning("OpenAI clinical chemistry audit skipped: %s", exc)
            clinical_report = {"status": "unavailable", "error": str(exc)[:200]}

    return checked_items, warnings, clinical_report


def transcribe_audio_with_openai(
    audio_bytes: bytes,
    filename: str = "voice.webm",
    language: Optional[str] = None,
    openai_cls: Callable[..., Any] = OpenAI,
) -> str:
    """Transcribe dictated pharmacist notes or patient voice queries using gpt-4o-mini-transcribe."""
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    model_id = (os.getenv("OPENAI_TRANSCRIBE_MODEL") or "gpt-4o-mini-transcribe").strip()
    timeout_s = float(os.getenv("OPENAI_CLINICAL_TIMEOUT_SECONDS", "18"))
    client = openai_cls(api_key=api_key, timeout=timeout_s, max_retries=0)
    kwargs: Dict[str, Any] = {
        "model": model_id,
        "file": (filename or "voice.webm", audio_bytes),
    }
    if language in ("en", "hi", "ta"):
        kwargs["language"] = language
    resp = client.audio.transcriptions.create(**kwargs)
    return (getattr(resp, "text", None) or "").strip()


def parse_voice_intent_from_transcript(transcript: str) -> Tuple[str, Optional[str]]:
    """Map transcribed voice text (en/hi/ta) to (intent, optional slot)."""
    low = (transcript or "").strip().lower()
    slot: Optional[str] = None
    for s_name, tokens in (
        ("morning", ("morning", "breakfast", "सुबह", "காலை")),
        ("afternoon", ("afternoon", "lunch", "दोपहर", "மதியம்")),
        ("evening", ("evening", "शाम", "மாலை")),
        ("night", ("night", "bedtime", "dinner", "रात", "இரவு")),
    ):
        if any(tok in low for tok in tokens):
            slot = s_name
            break

    if any(k in low for k in ("summary", "all", "today", "schedule", "सारांश", "आज", "மொத்த")):
        return "daily_summary", slot
    if any(k in low for k in ("snooze", "later", "remind", "delay", "बाद में", "आगे", "தள்ளி")):
        return "snooze", slot
    if any(k in low for k in ("taken", "took", "done", "had", "complete", "ले ली", "हो गया", "எடுத்து")):
        return "mark_taken", slot
    return "whats_next", slot
