"""Pharmacist Registry Verification (ABDM HPR / State Pharmacy Council Client)."""
from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, Optional

import httpx

import security

HPR_ID_PATTERN = re.compile(r"^\d{2}-\d{4}-\d{4}-\d{4}$")
VALID_STATE_COUNCIL_CODES = {
    "PCI-KA", "PCI-MH", "PCI-DL", "PCI-TN", "PCI-UP", "PCI-GJ", "PCI-WB",
    "PCI-KL", "PCI-RJ", "PCI-AP", "PCI-TS", "PCI-PB", "PCI-HR", "PCI-MP",
    "ABDM-HPR", "US-NPI",
}


def validate_hpr_id(hpr_id: Optional[str]) -> bool:
    if not hpr_id:
        return False
    return bool(HPR_ID_PATTERN.match(hpr_id.strip()))


async def verify_pharmacist_with_registry(
    license_id: str,
    name: str,
    council_registry: str,
    hpr_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify pharmacist credentials against live ABDM HPR API when configured,
    or deterministic State Pharmacy Council / ABDM format checks in offline sandbox mode.
    Returns {verified, status, verifier_source, hpr_id, match_score, detail}.
    """
    cleaned_lic = (license_id or "").strip().upper()
    cleaned_reg = (council_registry or "").strip().upper()
    cleaned_hpr = (hpr_id or "").strip() or None

    if not security.validate_license_id(cleaned_lic):
        return {
            "verified": False,
            "status": "pending_kyc",
            "verifier_source": "format_rejected",
            "hpr_id": cleaned_hpr,
            "match_score": 0.0,
            "detail": "License ID does not match State Pharmacy Council / PCI / NPI registration format.",
        }

    if cleaned_hpr and not validate_hpr_id(cleaned_hpr):
        return {
            "verified": False,
            "status": "pending_kyc",
            "verifier_source": "hpr_format_rejected",
            "hpr_id": cleaned_hpr,
            "match_score": 0.0,
            "detail": "Invalid ABDM HPR ID format (expected XX-XXXX-XXXX-XXXX).",
        }

    hpr_base = (os.getenv("ABDM_HPR_BASE_URL") or "").strip().rstrip("/")
    hpr_token = (os.getenv("ABDM_HPR_API_TOKEN") or "").strip()
    if hpr_base and hpr_token:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    f"{hpr_base}/v1/professionals/verify",
                    headers={"Authorization": f"Bearer {hpr_token}"},
                    json={
                        "registrationNumber": cleaned_lic,
                        "council": cleaned_reg,
                        "hprId": cleaned_hpr,
                        "name": name.strip(),
                    },
                )
            if resp.status_code == 200:
                payload = resp.json()
                reg_name = str(payload.get("name") or "")
                score = SequenceMatcher(None, name.strip().lower(), reg_name.strip().lower()).ratio() if reg_name else 1.0
                active_flag = str(payload.get("status") or "").lower() in {"active", "verified", "approved"}
                ok = active_flag and score >= 0.80
                return {
                    "verified": ok,
                    "status": "verified" if ok else "pending_kyc",
                    "verifier_source": "abdm_hpr_live",
                    "hpr_id": payload.get("hprId") or cleaned_hpr,
                    "match_score": round(score, 3),
                    "detail": "Verified live with ABDM HPR." if ok else "Live registry mismatch or inactive license.",
                }
        except Exception as exc:
            return {
                "verified": False,
                "status": "pending_kyc",
                "verifier_source": "abdm_hpr_error",
                "hpr_id": cleaned_hpr,
                "match_score": 0.0,
                "detail": f"ABDM HPR lookup failed cleanly (held in pending_kyc): {exc}",
            }

    # Offline / Sandbox mode: require recognized council prefix match + valid HPR if supplied
    council_ok = cleaned_reg in VALID_STATE_COUNCIL_CODES or cleaned_reg.startswith(("PCI-", "ABDM-", "US-"))
    hpr_ok = True if not cleaned_hpr else validate_hpr_id(cleaned_hpr)
    # Require HPR or explicit admin approval if strict KYC env is enabled
    strict_kyc = os.getenv("MEDCHITRA_STRICT_KYC", "false").strip().lower() == "true"
    if strict_kyc and not cleaned_hpr:
        return {
            "verified": False,
            "status": "pending_kyc",
            "verifier_source": "strict_kyc_awaiting_hpr",
            "hpr_id": None,
            "match_score": 0.0,
            "detail": "Strict KYC active: ABDM HPR ID (XX-XXXX-XXXX-XXXX) or admin maker-checker verification required.",
        }

    ok = council_ok and hpr_ok
    return {
        "verified": ok,
        "status": "verified" if ok else "pending_kyc",
        "verifier_source": "offline_council_sandbox" if ok else "council_unrecognized",
        "hpr_id": cleaned_hpr,
        "match_score": 1.0 if ok else 0.0,
        "detail": (
            f"Sandbox council verification passed ({cleaned_reg})."
            if ok
            else "Council registry code unrecognized; manual admin review required."
        ),
    }
