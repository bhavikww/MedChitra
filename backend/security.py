"""
MedChitra Security, Privacy, PHI Protection & Regulatory Compliance Helpers.

Provides:
  - CSPRNG 128-bit resource identifiers (replacing guessable 8-char UUID prefixes)
  - HMAC-SHA256 signed capability tokens for patient plans & prescription requests
  - PBKDF2-HMAC-SHA256 password/PIN hashing & constant-time verification
  - Pharmacist council/NPI license ID format validation
  - Persistent CSPRNG Fernet encryption key & HMAC signing secret management (0o600, no static literals)
  - De-identification / PII scrubbing for patient notes & transcripts before external LLM calls
  - Sliding-window brute-force rate limiter
  - CDSCO / HIPAA / India DPDP Act 2023 compliance metadata
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from collections import defaultdict
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PHI_KEY_FILE = os.path.join(_BASE_DIR, ".medchitra_phi.key")
_SIGNING_KEY_FILE = os.path.join(_BASE_DIR, ".medchitra_signing.key")
_ENC_PREFIX = "enc:fernet:"

LICENSE_PATTERN = re.compile(
    r"^(?:RPH-[A-Z]{2}-\d{4,10}|PCI-[A-Z0-9-]{4,12}|NPI-\d{10}|PHARM-[A-Z0-9-]{4,12})$",
    re.IGNORECASE,
)

CONSENT_VERSION = "dpdp-hipaa-cds-v1.0"
CDS_REGULATORY_FRAMING = {
    "classification": "Non-SaMD Clinical Decision Support & Patient Medication Adherence Aid",
    "regulatory_basis": {
        "india_cdsco": "Software assistive tool for licensed pharmacist dispensing workflow; pharmacist bears clinical sign-off responsibility.",
        "india_dpdp_2023": "Explicit consent capture, data minimization, PII redaction before cloud processing, short-TTL image expiry, and immediate Right-to-Erasure (DELETE).",
        "us_hipaa_21st_century_cures": "CDS transparency (pharmacist sees raw OCR + cross-check + citations) + encryption at rest (Fernet AES-128-CBC/HMAC-SHA256) + immutable audit trail.",
    },
    "consent_version": CONSENT_VERSION,
}


def _read_or_create_secret_file(path: str, fernet_key: bool = False) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                val = fh.read().strip()
                if val:
                    return val
        except OSError:
            pass

    generated = Fernet.generate_key().decode("ascii") if fernet_key else secrets.token_urlsafe(48)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, generated.encode("ascii"))
    finally:
        os.close(fd)
    return generated


def get_fernet() -> Fernet:
    """Return Fernet cipher using env key or CSPRNG 0o600 local key file (never a hardcoded seed)."""
    raw_key = (os.getenv("MEDCHITRA_ENCRYPTION_KEY") or "").strip()
    if raw_key:
        try:
            return Fernet(raw_key.encode("utf-8"))
        except Exception:
            digest = hashlib.sha256(raw_key.encode("utf-8")).digest()
            return Fernet(base64.urlsafe_b64encode(digest))

    key_path = os.getenv("MEDCHITRA_PHI_KEY_FILE", _PHI_KEY_FILE)
    file_key = _read_or_create_secret_file(key_path, fernet_key=True)
    return Fernet(file_key.encode("ascii"))


def get_signing_secret() -> bytes:
    env_sec = (os.getenv("MEDCHITRA_SIGNING_SECRET") or "").strip()
    if env_sec:
        return hashlib.sha256(env_sec.encode("utf-8")).digest()
    key_path = os.getenv("MEDCHITRA_SIGNING_KEY_FILE", _SIGNING_KEY_FILE)
    sec_str = _read_or_create_secret_file(key_path, fernet_key=False)
    return hashlib.sha256(sec_str.encode("utf-8")).digest()


def encrypt_phi_text(plain: Optional[str]) -> Optional[str]:
    if not plain:
        return plain
    if plain.startswith(_ENC_PREFIX):
        return plain
    token = get_fernet().encrypt(plain.encode("utf-8")).decode("ascii")
    return f"{_ENC_PREFIX}{token}"


def decrypt_phi_text(stored: Optional[str]) -> Optional[str]:
    if not stored:
        return stored
    if not stored.startswith(_ENC_PREFIX):
        return stored
    token = stored[len(_ENC_PREFIX) :]
    try:
        return get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, Exception):
        return None


def is_encrypted_phi(stored: Optional[str]) -> bool:
    return bool(stored and str(stored).startswith(_ENC_PREFIX))


def generate_resource_id(prefix: str = "") -> str:
    """Generate a high-entropy (128-bit) URL-safe identifier."""
    core = secrets.token_urlsafe(16)
    return f"{prefix}_{core}" if prefix else core


def hash_password(secret_value: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Salted PBKDF2-HMAC-SHA256 hash (210,000 iterations)."""
    use_salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        secret_value.encode("utf-8"),
        use_salt.encode("utf-8"),
        210_000,
    )
    return base64.b64encode(dk).decode("ascii"), use_salt


def verify_password(secret_value: str, stored_hash: str, salt: str) -> bool:
    if not secret_value or not stored_hash or not salt:
        return False
    candidate, _ = hash_password(secret_value, salt=salt)
    return hmac.compare_digest(candidate, stored_hash)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def sign_capability_token(resource_type: str, resource_id: str, scope: str = "patient") -> str:
    """Create a deterministic HMAC-SHA256 capability token bound to a specific resource ID."""
    msg = f"medchitra:cap:v1:{resource_type}:{resource_id}:{scope}".encode("utf-8")
    sig = hmac.new(get_signing_secret(), msg, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")


def verify_capability_token(
    token: Optional[str],
    resource_type: str,
    resource_id: str,
    scope: str = "patient",
) -> bool:
    if not token or not resource_id:
        return False
    expected = sign_capability_token(resource_type, resource_id, scope=scope)
    return hmac.compare_digest(token.strip(), expected)


def validate_license_id(license_id: str) -> bool:
    """Validate pharmacist council / NPI registration format."""
    cleaned = (license_id or "").strip().upper()
    if len(cleaned) < 6 or len(cleaned) > 32:
        return False
    return bool(LICENSE_PATTERN.match(cleaned))


def sanitize_filename(name: Optional[str]) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "upload").strip())
    return cleaned[:80] or "upload"


def scrub_text_phi(text: Optional[str]) -> Tuple[Optional[str], int]:
    """
    Remove/mask direct personal identifiers (names after labels, phone numbers,
    emails, national IDs/Aadhaar/SSN, DOB, addresses) before external AI calls.
    Returns (scrubbed_text, redaction_count).
    """
    if not text:
        return text, 0
    redactions = 0
    out = text

    patterns: List[Tuple[re.Pattern, str]] = [
        # Emails
        (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        # Phone numbers (+91 / 10-12 digits / grouped with separator)
        (
            re.compile(r"(?:\+?\d{1,3}[\s.-])?(?:\(?\d{3,5}\)?[\s.-]\d{3,5}[\s.-]?\d{3,5}|\b\d{10,12}\b)"),
            "[REDACTED_PHONE]",
        ),
        # Aadhaar / SSN / national IDs (12 digits grouped or 3-2-4)
        (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b|\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_ID]"),
        # Explicit Name / Patient / Address / DOB fields
        (
            re.compile(
                r"(?i)\b(patient\s*name|name|pt\.?|mr\.?|mrs\.?|ms\.?|s/o|w/o|d/o|address|addr|dob|date\s*of\s*birth)\s*[:=-]\s*([^\n,;]+)"
            ),
            r"\1: [REDACTED_PHI]",
        ),
        # Dates of birth DD/MM/YYYY
        (re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b"), "[REDACTED_DATE]"),
    ]

    for pat, repl in patterns:
        out, n = pat.subn(repl, out)
        redactions += n

    return out, redactions


def compute_audit_entry_hash(prev_hash: str, payload_json: str) -> str:
    raw = f"{prev_hash}|{payload_json}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SlidingRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter for auth & token checks."""

    def __init__(self) -> None:
        self._hits: Dict[str, List[float]] = defaultdict(list)
        self._lock = Lock()

    def allow(self, key: str, max_requests: int, window_seconds: int) -> bool:
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            kept = [t for t in self._hits[key] if t > cutoff]
            if len(kept) >= max_requests:
                self._hits[key] = kept
                return False
            kept.append(now)
            self._hits[key] = kept
            return True

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingRateLimiter()


def hash_ip(ip_addr: Optional[str]) -> str:
    if not ip_addr:
        return "unknown"
    return hashlib.sha256(f"ip:{ip_addr}".encode("utf-8")).hexdigest()[:16]
