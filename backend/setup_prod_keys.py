"""Generate cryptographic VAPID ECDSA P-256 keys and MedChitra runtime secrets in backend/.env.

Preserves all existing non-empty credentials (GEMINI_API_KEY, OPENAI_API_KEY, KAGGLE_API_TOKEN, etc.).
"""
from __future__ import annotations

import argparse
import base64
import os
import secrets
from pathlib import Path
from typing import Dict

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec


def generate_vapid_keypair() -> Dict[str, str]:
    """Generate RFC 8292 P-256 ECDSA VAPID keys formatted as URL-safe unpadded base64."""
    priv = ec.generate_private_key(ec.SECP256R1())
    priv_num = priv.private_numbers().private_value
    priv_bytes = priv_num.to_bytes(32, "big")
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.X962,
        format=serialization.PublicFormat.UncompressedPoint,
    )
    return {
        "VAPID_PUBLIC_KEY": base64.urlsafe_b64encode(pub_bytes).decode("ascii").rstrip("="),
        "VAPID_PRIVATE_KEY": base64.urlsafe_b64encode(priv_bytes).decode("ascii").rstrip("="),
    }


def upsert_env_defaults(env_path: str, updates: Dict[str, str], overwrite_existing: bool = False) -> Dict[str, str]:
    path = Path(env_path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    existing_keys: Dict[str, int] = {}
    existing_vals: Dict[str, str] = {}
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        k = k.strip()
        existing_keys[k] = idx
        existing_vals[k] = v.strip()

    applied: Dict[str, str] = {}
    for k, v in updates.items():
        if k in existing_vals and existing_vals[k] and not overwrite_existing:
            continue
        if k in existing_keys:
            lines[existing_keys[k]] = f"{k}={v}"
        else:
            lines.append(f"{k}={v}")
        applied[k] = v

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return applied


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate missing VAPID and cryptographic keys into backend/.env.prod.")
    default_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.prod")
    parser.add_argument("--env-file", default=default_env)
    args = parser.parse_args()

    vapid = generate_vapid_keypair()
    base_dir = os.path.dirname(os.path.abspath(args.env_file))
    phi_bucket = os.path.join(base_dir, "phi_bucket")
    existing_phi_file = os.path.join(base_dir, ".medchitra_phi.key")
    phi_key = ""
    if os.path.exists(existing_phi_file):
        phi_key = Path(existing_phi_file).read_text(encoding="utf-8").strip()
    if not phi_key:
        phi_key = Fernet.generate_key().decode("ascii")

    existing_sig_file = os.path.join(base_dir, ".medchitra_signing.key")
    sig_key = ""
    if os.path.exists(existing_sig_file):
        sig_key = Path(existing_sig_file).read_text(encoding="utf-8").strip()
    if not sig_key:
        sig_key = secrets.token_urlsafe(48)

    defaults = {
        **vapid,
        "VAPID_SUBJECT": "mailto:care@medchitra.local",
        "MEDCHITRA_ENCRYPTION_KEY": phi_key,
        "MEDCHITRA_SIGNING_SECRET": sig_key,
        "MEDCHITRA_WEBHOOK_SECRET": secrets.token_urlsafe(28),
        "MEDCHITRA_PHI_BUCKET_DIR": phi_bucket,
    }
    applied = upsert_env_defaults(args.env_file, defaults, overwrite_existing=False)
    print("Configured missing env keys:", sorted(applied.keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
