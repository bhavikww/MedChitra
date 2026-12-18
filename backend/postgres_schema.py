"""SQLAlchemy Dual-Backend Schema & SQLite-to-PostgreSQL Data Migrator for MedChitra.

Usage:
  backend/venv/bin/python backend/postgres_schema.py --migrate --database-url postgresql+psycopg://...
  backend/venv/bin/python backend/postgres_schema.py --copy-from-sqlite backend/medchitra.db --database-url ...
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from typing import Any, Dict, List


def build_sqlalchemy_metadata():
    from sqlalchemy import Column, Index, Integer, MetaData, String, Text, UniqueConstraint, ForeignKey, Table

    md = MetaData()

    Table(
        "plans",
        md,
        Column("plan_id", String(128), primary_key=True),
        Column("language", String(16), nullable=False),
        Column("timezone", String(64), nullable=False, server_default="Asia/Kolkata"),
        Column("patient_label", Text, nullable=True),
        Column("pin_hash", Text, nullable=True),
        Column("pin_salt", Text, nullable=True),
        Column("consent_version", String(64), nullable=False, server_default="dpdp-hipaa-cds-v1.0"),
        Column("cloud_ai_consent", Integer, nullable=False, server_default="0"),
        Column("slot_times_json", Text, nullable=False),
        Column("items_json", Text, nullable=False),
        Column("pharmacist_json", Text, nullable=True),
        Column("created_at", String(64), nullable=False),
        Column("updated_at", String(64), nullable=False),
    )

    Table(
        "prescription_requests",
        md,
        Column("request_id", String(128), primary_key=True),
        Column("status", String(32), nullable=False),
        Column("image_data_url", Text, nullable=True),
        Column("image_expires_at", String(64), nullable=True),
        Column("patient_note", Text, nullable=True),
        Column("pin_hash", Text, nullable=True),
        Column("pin_salt", Text, nullable=True),
        Column("consent_accepted", Integer, nullable=False, server_default="1"),
        Column("consent_version", String(64), nullable=False, server_default="dpdp-hipaa-cds-v1.0"),
        Column("consent_at", String(64), nullable=True),
        Column("cloud_ai_consent", Integer, nullable=False, server_default="0"),
        Column("pii_redacted", Integer, nullable=False, server_default="1"),
        Column("extracted_lines_json", Text, nullable=False),
        Column("parser_engine_used", String(64), nullable=False),
        Column("draft_items_json", Text, nullable=False),
        Column("cross_verification_json", Text, nullable=True),
        Column("language", String(16), nullable=False),
        Column("timezone", String(64), nullable=False, server_default="Asia/Kolkata"),
        Column("slot_times_json", Text, nullable=False),
        Column("pharmacist_json", Text, nullable=True),
        Column("plan_id", String(128), nullable=True),
        Column("rejection_reason", Text, nullable=True),
        Column("created_at", String(64), nullable=False),
        Column("updated_at", String(64), nullable=False),
    )

    Table(
        "dose_events",
        md,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("plan_id", String(128), ForeignKey("plans.plan_id", ondelete="CASCADE"), nullable=False),
        Column("dose_date", String(32), nullable=False),
        Column("slot", String(32), nullable=False),
        Column("status", String(32), nullable=False),
        Column("device_type", String(32), nullable=False),
        Column("snooze_until", String(64), nullable=True),
        Column("recorded_at", String(64), nullable=False),
        Index("idx_dose_events_plan_date", "plan_id", "dose_date", "slot"),
    )

    Table(
        "paired_devices",
        md,
        Column("device_id", String(128), primary_key=True),
        Column("plan_id", String(128), ForeignKey("plans.plan_id", ondelete="CASCADE"), nullable=False),
        Column("device_name", String(128), nullable=False),
        Column("device_type", String(32), nullable=False),
        Column("last_seen_at", String(64), nullable=False),
    )

    Table(
        "pharmacist_accounts",
        md,
        Column("username", String(64), primary_key=True),
        Column("password_hash", Text, nullable=False),
        Column("salt", String(128), nullable=False),
        Column("name", String(128), nullable=False),
        Column("qualification", String(160), nullable=False),
        Column("license_id", String(64), unique=True, nullable=False),
        Column("council_registry", String(32), nullable=False, server_default="PCI-KA"),
        Column("pharmacy_name", String(160), nullable=False),
        Column("role", String(32), nullable=False, server_default="pharmacist"),
        Column("is_verified", Integer, nullable=False, server_default="1"),
        Column("verification_status", String(32), nullable=False, server_default="verified"),
        Column("hpr_id", String(32), nullable=True),
        Column("verifier_source", String(64), nullable=True),
        Column("verified_at", String(64), nullable=True),
        Column("is_active", Integer, nullable=False, server_default="1"),
        Column("failed_attempts", Integer, nullable=False, server_default="0"),
        Column("locked_until", String(64), nullable=True),
        Column("created_at", String(64), nullable=False),
        Column("updated_at", String(64), nullable=False),
    )

    Table(
        "pharmacist_sessions",
        md,
        Column("token", String(128), primary_key=True),
        Column("username", String(64), nullable=True),
        Column("profile_json", Text, nullable=False),
        Column("created_at", String(64), nullable=False),
        Column("expires_at", String(64), nullable=False),
    )

    Table(
        "audit_logs",
        md,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("ts_utc", String(64), nullable=False),
        Column("actor_type", String(32), nullable=False),
        Column("actor_id", String(128), nullable=False),
        Column("actor_license", String(64), nullable=True),
        Column("action", String(64), nullable=False),
        Column("resource_type", String(64), nullable=False),
        Column("resource_id", String(128), nullable=False),
        Column("details_json", Text, nullable=False),
        Column("ip_hash", String(64), nullable=False, server_default="unknown"),
        Column("prev_hash", String(128), nullable=False),
        Column("entry_hash", String(128), nullable=False),
    )

    Table(
        "push_subscriptions",
        md,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("plan_id", String(128), ForeignKey("plans.plan_id", ondelete="CASCADE"), nullable=False),
        Column("endpoint", Text, nullable=False),
        Column("p256dh", Text, nullable=True),
        Column("auth", Text, nullable=True),
        Column("device_type", String(32), nullable=False, server_default="phone"),
        Column("channel", String(32), nullable=False, server_default="webpush"),
        Column("whatsapp_number", Text, nullable=True),
        Column("active", Integer, nullable=False, server_default="1"),
        Column("created_at", String(64), nullable=False),
        UniqueConstraint("plan_id", "endpoint", name="uq_push_sub_plan_endpoint"),
    )

    Table(
        "reminder_dispatches",
        md,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("plan_id", String(128), ForeignKey("plans.plan_id", ondelete="CASCADE"), nullable=False),
        Column("dose_date", String(32), nullable=False),
        Column("slot", String(32), nullable=False),
        Column("channel", String(32), nullable=False),
        Column("recipient_hash", String(64), nullable=False),
        Column("status", String(32), nullable=False, server_default="queued"),
        Column("provider_msg_id", String(160), nullable=True),
        Column("last_error", Text, nullable=True),
        Column("created_at", String(64), nullable=False),
        Column("updated_at", String(64), nullable=False),
        UniqueConstraint("plan_id", "dose_date", "slot", "channel", "recipient_hash", name="uq_dispatch_slot"),
    )
    return md


def migrate_schema(database_url: str) -> List[str]:
    """Create all MedChitra tables in target SQLAlchemy database (PostgreSQL or SQLite)."""
    from sqlalchemy import create_engine

    md = build_sqlalchemy_metadata()
    engine = create_engine(database_url, future=True)
    md.create_all(engine)
    return list(md.tables.keys())


def copy_sqlite_to_target(sqlite_path: str, database_url: str) -> Dict[str, int]:
    """Copy rows from existing SQLite medchitra.db into target SQLAlchemy DB (PostgreSQL / SQLite)."""
    from sqlalchemy import create_engine

    md = build_sqlalchemy_metadata()
    engine = create_engine(database_url, future=True)
    md.create_all(engine)

    src = sqlite3.connect(sqlite_path)
    src.row_factory = sqlite3.Row
    copied: Dict[str, int] = {}
    table_order = [
        "plans",
        "prescription_requests",
        "dose_events",
        "paired_devices",
        "pharmacist_accounts",
        "pharmacist_sessions",
        "audit_logs",
        "push_subscriptions",
        "reminder_dispatches",
    ]
    try:
        existing_tables = {
            r[0]
            for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        with engine.begin() as target_conn:
            for tname in table_order:
                if tname not in existing_tables:
                    copied[tname] = 0
                    continue
                rows = [dict(r) for r in src.execute(f"SELECT * FROM {tname}").fetchall()]
                if not rows:
                    copied[tname] = 0
                    continue
                tbl = md.tables[tname]
                col_names = {c.name for c in tbl.columns}
                clean_rows = [{k: v for k, v in r.items() if k in col_names} for r in rows]
                target_conn.execute(tbl.insert(), clean_rows)
                copied[tname] = len(clean_rows)
    finally:
        src.close()
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(description="MedChitra PostgreSQL / SQLAlchemy schema & migration CLI.")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", ""), help="Target SQLAlchemy URL.")
    parser.add_argument("--migrate", action="store_true", help="Create/verify tables on target DATABASE_URL.")
    parser.add_argument("--copy-from-sqlite", default="", help="Optional SQLite DB path to migrate rows from.")
    args = parser.parse_args()

    url = (args.database_url or "").strip()
    if not url:
        raise SystemExit("Pass --database-url or set DATABASE_URL")

    if args.migrate:
        tables = migrate_schema(url)
        print(f"Schema ready ({len(tables)} tables): {', '.join(tables)}")
    if args.copy_from_sqlite:
        res = copy_sqlite_to_target(args.copy_from_sqlite, url)
        print("Copied rows:", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
