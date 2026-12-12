import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "medchitra.db")

STATUS_PROGRESS_MAP = {
    "uploaded": 25,
    "ai_parsed": 50,
    "under_review": 75,
    "approved": 100,
    "rejected": 100,
}


def get_db_path() -> str:
    return os.getenv("MEDCHITRA_DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS plans (
                plan_id TEXT PRIMARY KEY,
                language TEXT NOT NULL,
                patient_label TEXT,
                slot_times_json TEXT NOT NULL,
                items_json TEXT NOT NULL,
                pharmacist_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prescription_requests (
                request_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                image_data_url TEXT,
                patient_note TEXT,
                extracted_lines_json TEXT NOT NULL,
                parser_engine_used TEXT NOT NULL,
                draft_items_json TEXT NOT NULL,
                cross_verification_json TEXT,
                language TEXT NOT NULL,
                slot_times_json TEXT NOT NULL,
                pharmacist_json TEXT,
                plan_id TEXT,
                rejection_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dose_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT NOT NULL,
                dose_date TEXT NOT NULL,
                slot TEXT NOT NULL,
                status TEXT NOT NULL,
                device_type TEXT NOT NULL,
                snooze_until TEXT,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_dose_events_plan_date
                ON dose_events(plan_id, dose_date, slot);

            CREATE TABLE IF NOT EXISTS paired_devices (
                device_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                device_name TEXT NOT NULL,
                device_type TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
            );
            """
        )
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(plans)").fetchall()}
        if "pharmacist_json" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN pharmacist_json TEXT")
        req_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(prescription_requests)").fetchall()
        }
        if "cross_verification_json" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN cross_verification_json TEXT")


def _now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def save_plan(
    plan_id: str,
    language: str,
    items: List[Dict[str, Any]],
    slot_times: Dict[str, str],
    patient_label: Optional[str] = None,
    pharmacist: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ts = _now_iso()
    pharm_json = json.dumps(pharmacist) if pharmacist else None
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO plans (plan_id, language, patient_label, slot_times_json, items_json, pharmacist_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id) DO UPDATE SET
                language = excluded.language,
                patient_label = excluded.patient_label,
                slot_times_json = excluded.slot_times_json,
                items_json = excluded.items_json,
                pharmacist_json = COALESCE(excluded.pharmacist_json, plans.pharmacist_json),
                updated_at = excluded.updated_at
            """,
            (
                plan_id,
                language,
                patient_label,
                json.dumps(slot_times),
                json.dumps(items),
                pharm_json,
                ts,
                ts,
            ),
        )
    return get_plan(plan_id)  # type: ignore[return-value]


def get_plan(plan_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "plan_id": row["plan_id"],
        "language": row["language"],
        "patient_label": row["patient_label"],
        "slot_times": json.loads(row["slot_times_json"]),
        "items": json.loads(row["items_json"]),
        "pharmacist": json.loads(row["pharmacist_json"]) if row["pharmacist_json"] else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def update_plan_schedule(
    plan_id: str,
    slot_times: Dict[str, str],
    language: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    existing = get_plan(plan_id)
    if not existing:
        return None
    new_lang = language or existing["language"]
    ts = _now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE plans
            SET slot_times_json = ?, language = ?, updated_at = ?
            WHERE plan_id = ?
            """,
            (json.dumps(slot_times), new_lang, ts, plan_id),
        )
    return get_plan(plan_id)


def _row_to_request(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "request_id": row["request_id"],
        "status": row["status"],
        "progress_percent": STATUS_PROGRESS_MAP.get(row["status"], 25),
        "image_data_url": row["image_data_url"],
        "patient_note": row["patient_note"],
        "extracted_lines": json.loads(row["extracted_lines_json"]),
        "parser_engine_used": row["parser_engine_used"],
        "draft_items": json.loads(row["draft_items_json"]),
        "cross_verification": (
            json.loads(row["cross_verification_json"])
            if row["cross_verification_json"]
            else None
        ),
        "language": row["language"],
        "slot_times": json.loads(row["slot_times_json"]),
        "pharmacist": json.loads(row["pharmacist_json"]) if row["pharmacist_json"] else None,
        "plan_id": row["plan_id"],
        "rejection_reason": row["rejection_reason"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def serialize_customer_request(req: Dict[str, Any]) -> Dict[str, Any]:
    """Return customer-safe status tracker without exposing raw pharmacist draft/OCR workspace."""
    return {
        "request_id": req["request_id"],
        "status": req["status"],
        "progress_percent": req["progress_percent"],
        "language": req["language"],
        "pharmacist": req["pharmacist"],
        "plan_id": req["plan_id"],
        "rejection_reason": req["rejection_reason"],
        "created_at": req["created_at"],
        "updated_at": req["updated_at"],
    }


def create_prescription_request(
    request_id: str,
    status: str,
    image_data_url: Optional[str],
    extracted_lines: List[str],
    parser_engine_used: str,
    draft_items: List[Dict[str, Any]],
    language: str,
    slot_times: Dict[str, str],
    patient_note: Optional[str] = None,
    cross_verification: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ts = _now_iso()
    cv_json = json.dumps(cross_verification) if cross_verification else None
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prescription_requests (
                request_id, status, image_data_url, patient_note,
                extracted_lines_json, parser_engine_used, draft_items_json, cross_verification_json,
                language, slot_times_json, pharmacist_json, plan_id,
                rejection_reason, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
            """,
            (
                request_id,
                status,
                image_data_url,
                patient_note,
                json.dumps(extracted_lines),
                parser_engine_used,
                json.dumps(draft_items),
                cv_json,
                language,
                json.dumps(slot_times),
                ts,
                ts,
            ),
        )
    return get_prescription_request(request_id)  # type: ignore[return-value]


def get_prescription_request(request_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM prescription_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    return _row_to_request(row) if row else None


def list_prescription_requests(limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM prescription_requests
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_row_to_request(row) for row in rows]


def claim_prescription_request(
    request_id: str,
    pharmacist: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    existing = get_prescription_request(request_id)
    if not existing:
        return None
    ts = _now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prescription_requests
            SET status = 'under_review', pharmacist_json = ?, updated_at = ?
            WHERE request_id = ?
            """,
            (json.dumps(pharmacist), ts, request_id),
        )
    return get_prescription_request(request_id)


def approve_prescription_request(
    request_id: str,
    items: List[Dict[str, Any]],
    language: str,
    slot_times: Dict[str, str],
    pharmacist: Dict[str, Any],
    plan_id: str,
) -> Optional[Dict[str, Any]]:
    existing = get_prescription_request(request_id)
    if not existing:
        return None
    ts = _now_iso()
    verified_pharm = {**pharmacist, "verified_at": ts}
    save_plan(
        plan_id=plan_id,
        language=language,
        items=items,
        slot_times=slot_times,
        pharmacist=verified_pharm,
    )
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prescription_requests
            SET status = 'approved',
                draft_items_json = ?,
                language = ?,
                slot_times_json = ?,
                pharmacist_json = ?,
                plan_id = ?,
                rejection_reason = NULL,
                updated_at = ?
            WHERE request_id = ?
            """,
            (
                json.dumps(items),
                language,
                json.dumps(slot_times),
                json.dumps(verified_pharm),
                plan_id,
                ts,
                request_id,
            ),
        )
    return get_prescription_request(request_id)


def reject_prescription_request(
    request_id: str,
    pharmacist: Dict[str, Any],
    reason: str,
) -> Optional[Dict[str, Any]]:
    existing = get_prescription_request(request_id)
    if not existing:
        return None
    ts = _now_iso()
    verified_pharm = {**pharmacist, "verified_at": ts}
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prescription_requests
            SET status = 'rejected',
                pharmacist_json = ?,
                rejection_reason = ?,
                updated_at = ?
            WHERE request_id = ?
            """,
            (json.dumps(verified_pharm), reason, ts, request_id),
        )
    return get_prescription_request(request_id)


def record_dose_event(
    plan_id: str,
    slot: str,
    status: str,
    device_type: str,
    snooze_minutes: int = 15,
    dose_date: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    ref_now = now or datetime.now()
    target_date = dose_date or ref_now.strftime("%Y-%m-%d")
    snooze_until = (
        (ref_now + timedelta(minutes=snooze_minutes)).isoformat(timespec="seconds")
        if status == "snoozed"
        else None
    )
    recorded_at = _now_iso(ref_now)
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO dose_events (plan_id, dose_date, slot, status, device_type, snooze_until, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (plan_id, target_date, slot, status, device_type, snooze_until, recorded_at),
        )
        event_id = cur.lastrowid
    return {
        "id": event_id,
        "plan_id": plan_id,
        "dose_date": target_date,
        "slot": slot,
        "status": status,
        "device_type": device_type,
        "snooze_until": snooze_until,
        "recorded_at": recorded_at,
    }


def get_daily_adherence(
    plan_id: str,
    dose_date: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    target_date = dose_date or datetime.now().strftime("%Y-%m-%d")
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT slot, status, device_type, snooze_until, recorded_at
            FROM dose_events
            WHERE plan_id = ? AND dose_date = ?
            ORDER BY id ASC
            """,
            (plan_id, target_date),
        ).fetchall()

    result: Dict[str, Dict[str, Any]] = {
        slot: {
            "status": "pending",
            "device_type": None,
            "snooze_until": None,
            "recorded_at": None,
        }
        for slot in ("morning", "afternoon", "evening", "night")
    }
    for row in rows:
        result[row["slot"]] = {
            "status": row["status"],
            "device_type": row["device_type"],
            "snooze_until": row["snooze_until"],
            "recorded_at": row["recorded_at"],
        }
    return result


def pair_device(
    plan_id: str,
    device_name: str,
    device_type: str,
) -> Dict[str, Any]:
    device_id = str(uuid.uuid4())[:8]
    ts = _now_iso()
    with get_connection() as conn:
        existing = conn.execute(
            """
            SELECT device_id FROM paired_devices
            WHERE plan_id = ? AND device_name = ? AND device_type = ?
            """,
            (plan_id, device_name, device_type),
        ).fetchone()
        if existing:
            device_id = existing["device_id"]
            conn.execute(
                "UPDATE paired_devices SET last_seen_at = ? WHERE device_id = ?",
                (ts, device_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO paired_devices (device_id, plan_id, device_name, device_type, last_seen_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (device_id, plan_id, device_name, device_type, ts),
            )
    return {
        "device_id": device_id,
        "plan_id": plan_id,
        "device_name": device_name,
        "device_type": device_type,
        "last_seen_at": ts,
    }


def list_devices(plan_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT device_id, plan_id, device_name, device_type, last_seen_at
            FROM paired_devices
            WHERE plan_id = ?
            ORDER BY last_seen_at DESC
            """,
            (plan_id,),
        ).fetchall()
    return [dict(row) for row in rows]
