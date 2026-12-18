import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterator, List, Optional, Tuple
from zoneinfo import ZoneInfo

import infra_adapters
import security

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "medchitra.db")
_ENC_PREFIX = security._ENC_PREFIX


def get_database_url() -> str:
    return (os.getenv("DATABASE_URL") or "").strip()


def is_postgres_enabled() -> bool:
    url = get_database_url().lower()
    return url.startswith("postgresql") or url.startswith("postgres://")


def _translate_sql_for_postgres(sql: str) -> Tuple[str, bool]:
    """Translate SQLite idioms (?, INSERT OR IGNORE, AUTOINCREMENT serial id return) to PostgreSQL."""
    s = sql.strip()
    is_insert_ignore = False
    if re.match(r"(?i)^INSERT\s+OR\s+IGNORE\s+INTO\b", s):
        s = re.sub(r"(?i)^INSERT\s+OR\s+IGNORE\s+INTO\b", "INSERT INTO", s, count=1)
        is_insert_ignore = True

    # Replace ? placeholders outside single-quoted string literals with %s
    out_chars: List[str] = []
    in_sq = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'":
            if in_sq and i + 1 < len(s) and s[i + 1] == "'":
                out_chars.append("''")
                i += 2
                continue
            in_sq = not in_sq
            out_chars.append(ch)
        elif ch == "?" and not in_sq:
            out_chars.append("%s")
        else:
            out_chars.append(ch)
        i += 1
    translated = "".join(out_chars)

    if is_insert_ignore and "on conflict" not in translated.lower():
        translated = translated.rstrip(";") + " ON CONFLICT DO NOTHING"

    needs_returning_id = bool(
        re.match(r"(?i)^INSERT\s+INTO\s+(?:audit_logs|dose_events)\b", translated)
        and "returning" not in translated.lower()
    )
    if needs_returning_id:
        translated = translated.rstrip(";") + " RETURNING id"
    return translated, needs_returning_id


class _PgCursorAdapter:
    """Thin cursor shim matching sqlite3.Cursor (.fetchone, .fetchall, .rowcount, .lastrowid)."""

    def __init__(self, cur: Any, needs_returning_id: bool = False) -> None:
        self._cur = cur
        self.rowcount = getattr(cur, "rowcount", -1)
        self.lastrowid: Optional[int] = None
        if needs_returning_id:
            row = cur.fetchone()
            if row:
                self.lastrowid = int(row["id"]) if isinstance(row, dict) else int(row[0])

    def fetchone(self) -> Any:
        return self._cur.fetchone()

    def fetchall(self) -> List[Any]:
        return self._cur.fetchall()


class _PgConnectionAdapter:
    """Minimal sqlite3.Connection-compatible wrapper around a psycopg PostgreSQL connection."""

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: Any = ()) -> _PgCursorAdapter:
        pg_sql, needs_id = _translate_sql_for_postgres(sql)
        cur = self._conn.execute(pg_sql, params or ())
        return _PgCursorAdapter(cur, needs_returning_id=needs_id)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

STATUS_PROGRESS_MAP = {
    "uploaded": 25,
    "ai_parsed": 50,
    "under_review": 75,
    "approved": 100,
    "rejected": 100,
}


def get_db_path() -> str:
    return os.getenv("MEDCHITRA_DB_PATH", DEFAULT_DB_PATH)


def encrypt_phi_text(plain: Optional[str]) -> Optional[str]:
    return security.encrypt_phi_text(plain)


def decrypt_phi_text(stored: Optional[str]) -> Optional[str]:
    return security.decrypt_phi_text(stored)


def _local_now_for_tz(timezone_name: Optional[str] = None, now: Optional[datetime] = None) -> datetime:
    if now is not None:
        return now
    tz = (timezone_name or "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        return datetime.now(ZoneInfo(tz)).replace(tzinfo=None)
    except Exception:
        return datetime.now()


@contextmanager
def get_connection() -> Iterator[Any]:
    if is_postgres_enabled():
        import psycopg  # type: ignore
        from psycopg.rows import dict_row  # type: ignore

        dsn = get_database_url().replace("postgresql+psycopg://", "postgresql://", 1)
        raw_conn = psycopg.connect(dsn, row_factory=dict_row)
        conn = _PgConnectionAdapter(raw_conn)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()
        return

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
    if is_postgres_enabled():
        import postgres_schema

        postgres_schema.migrate_schema(get_database_url())
        with get_connection() as conn:
            _bootstrap_pharmacist_accounts_conn(conn)
        return

    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS plans (
                plan_id TEXT PRIMARY KEY,
                language TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                patient_label TEXT,
                pin_hash TEXT,
                pin_salt TEXT,
                consent_version TEXT NOT NULL DEFAULT 'dpdp-hipaa-cds-v1.0',
                cloud_ai_consent INTEGER NOT NULL DEFAULT 0,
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
                image_expires_at TEXT,
                patient_note TEXT,
                pin_hash TEXT,
                pin_salt TEXT,
                consent_accepted INTEGER NOT NULL DEFAULT 1,
                consent_version TEXT NOT NULL DEFAULT 'dpdp-hipaa-cds-v1.0',
                consent_at TEXT,
                cloud_ai_consent INTEGER NOT NULL DEFAULT 0,
                pii_redacted INTEGER NOT NULL DEFAULT 1,
                extracted_lines_json TEXT NOT NULL,
                parser_engine_used TEXT NOT NULL,
                draft_items_json TEXT NOT NULL,
                cross_verification_json TEXT,
                language TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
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

            CREATE TABLE IF NOT EXISTS pharmacist_accounts (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                name TEXT NOT NULL,
                qualification TEXT NOT NULL,
                license_id TEXT UNIQUE NOT NULL,
                council_registry TEXT NOT NULL DEFAULT 'PCI-KA',
                pharmacy_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'pharmacist',
                is_verified INTEGER NOT NULL DEFAULT 1,
                verification_status TEXT NOT NULL DEFAULT 'verified',
                hpr_id TEXT,
                verifier_source TEXT,
                verified_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pharmacist_sessions (
                token TEXT PRIMARY KEY,
                username TEXT,
                profile_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                actor_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                actor_license TEXT,
                action TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                resource_id TEXT NOT NULL,
                details_json TEXT NOT NULL,
                ip_hash TEXT NOT NULL DEFAULT 'unknown',
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS push_subscriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                p256dh TEXT,
                auth TEXT,
                device_type TEXT NOT NULL DEFAULT 'phone',
                channel TEXT NOT NULL DEFAULT 'webpush',
                whatsapp_number TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                UNIQUE(plan_id, endpoint),
                FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS reminder_dispatches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT NOT NULL,
                dose_date TEXT NOT NULL,
                slot TEXT NOT NULL,
                channel TEXT NOT NULL,
                recipient_hash TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                provider_msg_id TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(plan_id, dose_date, slot, channel, recipient_hash),
                FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
            );
            """
        )
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(plans)").fetchall()}
        if "pharmacist_json" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN pharmacist_json TEXT")
        if "timezone" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata'")
        if "pin_hash" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN pin_hash TEXT")
        if "pin_salt" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN pin_salt TEXT")
        if "consent_version" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN consent_version TEXT NOT NULL DEFAULT 'dpdp-hipaa-cds-v1.0'")
        if "cloud_ai_consent" not in cols:
            conn.execute("ALTER TABLE plans ADD COLUMN cloud_ai_consent INTEGER NOT NULL DEFAULT 0")

        req_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(prescription_requests)").fetchall()
        }
        if "cross_verification_json" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN cross_verification_json TEXT")
        if "image_expires_at" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN image_expires_at TEXT")
        if "timezone" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata'")
        if "pin_hash" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN pin_hash TEXT")
        if "pin_salt" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN pin_salt TEXT")
        if "consent_accepted" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN consent_accepted INTEGER NOT NULL DEFAULT 1")
        if "consent_version" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN consent_version TEXT NOT NULL DEFAULT 'dpdp-hipaa-cds-v1.0'")
        if "consent_at" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN consent_at TEXT")
        if "cloud_ai_consent" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN cloud_ai_consent INTEGER NOT NULL DEFAULT 0")
        if "pii_redacted" not in req_cols:
            conn.execute("ALTER TABLE prescription_requests ADD COLUMN pii_redacted INTEGER NOT NULL DEFAULT 1")

        sess_cols = {row["name"] for row in conn.execute("PRAGMA table_info(pharmacist_sessions)").fetchall()}
        if "username" not in sess_cols:
            conn.execute("ALTER TABLE pharmacist_sessions ADD COLUMN username TEXT")

        pharm_cols = {row["name"] for row in conn.execute("PRAGMA table_info(pharmacist_accounts)").fetchall()}
        if "verification_status" not in pharm_cols:
            conn.execute("ALTER TABLE pharmacist_accounts ADD COLUMN verification_status TEXT NOT NULL DEFAULT 'verified'")
        if "hpr_id" not in pharm_cols:
            conn.execute("ALTER TABLE pharmacist_accounts ADD COLUMN hpr_id TEXT")
        if "verifier_source" not in pharm_cols:
            conn.execute("ALTER TABLE pharmacist_accounts ADD COLUMN verifier_source TEXT")
        if "verified_at" not in pharm_cols:
            conn.execute("ALTER TABLE pharmacist_accounts ADD COLUMN verified_at TEXT")

        sub_cols = {row["name"] for row in conn.execute("PRAGMA table_info(push_subscriptions)").fetchall()}
        if "channel" not in sub_cols:
            conn.execute("ALTER TABLE push_subscriptions ADD COLUMN channel TEXT NOT NULL DEFAULT 'webpush'")
        if "active" not in sub_cols:
            conn.execute("ALTER TABLE push_subscriptions ADD COLUMN active INTEGER NOT NULL DEFAULT 1")

        _bootstrap_pharmacist_accounts_conn(conn)


def _now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def _apply_course_dates(items: List[Dict[str, Any]], ref_date: date) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in items:
        item = dict(raw)
        dur = item.get("duration_days")
        if dur is not None and not item.get("start_date"):
            item["start_date"] = ref_date.isoformat()
        if dur is not None and not item.get("end_date") and int(dur) >= 1:
            start_d = date.fromisoformat(str(item["start_date"])[:10]) if item.get("start_date") else ref_date
            item["end_date"] = (start_d + timedelta(days=int(dur) - 1)).isoformat()
        out.append(item)
    return out


def _bootstrap_pharmacist_accounts_conn(conn: Any) -> None:
    """Seed an admin pharmacist account ONLY if none exist and credentials are explicitly provided (or local dev)."""
    row = conn.execute("SELECT COUNT(*) AS cnt FROM pharmacist_accounts").fetchone()
    if row and int(row["cnt"]) > 0:
        return

    env_mode = (os.getenv("MEDCHITRA_ENV") or "development").strip().lower()
    raw_pwd = (
        os.getenv("MEDCHITRA_PHARM_ADMIN_PASSWORD")
        or os.getenv("PHARMACIST_ACCESS_KEY")
        or ""
    ).strip()
    if not raw_pwd:
        if env_mode == "production":
            return
        raw_pwd = "MedChitra@Pharm2026!"

    username = (os.getenv("MEDCHITRA_PHARM_ADMIN_USER") or "ananya.rao").strip().lower()
    license_id = (os.getenv("MEDCHITRA_PHARM_ADMIN_LICENSE") or "RPH-KA-48291").strip().upper()
    pwd_hash, salt = security.hash_password(raw_pwd)
    ts = _now_iso()
    conn.execute(
        """
        INSERT INTO pharmacist_accounts (
            username, password_hash, salt, name, qualification, license_id,
            council_registry, pharmacy_name, role, is_verified, is_active,
            failed_attempts, locked_until, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'admin', 1, 1, 0, NULL, ?, ?)
        """,
        (
            username,
            pwd_hash,
            salt,
            "Dr. Ananya Rao",
            "B.Pharm, M.Pharm (Clinical)",
            license_id,
            "PCI-KA",
            "MedChitra Central Verification",
            ts,
            ts,
        ),
    )


def create_pharmacist_account(
    username: str,
    password: str,
    name: str,
    qualification: str,
    license_id: str,
    council_registry: str = "PCI-KA",
    pharmacy_name: str = "MedChitra Verified Partner",
    role: str = "pharmacist",
    hpr_id: Optional[str] = None,
    verification_status: str = "verified",
    verifier_source: str = "admin_provisioned",
) -> Dict[str, Any]:
    uname = username.strip().lower()
    lic = license_id.strip().upper()
    if not security.validate_license_id(lic):
        raise ValueError("Invalid registration/license format (expected e.g. RPH-KA-48291, PCI-12345, or NPI-1234567890).")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    pwd_hash, salt = security.hash_password(password)
    ts = _now_iso()
    is_ver_int = 1 if verification_status == "verified" else 0
    ver_at = ts if is_ver_int else None
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT username FROM pharmacist_accounts WHERE username = ? OR license_id = ?",
            (uname, lic),
        ).fetchone()
        if existing:
            raise ValueError("Pharmacist username or license_id already registered.")
        conn.execute(
            """
            INSERT INTO pharmacist_accounts (
                username, password_hash, salt, name, qualification, license_id,
                council_registry, pharmacy_name, role, is_verified,
                verification_status, hpr_id, verifier_source, verified_at,
                is_active, failed_attempts, locked_until, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, NULL, ?, ?)
            """,
            (
                uname,
                pwd_hash,
                salt,
                name.strip(),
                qualification.strip(),
                lic,
                council_registry.strip().upper(),
                pharmacy_name.strip(),
                role,
                is_ver_int,
                verification_status,
                hpr_id,
                verifier_source,
                ver_at,
                ts,
                ts,
            ),
        )
    return {
        "username": uname,
        "name": name.strip(),
        "qualification": qualification.strip(),
        "license_id": lic,
        "council_registry": council_registry.strip().upper(),
        "pharmacy_name": pharmacy_name.strip(),
        "role": role,
        "is_verified": bool(is_ver_int),
        "verification_status": verification_status,
        "hpr_id": hpr_id,
        "verifier_source": verifier_source,
        "verified_at": ver_at,
    }


def update_pharmacist_verification_status(
    username: str,
    verification_status: str,
    verifier_source: str,
    hpr_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    uname = username.strip().lower()
    ts = _now_iso()
    is_ver = 1 if verification_status == "verified" else 0
    ver_at = ts if is_ver else None
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE pharmacist_accounts
            SET verification_status = ?,
                is_verified = ?,
                verifier_source = ?,
                hpr_id = COALESCE(?, hpr_id),
                verified_at = COALESCE(?, verified_at),
                updated_at = ?
            WHERE username = ?
            """,
            (verification_status, is_ver, verifier_source, hpr_id, ver_at, ts, uname),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            """
            SELECT username, name, qualification, license_id, council_registry,
                   pharmacy_name, role, is_verified, verification_status, hpr_id,
                   verifier_source, verified_at, is_active, created_at
            FROM pharmacist_accounts
            WHERE username = ?
            """,
            (uname,),
        ).fetchone()
    return dict(row) if row else None


def list_pharmacist_accounts() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT username, name, qualification, license_id, council_registry,
                   pharmacy_name, role, is_verified, verification_status, hpr_id,
                   verifier_source, verified_at, is_active, failed_attempts,
                   locked_until, created_at
            FROM pharmacist_accounts
            ORDER BY created_at ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def verify_pharmacist_credentials(username: str, password: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Authenticate pharmacist against DB-backed PBKDF2 hash with brute-force lockout.
    Returns (profile_dict, error_reason) where error_reason is None on success,
    'locked' if temporarily locked, or 'invalid' otherwise.
    """
    uname = (username or "").strip().lower()
    if not uname or not password:
        return None, "invalid"
    now = datetime.now()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM pharmacist_accounts WHERE username = ?",
            (uname,),
        ).fetchone()
        if not row or not int(row["is_active"]):
            return None, "invalid"
        if row["locked_until"]:
            try:
                if now < datetime.fromisoformat(row["locked_until"]):
                    return None, "locked"
            except ValueError:
                pass

        if not security.verify_password(password, row["password_hash"], row["salt"]):
            attempts = int(row["failed_attempts"] or 0) + 1
            locked_until = _now_iso(now + timedelta(minutes=15)) if attempts >= 5 else None
            conn.execute(
                "UPDATE pharmacist_accounts SET failed_attempts = ?, locked_until = ?, updated_at = ? WHERE username = ?",
                (attempts, locked_until, _now_iso(now), uname),
            )
            return None, "locked" if locked_until else "invalid"

        conn.execute(
            "UPDATE pharmacist_accounts SET failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE username = ?",
            (_now_iso(now), uname),
        )
        keys = set(row.keys())
        return {
            "username": row["username"],
            "name": row["name"],
            "qualification": row["qualification"],
            "license_id": row["license_id"],
            "council_registry": row["council_registry"],
            "pharmacy_name": row["pharmacy_name"],
            "role": row["role"],
            "is_verified": bool(row["is_verified"]),
            "verification_status": row["verification_status"] if "verification_status" in keys else "verified",
            "hpr_id": row["hpr_id"] if "hpr_id" in keys else None,
            "verifier_source": row["verifier_source"] if "verifier_source" in keys else None,
        }, None


def save_pharmacist_session(
    token: str,
    profile: Dict[str, Any],
    ttl_hours: int = 12,
) -> None:
    now = datetime.now()
    expires = now + timedelta(hours=ttl_hours)
    tok_hash = security.hash_session_token(token)
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO pharmacist_sessions (token, username, profile_json, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(token) DO UPDATE SET
                username = excluded.username,
                profile_json = excluded.profile_json,
                expires_at = excluded.expires_at
            """,
            (tok_hash, profile.get("username"), json.dumps(profile), _now_iso(now), _now_iso(expires)),
        )


def get_pharmacist_session(token: str) -> Optional[Dict[str, Any]]:
    tok_hash = security.hash_session_token(token)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT profile_json, expires_at FROM pharmacist_sessions WHERE token = ?",
            (tok_hash,),
        ).fetchone()
        if not row:
            return None
        try:
            if datetime.now() > datetime.fromisoformat(row["expires_at"]):
                conn.execute("DELETE FROM pharmacist_sessions WHERE token = ?", (tok_hash,))
                return None
        except ValueError:
            pass
        return json.loads(row["profile_json"])


def revoke_pharmacist_session(token: str) -> None:
    tok_hash = security.hash_session_token(token)
    with get_connection() as conn:
        conn.execute("DELETE FROM pharmacist_sessions WHERE token = ?", (tok_hash,))


def clear_pharmacist_sessions() -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM pharmacist_sessions")


def append_audit_log(
    actor_type: str,
    actor_id: str,
    action: str,
    resource_type: str,
    resource_id: str,
    actor_license: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    ip_hash: str = "unknown",
) -> Dict[str, Any]:
    ts = _now_iso()
    details_json = json.dumps(details or {}, sort_keys=True, ensure_ascii=False)
    with get_connection() as conn:
        last = conn.execute(
            "SELECT entry_hash FROM audit_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = last["entry_hash"] if last else "GENESIS"
        payload_str = json.dumps(
            {
                "ts_utc": ts,
                "actor_type": actor_type,
                "actor_id": actor_id,
                "actor_license": actor_license,
                "action": action,
                "resource_type": resource_type,
                "resource_id": resource_id,
                "details": details or {},
                "ip_hash": ip_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        entry_hash = security.compute_audit_entry_hash(prev_hash, payload_str)
        cur = conn.execute(
            """
            INSERT INTO audit_logs (
                ts_utc, actor_type, actor_id, actor_license, action,
                resource_type, resource_id, details_json, ip_hash, prev_hash, entry_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                actor_type,
                actor_id,
                actor_license,
                action,
                resource_type,
                resource_id,
                details_json,
                ip_hash,
                prev_hash,
                entry_hash,
            ),
        )
        return {"id": cur.lastrowid, "ts_utc": ts, "action": action, "entry_hash": entry_hash}


def list_audit_logs(limit: int = 100) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["details"] = json.loads(item.pop("details_json", "{}"))
        out.append(item)
    return out


def verify_audit_chain() -> Dict[str, Any]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id ASC").fetchall()
    expected_prev = "GENESIS"
    for r in rows:
        if r["prev_hash"] != expected_prev:
            return {"valid": False, "checked_entries": len(rows), "broken_id": r["id"]}
        payload_str = json.dumps(
            {
                "ts_utc": r["ts_utc"],
                "actor_type": r["actor_type"],
                "actor_id": r["actor_id"],
                "actor_license": r["actor_license"],
                "action": r["action"],
                "resource_type": r["resource_type"],
                "resource_id": r["resource_id"],
                "details": json.loads(r["details_json"]),
                "ip_hash": r["ip_hash"],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        expected_hash = security.compute_audit_entry_hash(expected_prev, payload_str)
        if r["entry_hash"] != expected_hash:
            return {"valid": False, "checked_entries": len(rows), "broken_id": r["id"]}
        expected_prev = expected_hash
    return {"valid": True, "checked_entries": len(rows), "broken_id": None}


def _store_request_image_phi(request_id: str, image_data_url: Optional[str]) -> Optional[str]:
    if not image_data_url:
        return image_data_url
    storage = infra_adapters.EnvelopePHIStorage()
    if storage.mode != "inline_fernet":
        return storage.put_request_image(request_id, image_data_url.encode("utf-8"))
    return encrypt_phi_text(image_data_url)


def _load_request_image_phi(request_id: str, stored: Optional[str]) -> Optional[str]:
    if not stored:
        return stored
    if stored.startswith("phi_obj://"):
        p = stored[len("phi_obj://") :]
        try:
            with open(p, "r", encoding="ascii") as fh:
                return infra_adapters.EnvelopePHIStorage.open_envelope(fh.read().strip(), aad_id=request_id).decode("utf-8")
        except Exception:
            return None
    if stored.startswith(infra_adapters.EnvelopePHIStorage.ENV_PREFIX):
        try:
            return infra_adapters.EnvelopePHIStorage.open_envelope(stored, aad_id=request_id).decode("utf-8")
        except Exception:
            return None
    return decrypt_phi_text(stored)


def purge_expired_request_images(now: Optional[datetime] = None) -> int:
    ref_iso = _now_iso(now)
    storage = infra_adapters.EnvelopePHIStorage()
    with get_connection() as conn:
        expired_rows = conn.execute(
            """
            SELECT request_id, image_data_url
            FROM prescription_requests
            WHERE image_data_url IS NOT NULL
              AND image_expires_at IS NOT NULL
              AND image_expires_at <= ?
            """,
            (ref_iso,),
        ).fetchall()
        for r in expired_rows:
            storage.delete_object(r["image_data_url"])
        cur = conn.execute(
            """
            UPDATE prescription_requests
            SET image_data_url = NULL
            WHERE image_data_url IS NOT NULL
              AND image_expires_at IS NOT NULL
              AND image_expires_at <= ?
            """,
            (ref_iso,),
        )
        return cur.rowcount


def save_plan(
    plan_id: str,
    language: str,
    items: List[Dict[str, Any]],
    slot_times: Dict[str, str],
    patient_label: Optional[str] = None,
    pharmacist: Optional[Dict[str, Any]] = None,
    timezone: str = "Asia/Kolkata",
    pin: Optional[str] = None,
    consent_version: str = security.CONSENT_VERSION,
    cloud_ai_consent: bool = False,
) -> Dict[str, Any]:
    ts = _now_iso()
    local_today = _local_now_for_tz(timezone).date()
    stamped_items = _apply_course_dates(items, local_today)
    pharm_json = json.dumps(pharmacist) if pharmacist else None
    enc_label = encrypt_phi_text(patient_label)
    pin_hash: Optional[str] = None
    pin_salt: Optional[str] = None
    if pin and pin.strip():
        pin_hash, pin_salt = security.hash_password(pin.strip())

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO plans (
                plan_id, language, timezone, patient_label, pin_hash, pin_salt,
                consent_version, cloud_ai_consent, slot_times_json, items_json,
                pharmacist_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id) DO UPDATE SET
                language = excluded.language,
                timezone = excluded.timezone,
                patient_label = excluded.patient_label,
                pin_hash = COALESCE(excluded.pin_hash, plans.pin_hash),
                pin_salt = COALESCE(excluded.pin_salt, plans.pin_salt),
                consent_version = excluded.consent_version,
                cloud_ai_consent = excluded.cloud_ai_consent,
                slot_times_json = excluded.slot_times_json,
                items_json = excluded.items_json,
                pharmacist_json = COALESCE(excluded.pharmacist_json, plans.pharmacist_json),
                updated_at = excluded.updated_at
            """,
            (
                plan_id,
                language,
                timezone,
                enc_label,
                pin_hash,
                pin_salt,
                consent_version,
                1 if cloud_ai_consent else 0,
                json.dumps(slot_times),
                json.dumps(stamped_items),
                pharm_json,
                ts,
                ts,
            ),
        )
    return get_plan(plan_id)  # type: ignore[return-value]


def _row_to_plan(row: sqlite3.Row) -> Dict[str, Any]:
    keys = set(row.keys())
    return {
        "plan_id": row["plan_id"],
        "language": row["language"],
        "timezone": row["timezone"] if "timezone" in keys and row["timezone"] else "Asia/Kolkata",
        "patient_label": decrypt_phi_text(row["patient_label"]),
        "has_pin": bool(row["pin_hash"]) if "pin_hash" in keys else False,
        "consent_version": row["consent_version"] if "consent_version" in keys else security.CONSENT_VERSION,
        "cloud_ai_consent": bool(row["cloud_ai_consent"]) if "cloud_ai_consent" in keys else False,
        "slot_times": json.loads(row["slot_times_json"]),
        "items": json.loads(row["items_json"]),
        "pharmacist": json.loads(row["pharmacist_json"]) if row["pharmacist_json"] else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_plan(plan_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
    return _row_to_plan(row) if row else None


def verify_plan_pin(plan_id: str, pin: Optional[str]) -> bool:
    if not pin:
        return False
    with get_connection() as conn:
        row = conn.execute(
            "SELECT pin_hash, pin_salt FROM plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
    if not row or not row["pin_hash"] or not row["pin_salt"]:
        return False
    return security.verify_password(pin.strip(), row["pin_hash"], row["pin_salt"])


def verify_request_pin(request_id: str, pin: Optional[str]) -> bool:
    if not pin:
        return False
    with get_connection() as conn:
        row = conn.execute(
            "SELECT pin_hash, pin_salt FROM prescription_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    if not row or not row["pin_hash"] or not row["pin_salt"]:
        return False
    return security.verify_password(pin.strip(), row["pin_hash"], row["pin_salt"])


def update_plan_schedule(
    plan_id: str,
    slot_times: Dict[str, str],
    language: Optional[str] = None,
    timezone: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    existing = get_plan(plan_id)
    if not existing:
        return None
    new_lang = language or existing["language"]
    new_tz = timezone or existing.get("timezone") or "Asia/Kolkata"
    ts = _now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE plans
            SET slot_times_json = ?, language = ?, timezone = ?, updated_at = ?
            WHERE plan_id = ?
            """,
            (json.dumps(slot_times), new_lang, new_tz, ts, plan_id),
        )
    return get_plan(plan_id)


def _row_to_request(row: sqlite3.Row) -> Dict[str, Any]:
    keys = set(row.keys())
    raw_img = row["image_data_url"]
    raw_note = row["patient_note"]
    return {
        "request_id": row["request_id"],
        "status": row["status"],
        "progress_percent": STATUS_PROGRESS_MAP.get(row["status"], 25),
        "image_data_url": _load_request_image_phi(row["request_id"], raw_img),
        "image_encrypted": bool(
            raw_img
            and (
                str(raw_img).startswith(_ENC_PREFIX)
                or str(raw_img).startswith(infra_adapters.EnvelopePHIStorage.ENV_PREFIX)
                or str(raw_img).startswith(("phi_obj://", "s3://"))
            )
        ),
        "image_expires_at": row["image_expires_at"] if "image_expires_at" in keys else None,
        "patient_note": decrypt_phi_text(raw_note),
        "patient_note_encrypted": bool(raw_note and str(raw_note).startswith(_ENC_PREFIX)),
        "has_pin": bool(row["pin_hash"]) if "pin_hash" in keys else False,
        "consent_accepted": bool(row["consent_accepted"]) if "consent_accepted" in keys else True,
        "consent_version": row["consent_version"] if "consent_version" in keys else security.CONSENT_VERSION,
        "consent_at": row["consent_at"] if "consent_at" in keys else None,
        "cloud_ai_consent": bool(row["cloud_ai_consent"]) if "cloud_ai_consent" in keys else False,
        "pii_redacted": bool(row["pii_redacted"]) if "pii_redacted" in keys else True,
        "extracted_lines": json.loads(row["extracted_lines_json"]),
        "parser_engine_used": row["parser_engine_used"],
        "draft_items": json.loads(row["draft_items_json"]),
        "cross_verification": (
            json.loads(row["cross_verification_json"])
            if row["cross_verification_json"]
            else None
        ),
        "language": row["language"],
        "timezone": row["timezone"] if "timezone" in keys and row["timezone"] else "Asia/Kolkata",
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
        "timezone": req.get("timezone", "Asia/Kolkata"),
        "consent_version": req.get("consent_version", security.CONSENT_VERSION),
        "cloud_ai_consent": bool(req.get("cloud_ai_consent", False)),
        "pii_redacted": bool(req.get("pii_redacted", True)),
        "has_pin": bool(req.get("has_pin", False)),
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
    timezone: str = "Asia/Kolkata",
    image_ttl_hours: int = 12,
    pin: Optional[str] = None,
    consent_accepted: bool = True,
    consent_version: str = security.CONSENT_VERSION,
    cloud_ai_consent: bool = False,
    pii_redacted: bool = True,
) -> Dict[str, Any]:
    now = datetime.now()
    ts = _now_iso(now)
    expires_at = _now_iso(now + timedelta(hours=image_ttl_hours)) if image_data_url else None
    enc_img = _store_request_image_phi(request_id, image_data_url)
    enc_note = encrypt_phi_text(patient_note)
    cv_json = json.dumps(cross_verification) if cross_verification else None
    pin_hash: Optional[str] = None
    pin_salt: Optional[str] = None
    if pin and pin.strip():
        pin_hash, pin_salt = security.hash_password(pin.strip())

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prescription_requests (
                request_id, status, image_data_url, image_expires_at, patient_note,
                pin_hash, pin_salt, consent_accepted, consent_version, consent_at,
                cloud_ai_consent, pii_redacted,
                extracted_lines_json, parser_engine_used, draft_items_json, cross_verification_json,
                language, timezone, slot_times_json, pharmacist_json, plan_id,
                rejection_reason, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
            """,
            (
                request_id,
                status,
                enc_img,
                expires_at,
                enc_note,
                pin_hash,
                pin_salt,
                1 if consent_accepted else 0,
                consent_version,
                ts,
                1 if cloud_ai_consent else 0,
                1 if pii_redacted else 0,
                json.dumps(extracted_lines),
                parser_engine_used,
                json.dumps(draft_items),
                cv_json,
                language,
                timezone,
                json.dumps(slot_times),
                ts,
                ts,
            ),
        )
    return get_prescription_request(request_id)  # type: ignore[return-value]


def get_prescription_request(request_id: str) -> Optional[Dict[str, Any]]:
    purge_expired_request_images()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM prescription_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    return _row_to_request(row) if row else None


def list_prescription_requests(limit: int = 50) -> List[Dict[str, Any]]:
    purge_expired_request_images()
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
    cross_verification: Optional[Dict[str, Any]] = None,
    timezone: Optional[str] = None,
    approved_image_ttl_minutes: int = 15,
) -> Optional[Dict[str, Any]]:
    existing = get_prescription_request(request_id)
    if not existing:
        return None
    now = datetime.now()
    ts = _now_iso(now)
    tz = timezone or existing.get("timezone") or "Asia/Kolkata"
    verified_pharm = {**pharmacist, "verified_at": ts}
    with get_connection() as conn:
        req_sec = conn.execute(
            "SELECT pin_hash, pin_salt, consent_version, cloud_ai_consent FROM prescription_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    save_plan(
        plan_id=plan_id,
        language=language,
        items=items,
        slot_times=slot_times,
        pharmacist=verified_pharm,
        timezone=tz,
        consent_version=req_sec["consent_version"] if req_sec else security.CONSENT_VERSION,
        cloud_ai_consent=bool(req_sec["cloud_ai_consent"]) if req_sec else False,
    )
    if req_sec and req_sec["pin_hash"]:
        with get_connection() as conn:
            conn.execute(
                "UPDATE plans SET pin_hash = ?, pin_salt = ? WHERE plan_id = ?",
                (req_sec["pin_hash"], req_sec["pin_salt"], plan_id),
            )
    cv_json = json.dumps(cross_verification) if cross_verification is not None else None
    post_approve_exp = _now_iso(now + timedelta(minutes=approved_image_ttl_minutes))
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prescription_requests
            SET status = 'approved',
                draft_items_json = ?,
                cross_verification_json = COALESCE(?, cross_verification_json),
                language = ?,
                timezone = ?,
                slot_times_json = ?,
                pharmacist_json = ?,
                plan_id = ?,
                image_expires_at = CASE WHEN image_data_url IS NOT NULL THEN ? ELSE NULL END,
                rejection_reason = NULL,
                updated_at = ?
            WHERE request_id = ?
            """,
            (
                json.dumps(items),
                cv_json,
                language,
                tz,
                json.dumps(slot_times),
                json.dumps(verified_pharm),
                plan_id,
                post_approve_exp,
                ts,
                request_id,
            ),
        )
    return get_prescription_request(request_id)


def update_request_cross_verification(
    request_id: str,
    cross_verification: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    existing = get_prescription_request(request_id)
    if not existing:
        return None
    ts = _now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prescription_requests
            SET cross_verification_json = ?, updated_at = ?
            WHERE request_id = ?
            """,
            (json.dumps(cross_verification), ts, request_id),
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
    timezone_name: Optional[str] = None,
) -> Dict[str, Any]:
    if timezone_name is None and now is None:
        plan = get_plan(plan_id)
        timezone_name = plan.get("timezone") if plan else "Asia/Kolkata"
    ref_now = _local_now_for_tz(timezone_name, now=now)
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
    timezone_name: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    if timezone_name is None and dose_date is None:
        plan = get_plan(plan_id)
        timezone_name = plan.get("timezone") if plan else "Asia/Kolkata"
    target_date = dose_date or _local_now_for_tz(timezone_name).strftime("%Y-%m-%d")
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


def save_push_subscription(
    plan_id: str,
    endpoint: str,
    p256dh: Optional[str] = None,
    auth: Optional[str] = None,
    device_type: str = "phone",
    whatsapp_number: Optional[str] = None,
    channel: str = "webpush",
) -> Dict[str, Any]:
    ts = _now_iso()
    enc_wa = encrypt_phi_text(whatsapp_number)
    eff_channel = channel or ("whatsapp" if whatsapp_number else "webpush")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO push_subscriptions (plan_id, endpoint, p256dh, auth, device_type, channel, whatsapp_number, active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(plan_id, endpoint) DO UPDATE SET
                p256dh = excluded.p256dh,
                auth = excluded.auth,
                device_type = excluded.device_type,
                channel = excluded.channel,
                whatsapp_number = excluded.whatsapp_number,
                active = 1
            """,
            (plan_id, endpoint, p256dh, auth, device_type, eff_channel, enc_wa, ts),
        )
    return {
        "plan_id": plan_id,
        "endpoint": endpoint,
        "device_type": device_type,
        "channel": eff_channel,
        "whatsapp_number": whatsapp_number,
        "active": True,
        "created_at": ts,
    }


def deactivate_push_subscription(plan_id: str, endpoint: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE push_subscriptions SET active = 0 WHERE plan_id = ? AND endpoint = ?",
            (plan_id, endpoint),
        )


def list_push_subscriptions(plan_id: str, active_only: bool = False) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        sql = """
            SELECT plan_id, endpoint, p256dh, auth, device_type, channel, whatsapp_number, active, created_at
            FROM push_subscriptions
            WHERE plan_id = ?
        """
        if active_only:
            sql += " AND active = 1"
        sql += " ORDER BY id DESC"
        rows = conn.execute(sql, (plan_id,)).fetchall()
    out: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["active"] = bool(item.get("active", 1))
        item["whatsapp_number"] = decrypt_phi_text(item.get("whatsapp_number"))
        out.append(item)
    return out


def list_subscribed_plans(plan_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return active plans that have at least one active notification subscription."""
    with get_connection() as conn:
        if plan_id:
            rows = conn.execute(
                """
                SELECT DISTINCT p.* FROM plans p
                JOIN push_subscriptions s ON s.plan_id = p.plan_id
                WHERE p.plan_id = ? AND s.active = 1
                """,
                (plan_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT DISTINCT p.* FROM plans p
                JOIN push_subscriptions s ON s.plan_id = p.plan_id
                WHERE s.active = 1
                """
            ).fetchall()
    return [_row_to_plan(r) for r in rows]


def try_claim_reminder_dispatch(
    plan_id: str,
    dose_date: str,
    slot: str,
    channel: str,
    recipient_hash: str,
) -> bool:
    """Atomically reserve an idempotent reminder delivery slot; returns False if already sent/claimed."""
    ts = _now_iso()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO reminder_dispatches
                (plan_id, dose_date, slot, channel, recipient_hash, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (plan_id, dose_date, slot, channel, recipient_hash, ts, ts),
        )
        return cur.rowcount == 1


def update_reminder_dispatch_status(
    plan_id: str,
    dose_date: str,
    slot: str,
    channel: str,
    recipient_hash: str,
    status: str,
    provider_msg_id: Optional[str] = None,
    last_error: Optional[str] = None,
) -> None:
    ts = _now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE reminder_dispatches
            SET status = ?, provider_msg_id = ?, last_error = ?, updated_at = ?
            WHERE plan_id = ? AND dose_date = ? AND slot = ? AND channel = ? AND recipient_hash = ?
            """,
            (status, provider_msg_id, last_error, ts, plan_id, dose_date, slot, channel, recipient_hash),
        )


def list_reminder_dispatches(plan_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT plan_id, dose_date, slot, channel, status, provider_msg_id, last_error, created_at, updated_at
            FROM reminder_dispatches
            WHERE plan_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (plan_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_patient_data(
    plan_id: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Dict[str, int]:
    """DPDP Act 2023 / HIPAA Right to Erasure: permanently wipe PHI, images, plans & adherence."""
    deleted_plans = 0
    deleted_requests = 0
    storage = infra_adapters.EnvelopePHIStorage()
    with get_connection() as conn:
        target_plan_id = plan_id
        if request_id and not target_plan_id:
            row = conn.execute(
                "SELECT plan_id FROM prescription_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row and row["plan_id"]:
                target_plan_id = row["plan_id"]
        if request_id:
            for r in conn.execute("SELECT image_data_url FROM prescription_requests WHERE request_id = ?", (request_id,)).fetchall():
                storage.delete_object(r["image_data_url"])
            cur = conn.execute(
                "DELETE FROM prescription_requests WHERE request_id = ?",
                (request_id,),
            )
            deleted_requests += cur.rowcount
        if target_plan_id:
            for r in conn.execute("SELECT image_data_url FROM prescription_requests WHERE plan_id = ?", (target_plan_id,)).fetchall():
                storage.delete_object(r["image_data_url"])
            cur_req = conn.execute(
                "DELETE FROM prescription_requests WHERE plan_id = ?",
                (target_plan_id,),
            )
            deleted_requests += cur_req.rowcount
            cur_plan = conn.execute(
                "DELETE FROM plans WHERE plan_id = ?",
                (target_plan_id,),
            )
            deleted_plans += cur_plan.rowcount
    return {"deleted_plans": deleted_plans, "deleted_requests": deleted_requests}


def get_compliance_summary() -> Dict[str, Any]:
    with get_connection() as conn:
        req_rows = conn.execute(
            "SELECT image_data_url, patient_note, consent_accepted, cloud_ai_consent, pii_redacted FROM prescription_requests"
        ).fetchall()
        plan_rows = conn.execute("SELECT patient_label FROM plans").fetchall()
        pharm_count = int(
            conn.execute("SELECT COUNT(*) AS c FROM pharmacist_accounts WHERE is_active = 1").fetchone()["c"]
        )
        sess_count = int(conn.execute("SELECT COUNT(*) AS c FROM pharmacist_sessions").fetchone()["c"])

    total_reqs = len(req_rows)
    active_imgs = sum(1 for r in req_rows if r["image_data_url"])
    enc_imgs = sum(
        1
        for r in req_rows
        if r["image_data_url"]
        and (
            str(r["image_data_url"]).startswith(_ENC_PREFIX)
            or str(r["image_data_url"]).startswith(infra_adapters.EnvelopePHIStorage.ENV_PREFIX)
            or str(r["image_data_url"]).startswith(("phi_obj://", "s3://"))
        )
    )
    plaintext_imgs = active_imgs - enc_imgs

    notes_present = sum(1 for r in req_rows if r["patient_note"])
    enc_notes = sum(1 for r in req_rows if r["patient_note"] and str(r["patient_note"]).startswith(_ENC_PREFIX))
    labels_present = sum(1 for r in plan_rows if r["patient_label"])
    enc_labels = sum(1 for r in plan_rows if r["patient_label"] and str(r["patient_label"]).startswith(_ENC_PREFIX))

    chain = verify_audit_chain()
    return {
        "regulatory_framing": security.CDS_REGULATORY_FRAMING,
        "phi_encryption_at_rest": {
            "active_encrypted_images": enc_imgs,
            "plaintext_images": plaintext_imgs,
            "encrypted_patient_notes": enc_notes,
            "plaintext_patient_notes": notes_present - enc_notes,
            "encrypted_patient_labels": enc_labels,
            "plaintext_patient_labels": labels_present - enc_labels,
            "zero_plaintext_phi": (plaintext_imgs == 0 and (notes_present - enc_notes) == 0 and (labels_present - enc_labels) == 0),
        },
        "consent_and_redaction": {
            "total_requests": total_reqs,
            "consent_accepted_count": sum(1 for r in req_rows if int(r["consent_accepted"] or 0) == 1),
            "pii_redacted_before_storage_or_ai": sum(1 for r in req_rows if int(r["pii_redacted"] or 0) == 1),
            "cloud_ai_opted_in": sum(1 for r in req_rows if int(r["cloud_ai_consent"] or 0) == 1),
            "local_only_privacy_requests": sum(1 for r in req_rows if int(r["cloud_ai_consent"] or 0) == 0),
        },
        "auth_and_audit": {
            "active_pharmacist_accounts": pharm_count,
            "persisted_sessions": sess_count,
            "audit_chain": chain,
        },
    }
