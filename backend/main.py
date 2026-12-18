import asyncio
import base64
import hmac
import json
import logging
import os
import secrets
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from dotenv import load_dotenv
import db
import drug_catalog
import hpr_registry
import infra_adapters
import reminder_worker
import security
import tts_router
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from schemas import (
    DEFAULT_SLOT_TIMES,
    ApprovedPlanRequest,
    AssistantIntentRequest,
    ClinicalVerifyRequest,
    DevicePairRequest,
    DeviceType,
    DoseActionRequest,
    DosingItem,
    LanguageCode,
    PharmacistAccountCreateRequest,
    PharmacistApproveRequest,
    PharmacistLoginRequest,
    PharmacistRejectRequest,
    PrescriptionDraftResponse,
    PushSubscribeRequest,
    SamplePrescriptionRequest,
    SlotName,
    UpdateScheduleRequest,
    VoiceRequest,
)
from services import (
    append_verified_items_to_dataset,
    assess_image_readability,
    build_adaption_prompt,
    build_assistant_reply,
    build_due_reminders,
    build_full_clinical_audit,
    build_ics_calendar,
    build_zero_word_payload,
    compute_needs_pharmacist_review,
    compute_schedule_state,
    extract_and_cross_verify,
    get_adaption_endpoints,
    get_dataset_dir,
    has_vlm_fallback_configured,
    parse_voice_intent_from_transcript,
    probe_model_endpoints,
    redact_prescription_pii,
    synthesize_voice_audio,
    transcribe_audio_with_openai,
)
from schedule_engine import build_color_dot_sticker_svg
from validate_and_split import validate_and_split

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), ".env.prod"), override=False)
logger = logging.getLogger("medchitra")


broker = infra_adapters.ChannelBroker()


async def _reminder_scheduler_loop(interval_seconds: int = 60) -> None:
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            await reminder_worker.run_reminder_dispatch_cycle()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background reminder worker error: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    db.init_db()
    drug_catalog.init_drug_catalog()
    db.purge_expired_request_images()
    await broker.start()
    prewarm_task: Optional[asyncio.Task] = None
    if os.getenv("MEDCHITRA_PREWARM_TTS", "true").strip().lower() != "false":
        prewarm_task = asyncio.create_task(asyncio.to_thread(tts_router.prewarm_local_tts_models))
    reminder_task: Optional[asyncio.Task] = None
    if os.getenv("MEDCHITRA_REMINDER_WORKER", "false").strip().lower() == "true":
        interval = max(15, int(os.getenv("MEDCHITRA_REMINDER_INTERVAL_SECONDS", "60")))
        reminder_task = asyncio.create_task(_reminder_scheduler_loop(interval_seconds=interval))
    try:
        yield
    finally:
        for t in (prewarm_task, reminder_task):
            if t and not t.done():
                t.cancel()
        await broker.stop()


app = FastAPI(title="MedChitra Two-Front API", lifespan=lifespan)
_cors_env = (os.getenv("MEDCHITRA_CORS_ORIGINS") or "").strip()
_default_origins = ["http://127.0.0.1:8000", "http://localhost:8000"]
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip() and o.strip() != "*"] if _cors_env else _default_origins
if not _cors_origins:
    _cors_origins = _default_origins
_cors_creds = os.getenv("MEDCHITRA_CORS_CREDENTIALS", "false").strip().lower() == "true"

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_creds,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-Pharmacist-Token",
        "X-Patient-Token",
        "X-Caregiver-Pin",
    ],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self), geolocation=()")
    path = request.url.path
    if path.startswith("/api/") and not path.startswith("/api/device/voice-cue/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


def _client_ip_hash(request: Optional[Request]) -> str:
    host = request.client.host if (request and request.client) else None
    return security.hash_ip(host)


def _extract_token(
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Optional[str]:
    if x_pharmacist_token:
        return x_pharmacist_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if token:
        return token.strip()
    return None


def _get_optional_pharmacist(
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Optional[Dict[str, Any]]:
    tok = _extract_token(x_pharmacist_token, authorization, token)
    if not tok:
        return None
    db.init_db()
    return db.get_pharmacist_session(tok)


def require_pharmacist(
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    tok = _extract_token(x_pharmacist_token, authorization, token)
    if not tok:
        raise HTTPException(
            status_code=401,
            detail="Pharmacist authentication required. Please log in on the Pharmacist Verification Portal.",
        )
    db.init_db()
    persisted = db.get_pharmacist_session(tok)
    if persisted:
        return persisted
    raise HTTPException(
        status_code=401,
        detail="Pharmacist session expired or invalid. Please log in again.",
    )


def require_verified_pharmacist(
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    """Enforce verified State Pharmacy Council / ABDM HPR credentials before clinical sign-off."""
    status = pharmacist.get("verification_status", "verified" if pharmacist.get("is_verified") else "pending_kyc")
    if not pharmacist.get("is_verified") or status != "verified":
        raise HTTPException(
            status_code=403,
            detail=f"Pharmacist credential verification pending ({status}). Complete ABDM HPR / admin KYC before clinical sign-off.",
        )
    return pharmacist


def _authorize_patient_resource(
    resource_type: str,
    resource_id: str,
    request: Optional[Request] = None,
    x_patient_token: Optional[str] = None,
    token: Optional[str] = None,
    x_caregiver_pin: Optional[str] = None,
    pin: Optional[str] = None,
    x_pharmacist_token: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enforce capability token, verified Caregiver PIN, or authenticated pharmacist session
    for every PHI/request/plan endpoint.
    """
    # 1. Signed capability token (X-Patient-Token header or ?token=)
    cap_tok = (x_patient_token or token or "").strip()
    if cap_tok and security.verify_capability_token(cap_tok, resource_type, resource_id):
        return {"actor_type": "patient_token", "actor_id": resource_id}

    # 2. Authenticated Pharmacist session
    pharm = _get_optional_pharmacist(x_pharmacist_token, authorization, token)
    if pharm:
        return {
            "actor_type": "pharmacist",
            "actor_id": pharm.get("username") or pharm.get("license_id") or "pharmacist",
            "actor_license": pharm.get("license_id"),
        }

    # 3. Optional Caregiver PIN (rate-limited)
    supplied_pin = (x_caregiver_pin or pin or "").strip()
    if supplied_pin:
        ip_h = _client_ip_hash(request)
        if not security.rate_limiter.allow(f"pin:{resource_type}:{resource_id}:{ip_h}", 10, 60):
            raise HTTPException(status_code=429, detail="Too many PIN attempts. Try again shortly.")
        ok = (
            db.verify_plan_pin(resource_id, supplied_pin)
            if resource_type == "plan"
            else db.verify_request_pin(resource_id, supplied_pin)
        )
        if ok:
            return {"actor_type": "caregiver_pin", "actor_id": resource_id}

    raise HTTPException(
        status_code=401,
        detail="Valid patient capability token, caregiver PIN, or pharmacist session required.",
    )


def require_plan_access(
    plan_id: str,
    request: Request,
    x_patient_token: Optional[str] = Header(default=None),
    x_caregiver_pin: Optional[str] = Header(default=None),
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
    pin: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    plan = _require_plan(plan_id)
    actor = _authorize_patient_resource(
        "plan",
        plan_id,
        request=request,
        x_patient_token=x_patient_token,
        token=token,
        x_caregiver_pin=x_caregiver_pin,
        pin=pin,
        x_pharmacist_token=x_pharmacist_token,
        authorization=authorization,
    )
    return {"plan": plan, "actor": actor}


def require_request_access(
    request_id: str,
    request: Request,
    x_patient_token: Optional[str] = Header(default=None),
    x_caregiver_pin: Optional[str] = Header(default=None),
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
    pin: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    req_row = _require_request(request_id)
    actor = _authorize_patient_resource(
        "request",
        request_id,
        request=request,
        x_patient_token=x_patient_token,
        token=token,
        x_caregiver_pin=x_caregiver_pin,
        pin=pin,
        x_pharmacist_token=x_pharmacist_token,
        authorization=authorization,
    )
    return {"request_row": req_row, "actor": actor}


def _require_plan(plan_id: str) -> Dict[str, Any]:
    db.init_db()
    plan = db.get_plan(plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found.")
    return plan


def _require_request(request_id: str) -> Dict[str, Any]:
    db.init_db()
    req = db.get_prescription_request(request_id)
    if not req:
        raise HTTPException(status_code=404, detail="Prescription request not found.")
    return req


def _build_plan_bundle(plan: Dict[str, Any]) -> Dict[str, Any]:
    tz_name = plan.get("timezone") or "Asia/Kolkata"
    adherence = db.get_daily_adherence(plan["plan_id"], timezone_name=tz_name)
    schedule_state = compute_schedule_state(plan, adherence)
    devices = db.list_devices(plan["plan_id"])
    ref_date = None
    try:
        from datetime import date as _date

        ref_date = _date.fromisoformat(schedule_state["dose_date"])
    except Exception:
        pass
    zero_word_plan = build_zero_word_payload(
        plan_id=plan["plan_id"],
        items=plan["items"],
        adherence=adherence,
        ref_date=ref_date,
    )
    return {
        **plan,
        "plan_token": security.sign_capability_token("plan", plan["plan_id"]),
        "adherence": adherence,
        "schedule_state": schedule_state,
        "zero_word_plan": zero_word_plan,
        "devices": devices,
    }


def _customer_request_payload(req: Dict[str, Any]) -> Dict[str, Any]:
    payload = db.serialize_customer_request(req)
    payload["request_token"] = security.sign_capability_token("request", req["request_id"])
    if req["status"] == "approved" and req.get("plan_id"):
        plan = db.get_plan(req["plan_id"])
        if plan:
            payload["plan"] = _build_plan_bundle(plan)
            payload["plan_token"] = payload["plan"]["plan_token"]
    return payload


async def _stream_sse(channel: str, initial_event: Dict[str, Any]) -> StreamingResponse:
    queue = broker.subscribe(channel)

    async def event_generator() -> AsyncIterator[str]:
        try:
            yield f"data: {json.dumps(initial_event)}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=25.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            broker.unsubscribe(channel, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/health")
def health(probe: bool = Query(default=False)) -> Dict[str, Any]:
    db.init_db()
    drug_catalog.init_drug_catalog()
    endpoints = get_adaption_endpoints()
    adaption_primary = next((ep for ep in endpoints if ep["name"] == "primary"), None)
    payload: Dict[str, Any] = {
        "status": "ok",
        "storage": "sqlite",
        "phi_encryption_ready": True,
        "strict_patient_auth": True,
        "pii_redacted_before_storage": True,
        "regulatory_framing": security.CDS_REGULATORY_FRAMING["classification"],
        "drug_catalog_fts5_ready": True,
        "gemini_ready": bool(os.getenv("GEMINI_API_KEY")),
        "adaption_ready": adaption_primary is not None,
        "adaption_tunnel_ephemeral": bool(adaption_primary and adaption_primary.get("ephemeral_tunnel")),
        "adaption_backup_ready": any(ep["name"] == "backup" for ep in endpoints),
        "vlm_fallback_ready": has_vlm_fallback_configured(),
        "cv_ocr_ready": True,
        "openai_clinical_ready": bool(os.getenv("OPENAI_API_KEY")),
        "openai_clinical_model": os.getenv("OPENAI_CLINICAL_MODEL", "gpt-4.1-mini"),
        "openai_vision_tiebreaker": os.getenv("OPENAI_VISION_TIEBREAKER", "true").lower() != "false" and bool(os.getenv("OPENAI_API_KEY")),
        "openai_vision_model": os.getenv("OPENAI_VISION_MODEL", "gpt-4.1"),
        "openai_transcribe_model": os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe"),
        "custom_tts_ready": bool((os.getenv("CUSTOM_TTS_BASE_URL") or "").strip()),
        "hf_token_ready": bool((os.getenv("HF_TOKEN") or "").strip()),
        "hf_local_tts_ready": os.getenv("HF_LOCAL_TTS_ENABLED", "true").strip().lower() != "false",
        "tts_modulation_preset": os.getenv("TTS_MODULATION_PRESET", "warm_caregiver"),
        "elevenlabs_ready": bool(os.getenv("ELEVENLABS_API_KEY")),
        "tts_ready": True,
    }
    if probe:
        payload["endpoint_probe"] = probe_model_endpoints()
    return payload


@app.get("/api/compliance/notice")
def get_compliance_notice() -> Dict[str, Any]:
    """Public CDSCO / HIPAA / India DPDP Act 2023 transparency & intended-use notice."""
    return {
        **security.CDS_REGULATORY_FRAMING,
        "retention_policy": {
            "pre_approval_encrypted_image_ttl_hours": 12,
            "post_approval_encrypted_image_ttl_minutes": 15,
            "store_redacted_only": True,
            "patient_erasure_endpoint": "DELETE /api/patient-plan/{plan_id}",
        },
        "cloud_ai_posture": {
            "opt_in_required": True,
            "offline_zero_cloud_mode_supported": True,
            "pii_redaction_before_cloud": True,
            "text_phi_scrubbing_before_llm": True,
        },
    }


# ---------------------------------------------------------------------------
# FRONT 1: CUSTOMER / PATIENT PRESCRIPTION SUBMISSION & LIVE TRACKER
# ---------------------------------------------------------------------------

async def _read_extra_frames(frames: Optional[List[UploadFile]]) -> List[bytes]:
    extra: List[bytes] = []
    for frame in frames or []:
        if frame.content_type and not frame.content_type.startswith("image/"):
            continue
        data = await frame.read()
        if data:
            extra.append(data)
    return extra


@app.post("/api/requests/check-quality")
async def check_prescription_quality(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Instant (<100ms) Laplacian blur, contrast & resolution pre-flight check before upload."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG prescription image.")
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    return assess_image_readability(img_bytes)


@app.post("/api/requests/upload")
async def upload_prescription_request(
    request: Request,
    file: UploadFile = File(...),
    frames: Optional[List[UploadFile]] = File(default=None),
    language: LanguageCode = Form(default="en"),
    timezone: str = Form(default="Asia/Kolkata"),
    patient_note: Optional[str] = Form(default=None),
    reject_unreadable: bool = Form(default=False),
    consent_accepted: bool = Form(default=True),
    cloud_ai_consent: bool = Form(default=False),
    pin: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Customer uploads a prescription; redacts PII pixels BEFORE encrypted storage & respects cloud opt-in."""
    db.init_db()
    if not consent_accepted:
        raise HTTPException(
            status_code=422,
            detail="Explicit patient informed consent is required before processing prescription PHI.",
        )
    if pin and (len(pin.strip()) < 4 or len(pin.strip()) > 12):
        raise HTTPException(status_code=422, detail="Caregiver PIN must be 4-12 characters.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG prescription image.")
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    extra_frames = await _read_extra_frames(frames)

    qc = assess_image_readability(img_bytes)
    if reject_unreadable and not qc["readable"]:
        raise HTTPException(status_code=422, detail="; ".join(qc["issues"]) or "Photo is too blurry or blank.")

    # Privacy-by-design: redact header PII pixels BEFORE encrypted SQLite persistence
    redacted_bytes, pii_meta = await asyncio.to_thread(
        redact_prescription_pii,
        img_bytes,
        run_box_ocr=(not qc["is_blank"] and min(qc["width"], qc["height"]) >= 120),
    )
    b64_img = base64.b64encode(redacted_bytes).decode("ascii")
    image_data_url = f"data:image/jpeg;base64,{b64_img}"

    extracted_lines = []
    draft_items: list = []
    engine = "manual_pharmacist_entry"
    status = "uploaded"
    cross_verification = None

    try:
        extracted_lines, parsed_items, engine, cross_verification = await asyncio.to_thread(
            extract_and_cross_verify,
            img_bytes,
            file.content_type,
            extra_frames=extra_frames,
            patient_note=patient_note,
            reject_unreadable=reject_unreadable,
            allow_cloud_ai=cloud_ai_consent,
            pre_readability=qc,
            pre_redacted=(redacted_bytes, pii_meta),
        )
        draft_items = [item.model_dump() for item in parsed_items]
        status = "ai_parsed"
    except Exception as exc:
        logger.warning("OCR extraction failed on upload: %s", exc)
        status = "uploaded"
        engine = "manual_pharmacist_entry"
        cross_verification = {
            "mode": "manual_pharmacist_entry",
            "overall_status": "ocr_error",
            "error": str(exc),
            "readability": qc,
            "pii_redaction": pii_meta,
            "matched_count": 0,
            "mismatch_count": 0,
            "items": [],
        }

    request_id = security.generate_resource_id("req")
    req = db.create_prescription_request(
        request_id=request_id,
        status=status,
        image_data_url=image_data_url,
        extracted_lines=extracted_lines,
        parser_engine_used=engine,
        draft_items=draft_items,
        language=language,
        slot_times=dict(DEFAULT_SLOT_TIMES),
        patient_note=patient_note,
        cross_verification=cross_verification,
        timezone=timezone,
        image_ttl_hours=12,
        pin=pin,
        consent_accepted=consent_accepted,
        cloud_ai_consent=cloud_ai_consent,
        pii_redacted=True,
    )
    db.append_audit_log(
        actor_type="patient",
        actor_id=request_id,
        action="prescription_uploaded",
        resource_type="request",
        resource_id=request_id,
        details={
            "cloud_ai_consent": cloud_ai_consent,
            "pii_redacted_boxes": pii_meta.get("boxes_redacted", 0),
            "has_pin": bool(pin),
        },
        ip_hash=_client_ip_hash(request),
    )
    await broker.publish("pharmacist:queue", "queue_updated", {"request": req})
    return _customer_request_payload(req)


@app.post("/api/requests/sample")
async def submit_sample_prescription_request(
    req_body: SamplePrescriptionRequest,
    request: Request,
) -> Dict[str, Any]:
    """Submits a demo prescription into the live pharmacist verification queue."""
    db.init_db()
    if not req_body.consent_accepted:
        raise HTTPException(
            status_code=422,
            detail="Explicit patient informed consent is required before processing prescription PHI.",
        )
    sample_lines = [
        "Tab Dolo 650mg 1-0-1-0 PC x 5 days",
        "Cap Pan-D 1-0-0-0 AC x 7 days",
        "Syp Zincovit 5 mL 0-1-0-0 PC x 10 days",
        "Tab Cetirizine 10mg 1/2 tab 0-0-0-1 x 5 days",
    ]
    raw_sample_items = [
        DosingItem(
            raw_line=sample_lines[0],
            medicine_name="Dolo 650mg",
            dosage_form="tablet",
            pill_color="white",
            pill_shape="oval",
            morning_count=1,
            afternoon_count=0,
            evening_count=1,
            night_count=0,
            food_timing="after_food",
            duration_days=5,
        ),
        DosingItem(
            raw_line=sample_lines[1],
            medicine_name="Pan-D",
            dosage_form="capsule",
            pill_color="yellow",
            pill_shape="capsule",
            morning_count=1,
            afternoon_count=0,
            evening_count=0,
            night_count=0,
            food_timing="before_food",
            duration_days=7,
        ),
        DosingItem(
            raw_line=sample_lines[2],
            medicine_name="Zincovit Syrup",
            dosage_form="syrup",
            pill_color="orange",
            pill_shape="other",
            morning_count=0,
            afternoon_count=1,
            evening_count=0,
            night_count=0,
            dose_amount_ml=5.0,
            food_timing="after_food",
            duration_days=10,
        ),
        DosingItem(
            raw_line=sample_lines[3],
            medicine_name="Cetirizine 10mg",
            dosage_form="tablet",
            pill_color="blue",
            pill_shape="round",
            morning_count=0,
            afternoon_count=0,
            evening_count=0,
            night_count=1,
            dose_numerator=1,
            dose_denominator=2,
            food_timing="any_time",
            duration_days=5,
        ),
    ]
    sample_items = [
        {**item.model_dump(), "needs_pharmacist_review": compute_needs_pharmacist_review(item)}
        for item in raw_sample_items
    ]
    request_id = security.generate_resource_id("req")
    req = db.create_prescription_request(
        request_id=request_id,
        status="ai_parsed",
        image_data_url=None,
        extracted_lines=sample_lines,
        parser_engine_used="sample_demo_draft",
        draft_items=sample_items,
        language=req_body.language,
        slot_times=dict(DEFAULT_SLOT_TIMES),
        patient_note=req_body.patient_note or "Sample prescription submitted by patient",
        timezone=req_body.timezone,
        pin=req_body.pin,
        consent_accepted=req_body.consent_accepted,
        cloud_ai_consent=req_body.cloud_ai_consent,
        pii_redacted=True,
    )
    db.append_audit_log(
        actor_type="patient",
        actor_id=request_id,
        action="sample_submitted",
        resource_type="request",
        resource_id=request_id,
        details={"cloud_ai_consent": req_body.cloud_ai_consent},
        ip_hash=_client_ip_hash(request),
    )
    await broker.publish("pharmacist:queue", "queue_updated", {"request": req})
    return _customer_request_payload(req)


@app.get("/api/requests/{request_id}")
def get_customer_request_status(
    auth: Dict[str, Any] = Depends(require_request_access),
) -> Dict[str, Any]:
    return _customer_request_payload(auth["request_row"])


@app.get("/api/requests/{request_id}/events")
async def stream_customer_request_events(
    request_id: str,
    auth: Dict[str, Any] = Depends(require_request_access),
) -> StreamingResponse:
    return await _stream_sse(
        f"request:{request_id}",
        {"type": "connected", "request": _customer_request_payload(auth["request_row"])},
    )


@app.delete("/api/requests/{request_id}")
async def delete_customer_request(
    request_id: str,
    request: Request,
    auth: Dict[str, Any] = Depends(require_request_access),
) -> Dict[str, Any]:
    """DPDP Act 2023 / HIPAA Right to Erasure: wipe prescription request & linked plan."""
    res = db.delete_patient_data(request_id=request_id)
    actor = auth["actor"]
    db.append_audit_log(
        actor_type=actor["actor_type"],
        actor_id=actor["actor_id"],
        actor_license=actor.get("actor_license"),
        action="dpdp_right_to_erasure",
        resource_type="request",
        resource_id=request_id,
        details=res,
        ip_hash=_client_ip_hash(request),
    )
    return {"erased": True, **res}


# ---------------------------------------------------------------------------
# FRONT 2: PHARMACIST & APP-DEV VERIFICATION PORTAL (DB AUTH + AUDIT LOGGED)
# ---------------------------------------------------------------------------

@app.post("/api/pharmacist/login")
def pharmacist_login(body: PharmacistLoginRequest, request: Request) -> Dict[str, Any]:
    ip_h = _client_ip_hash(request)
    if not security.rate_limiter.allow(f"pharm_login:{ip_h}", 20, 60):
        raise HTTPException(status_code=429, detail="Too many login attempts. Please wait 1 minute.")

    pwd = (body.password or body.access_key or "").strip()
    if not pwd:
        raise HTTPException(status_code=401, detail="Password is required.")

    db.init_db()
    profile, err = db.verify_pharmacist_credentials(body.username, pwd)
    if err == "locked":
        db.append_audit_log(
            actor_type="pharmacist",
            actor_id=body.username.strip().lower(),
            action="login_locked",
            resource_type="auth",
            resource_id=body.username.strip().lower(),
            ip_hash=ip_h,
        )
        raise HTTPException(
            status_code=423,
            detail="Account temporarily locked after repeated failed attempts. Try again in 15 minutes.",
        )
    if not profile:
        db.append_audit_log(
            actor_type="pharmacist",
            actor_id=body.username.strip().lower(),
            action="login_failed",
            resource_type="auth",
            resource_id=body.username.strip().lower(),
            ip_hash=ip_h,
        )
        raise HTTPException(status_code=401, detail="Invalid pharmacist username or password.")

    token = secrets.token_urlsafe(32)
    db.save_pharmacist_session(token, profile)
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=profile["username"],
        actor_license=profile["license_id"],
        action="login_success",
        resource_type="auth",
        resource_id=profile["username"],
        details={"role": profile["role"]},
        ip_hash=ip_h,
    )
    return {"token": token, "pharmacist": profile}


@app.post("/api/pharmacist/logout")
def pharmacist_logout(
    request: Request,
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    tok = _extract_token(x_pharmacist_token, authorization, None)
    if tok:
        db.revoke_pharmacist_session(tok)
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="logout",
        resource_type="auth",
        resource_id=pharmacist.get("username") or pharmacist["license_id"],
        ip_hash=_client_ip_hash(request),
    )
    return {"logged_out": True}


@app.post("/api/pharmacist/accounts")
async def create_pharmacist_user(
    body: PharmacistAccountCreateRequest,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    if pharmacist.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required to provision pharmacist accounts.")
    hpr_res = await hpr_registry.verify_pharmacist_with_registry(
        license_id=body.license_id,
        name=body.name,
        council_registry=body.council_registry,
        hpr_id=body.hpr_id,
    )
    try:
        created = db.create_pharmacist_account(
            username=body.username,
            password=body.password,
            name=body.name,
            qualification=body.qualification,
            license_id=body.license_id,
            council_registry=body.council_registry,
            pharmacy_name=body.pharmacy_name,
            role=body.role,
            hpr_id=hpr_res.get("hpr_id") or body.hpr_id,
            verification_status=hpr_res.get("status", "pending_kyc"),
            verifier_source=hpr_res.get("verifier_source", "pending_kyc"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="pharmacist_account_created",
        resource_type="pharmacist_account",
        resource_id=created["username"],
        details={
            "license_id": created["license_id"],
            "role": created["role"],
            "verification_status": created["verification_status"],
            "verifier_source": created["verifier_source"],
        },
        ip_hash=_client_ip_hash(request),
    )
    return {"account": created, "registry_check": hpr_res}


@app.post("/api/pharmacist/accounts/{username}/verify-hpr")
async def verify_pharmacist_account_kyc(
    username: str,
    request: Request,
    hpr_id: Optional[str] = Form(default=None),
    approve_manual: bool = Form(default=False),
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    if pharmacist.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required to verify pharmacist KYC.")
    accounts = {a["username"]: a for a in db.list_pharmacist_accounts()}
    target = accounts.get(username.strip().lower())
    if not target:
        raise HTTPException(status_code=404, detail="Pharmacist account not found.")

    if approve_manual:
        res_status = "verified"
        verifier_source = f"admin_maker_checker:{pharmacist.get('username')}"
        eff_hpr = hpr_id or target.get("hpr_id")
        registry_check = {"verified": True, "status": "verified", "verifier_source": verifier_source}
    else:
        registry_check = await hpr_registry.verify_pharmacist_with_registry(
            license_id=target["license_id"],
            name=target["name"],
            council_registry=target["council_registry"],
            hpr_id=hpr_id or target.get("hpr_id"),
        )
        res_status = registry_check["status"]
        verifier_source = registry_check["verifier_source"]
        eff_hpr = registry_check.get("hpr_id")

    updated = db.update_pharmacist_verification_status(
        username=target["username"],
        verification_status=res_status,
        verifier_source=verifier_source,
        hpr_id=eff_hpr,
    )
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="pharmacist_kyc_updated",
        resource_type="pharmacist_account",
        resource_id=target["username"],
        details={"verification_status": res_status, "verifier_source": verifier_source},
        ip_hash=_client_ip_hash(request),
    )
    return {"account": updated, "registry_check": registry_check}


@app.get("/api/pharmacist/infra-status")
def get_pharmacist_infra_status(_: Dict[str, Any] = Depends(require_pharmacist)) -> Dict[str, Any]:
    return {
        **infra_adapters.get_infra_status(),
        "sse_broker_mode": broker.backend_mode,
        "drug_catalog_stats": drug_catalog.catalog_stats(),
    }


@app.get("/api/pharmacist/accounts")
def list_registered_pharmacists(
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    return {"accounts": db.list_pharmacist_accounts()}


@app.get("/api/pharmacist/audit-logs")
def get_pharmacist_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    return {"chain": db.verify_audit_chain(), "entries": db.list_audit_logs(limit=limit)}


@app.get("/api/pharmacist/compliance-report")
def get_pharmacist_compliance_report(
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    return db.get_compliance_summary()


@app.get("/api/pharmacist/me")
def pharmacist_me(pharmacist: Dict[str, Any] = Depends(require_pharmacist)) -> Dict[str, Any]:
    return {"pharmacist": pharmacist}


@app.get("/api/pharmacist/queue")
def get_pharmacist_queue(_: Dict[str, Any] = Depends(require_pharmacist)) -> Dict[str, Any]:
    db.init_db()
    return {"requests": db.list_prescription_requests()}


@app.get("/api/pharmacist/queue/events")
async def stream_pharmacist_queue(
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> StreamingResponse:
    return await _stream_sse("pharmacist:queue", {"type": "connected"})


@app.post("/api/pharmacist/requests/{request_id}/claim")
async def claim_request(
    request_id: str,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    _require_request(request_id)
    updated = db.claim_prescription_request(request_id, pharmacist)
    assert updated is not None
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="request_claimed",
        resource_type="request",
        resource_id=request_id,
        ip_hash=_client_ip_hash(request),
    )
    customer_payload = _customer_request_payload(updated)
    await broker.publish(f"request:{request_id}", "request_updated", {"request": customer_payload})
    await broker.publish("pharmacist:queue", "queue_updated", {"request": updated})
    return {"request": updated}


@app.post("/api/pharmacist/requests/{request_id}/clinical-verify")
async def clinical_verify_request(
    request_id: str,
    body: ClinicalVerifyRequest,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    """Run chemistry, interaction, alignment & patient-health audit (offline-only unless patient opted into cloud AI)."""
    existing = _require_request(request_id)
    patient_ctx = body.patient_health_profile or existing.get("patient_note")
    allow_cloud = bool(existing.get("cloud_ai_consent"))
    _, warnings, clinical_report = build_full_clinical_audit(
        body.items,
        extracted_lines=existing.get("extracted_lines") or [],
        patient_note=patient_ctx,
        run_openai_audit=allow_cloud,
        allow_cloud_ai=allow_cloud,
    )
    cv = dict(existing.get("cross_verification") or {"mode": existing.get("parser_engine_used", "manual")})
    cv["safety_warnings"] = warnings
    cv["safety_warning_count"] = len(warnings)
    if clinical_report is not None:
        cv["clinical_verification"] = clinical_report
    updated = db.update_request_cross_verification(request_id, cv)
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="clinical_verify",
        resource_type="request",
        resource_id=request_id,
        details={"allow_cloud_ai": allow_cloud, "warning_count": len(warnings)},
        ip_hash=_client_ip_hash(request),
    )
    return {
        "request": updated,
        "clinical_verification": clinical_report,
        "safety_warnings": warnings,
    }


@app.post("/api/pharmacist/requests/{request_id}/approve")
async def approve_request(
    request_id: str,
    body: PharmacistApproveRequest,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_verified_pharmacist),
) -> Dict[str, Any]:
    existing = _require_request(request_id)
    plan_id = existing.get("plan_id") or security.generate_resource_id("pln")
    slot_times = body.slot_times.model_dump() if body.slot_times else dict(DEFAULT_SLOT_TIMES)
    pharm_with_notes = {**pharmacist, "notes": body.notes}
    verified_items = [{**item.model_dump(), "needs_pharmacist_review": False} for item in body.items]
    allow_cloud = bool(existing.get("cloud_ai_consent")) and bool((os.getenv("OPENAI_API_KEY") or "").strip())

    _, warnings, clinical_report = build_full_clinical_audit(
        body.items,
        extracted_lines=existing.get("extracted_lines") or [],
        patient_note=existing.get("patient_note"),
        run_openai_audit=allow_cloud,
        allow_cloud_ai=bool(existing.get("cloud_ai_consent")),
    )
    updated_cv = dict(existing.get("cross_verification") or {"mode": existing.get("parser_engine_used", "manual")})
    updated_cv["safety_warnings"] = warnings
    updated_cv["safety_warning_count"] = len(warnings)
    if clinical_report is not None:
        updated_cv["clinical_verification"] = clinical_report

    updated = db.approve_prescription_request(
        request_id=request_id,
        items=verified_items,
        language=body.language,
        slot_times=slot_times,
        pharmacist=pharm_with_notes,
        plan_id=plan_id,
        cross_verification=updated_cv,
        timezone=body.timezone,
    )
    assert updated is not None
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="prescription_approved",
        resource_type="plan",
        resource_id=plan_id,
        details={"request_id": request_id, "item_count": len(verified_items)},
        ip_hash=_client_ip_hash(request),
    )
    items_for_dataset = [
        item if item.raw_line.strip() else item.model_copy(
            update={"raw_line": existing["extracted_lines"][idx]}
        )
        if idx < len(existing.get("extracted_lines", []))
        else item
        for idx, item in enumerate(body.items)
    ]
    append_verified_items_to_dataset(items_for_dataset)
    customer_payload = _customer_request_payload(updated)
    await broker.publish(f"request:{request_id}", "request_updated", {"request": customer_payload})
    await broker.publish("pharmacist:queue", "queue_updated", {"request": updated})
    if customer_payload.get("plan"):
        await broker.publish(f"plan:{plan_id}", "plan_updated", {"plan": customer_payload["plan"]})
    return {"request": updated, "plan": customer_payload.get("plan"), "clinical_verification": clinical_report}


@app.post("/api/pharmacist/dictate-note")
async def dictate_pharmacist_note(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    """Transcribe dictated pharmacist counseling notes using gpt-4o-mini-transcribe."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio clip.")
    try:
        text = transcribe_audio_with_openai(
            audio_bytes,
            filename=audio.filename or "note.webm",
            language=language,
        )
        return {
            "text": text,
            "model": os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe"),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Voice transcription unavailable: {exc}")


@app.post("/api/pharmacist/requests/{request_id}/reject")
async def reject_request(
    request_id: str,
    body: PharmacistRejectRequest,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_verified_pharmacist),
) -> Dict[str, Any]:
    _require_request(request_id)
    updated = db.reject_prescription_request(request_id, pharmacist, body.reason)
    assert updated is not None
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="prescription_rejected",
        resource_type="request",
        resource_id=request_id,
        details={"reason": body.reason[:120]},
        ip_hash=_client_ip_hash(request),
    )
    customer_payload = _customer_request_payload(updated)
    await broker.publish(f"request:{request_id}", "request_updated", {"request": customer_payload})
    await broker.publish("pharmacist:queue", "queue_updated", {"request": updated})
    return {"request": updated}


@app.post("/api/pharmacist/dataset/validate-split")
async def validate_and_split_dataset(
    file: Optional[UploadFile] = File(default=None),
    val_ratio: float = Form(default=0.1),
    seed: int = Form(default=42),
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    """Validate uploaded medchitra_real.jsonl (or live verified dataset) and output 90/10 splits."""
    dataset_dir = get_dataset_dir()
    os.makedirs(dataset_dir, exist_ok=True)
    input_path = os.path.join(dataset_dir, "medchitra_real.jsonl")

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded JSONL file is empty.")
        with open(input_path, "wb") as fh:
            fh.write(raw_bytes)
    elif not os.path.exists(input_path):
        raise HTTPException(
            status_code=404,
            detail="No medchitra_real.jsonl found yet. Upload one or approve prescriptions with OCR lines first.",
        )

    try:
        return validate_and_split(
            input_path=input_path,
            out_dir=dataset_dir,
            val_ratio=val_ratio,
            seed=seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/pharmacist/dataset/download/{split}")
def download_dataset_split(
    split: str,
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> FileResponse:
    filename_map = {
        "raw": "medchitra_real.jsonl",
        "train": "medchitra_real_train.jsonl",
        "val": "medchitra_real_val.jsonl",
        "invalid": "medchitra_invalid.jsonl",
    }
    if split not in filename_map:
        raise HTTPException(status_code=400, detail="Invalid split. Use raw, train, val, or invalid.")
    file_path = os.path.join(get_dataset_dir(), filename_map[split])
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail=f"{filename_map[split]} has not been generated yet.")
    return FileResponse(file_path, media_type="application/x-ndjson", filename=filename_map[split])


@app.post("/api/pharmacist/purge-expired-images")
def purge_expired_images(_: Dict[str, Any] = Depends(require_pharmacist)) -> Dict[str, Any]:
    db.init_db()
    purged = db.purge_expired_request_images()
    return {"purged_count": purged}


@app.get("/api/drugs/search")
def search_drugs(
    q: str = Query(default=""),
    limit: int = Query(default=12, ge=1, le=50),
) -> Dict[str, Any]:
    """Fast (<5ms) offline SQLite FTS5 Indian + global drug knowledge graph lookup."""
    results = drug_catalog.search_drug_catalog(q, limit=limit)
    return {"query": q, "count": len(results), "results": results}


# ---------------------------------------------------------------------------
# PATIENT PLAN, CROSS-DEVICE SYNC, SMART CLOCK, WATCH & VOICE ASSISTANT APIs
# ---------------------------------------------------------------------------

@app.post("/api/scan-prescription", response_model=PrescriptionDraftResponse)
async def scan_prescription(
    file: UploadFile = File(...),
    frames: Optional[List[UploadFile]] = File(default=None),
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> PrescriptionDraftResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG prescription image.")
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    extra_frames = await _read_extra_frames(frames)
    try:
        lines, items, engine, cross_verification = await asyncio.to_thread(
            extract_and_cross_verify,
            img_bytes,
            file.content_type,
            extra_frames=extra_frames,
        )
        prompts = [build_adaption_prompt(line) for line in lines]
        return PrescriptionDraftResponse(
            extracted_lines=lines,
            adaption_prompts=prompts,
            items=items,
            parser_engine_used=engine,
            cross_verification=cross_verification,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/approve-plan")
async def approve_plan(
    req: ApprovedPlanRequest,
    request: Request,
    pharmacist: Dict[str, Any] = Depends(require_verified_pharmacist),
) -> Dict[str, Any]:
    db.init_db()
    plan_id = security.generate_resource_id("pln")
    slot_times = req.slot_times.model_dump() if req.slot_times else dict(DEFAULT_SLOT_TIMES)
    pharm_dict = req.pharmacist.model_dump() if req.pharmacist else pharmacist
    plan = db.save_plan(
        plan_id=plan_id,
        language=req.language,
        items=[item.model_dump() for item in req.items],
        slot_times=slot_times,
        patient_label=req.patient_label,
        pharmacist=pharm_dict,
        timezone=req.timezone,
        pin=req.pin,
        cloud_ai_consent=req.cloud_ai_consent,
    )
    db.append_audit_log(
        actor_type="pharmacist",
        actor_id=pharmacist.get("username") or pharmacist["license_id"],
        actor_license=pharmacist.get("license_id"),
        action="plan_created",
        resource_type="plan",
        resource_id=plan_id,
        ip_hash=_client_ip_hash(request),
    )
    bundle = _build_plan_bundle(plan)
    await broker.publish(f"plan:{plan_id}", "plan_updated", {"plan": bundle})
    return bundle


@app.get("/api/patient-plan/{plan_id}")
def get_patient_plan(auth: Dict[str, Any] = Depends(require_plan_access)) -> Dict[str, Any]:
    return _build_plan_bundle(auth["plan"])


@app.delete("/api/patient-plan/{plan_id}")
async def delete_patient_plan(
    plan_id: str,
    request: Request,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    """DPDP Act 2023 / HIPAA Right to Erasure: permanently wipe plan, PHI & adherence logs."""
    res = db.delete_patient_data(plan_id=plan_id)
    actor = auth["actor"]
    db.append_audit_log(
        actor_type=actor["actor_type"],
        actor_id=actor["actor_id"],
        actor_license=actor.get("actor_license"),
        action="dpdp_right_to_erasure",
        resource_type="plan",
        resource_id=plan_id,
        details=res,
        ip_hash=_client_ip_hash(request),
    )
    return {"erased": True, **res}


@app.patch("/api/patient-plan/{plan_id}/schedule")
async def update_schedule(
    plan_id: str,
    req: UpdateScheduleRequest,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    updated = db.update_plan_schedule(
        plan_id=plan_id,
        slot_times=req.slot_times.model_dump(),
        language=req.language,
        timezone=req.timezone,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Plan not found.")
    bundle = _build_plan_bundle(updated)
    await broker.publish(f"plan:{plan_id}", "plan_updated", {"plan": bundle})
    return bundle


@app.post("/api/patient-plan/{plan_id}/dose")
async def log_dose_action(
    plan_id: str,
    req: DoseActionRequest,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    plan = auth["plan"]
    event = db.record_dose_event(
        plan_id=plan_id,
        slot=req.slot,
        status=req.status,
        device_type=req.device_type,
        snooze_minutes=req.snooze_minutes,
        dose_date=req.dose_date,
        timezone_name=plan.get("timezone", "Asia/Kolkata"),
    )
    bundle = _build_plan_bundle(plan)
    await broker.publish(
        f"plan:{plan_id}",
        "dose_logged",
        {"event": event, "adherence": bundle["adherence"], "schedule_state": bundle["schedule_state"]},
    )
    return {"event": event, **bundle}


@app.get("/api/patient-plan/{plan_id}/events")
async def stream_plan_events(
    plan_id: str,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> StreamingResponse:
    return await _stream_sse(f"plan:{plan_id}", {"type": "connected", "plan_id": plan_id})


@app.get("/api/patient-plan/{plan_id}/calendar.ics")
def download_plan_ics(
    plan_id: str,
    days: int = Query(default=14, ge=1, le=90),
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Response:
    """Download RFC 5545 .ics calendar alarms so OS calendars ring even when browser tabs sleep."""
    plan = auth["plan"]
    ics_text = build_ics_calendar(plan, days_ahead=days)
    return Response(
        content=ics_text,
        media_type="text/calendar",
        headers={"Content-Disposition": f'attachment; filename="medchitra-{security.sanitize_filename(plan_id)}.ics"'},
    )


@app.get("/api/patient-plan/{plan_id}/stickers.svg")
def download_color_dot_stickers(
    plan_id: str,
    request: Request,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Response:
    """Download printable Color-Dot blister-strip QR Sticker Sheet SVG."""
    base = str(request.base_url).rstrip("/")
    svg = build_color_dot_sticker_svg(auth["plan"], voice_base_url=base)
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Content-Disposition": f'inline; filename="medchitra-stickers-{security.sanitize_filename(plan_id)}.svg"'},
    )


@app.post("/api/patient-plan/{plan_id}/push-subscribe")
def subscribe_plan_push(
    plan_id: str,
    req: PushSubscribeRequest,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    sub = db.save_push_subscription(
        plan_id=plan_id,
        endpoint=req.endpoint,
        p256dh=req.p256dh,
        auth=req.auth,
        device_type=req.device_type,
        whatsapp_number=req.whatsapp_number,
        channel=req.channel,
    )
    return {"subscription": sub}


@app.post("/api/patient-plan/{plan_id}/check-reminders")
def check_plan_reminders(
    plan_id: str,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    """Evaluate due dose slots in plan timezone and build Web Push / WhatsApp / IVR dispatch payloads."""
    plan = auth["plan"]
    adherence = db.get_daily_adherence(plan_id, timezone_name=plan.get("timezone", "Asia/Kolkata"))
    subs = db.list_push_subscriptions(plan_id, active_only=True)
    return build_due_reminders(plan, adherence, subs)


@app.post("/api/patient-plan/{plan_id}/reminders/dispatch")
async def dispatch_plan_reminders_now(
    plan_id: str,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    """Trigger idempotent omnichannel reminder dispatch (Web Push / WhatsApp Audio / IVR) for this plan."""
    return await reminder_worker.run_reminder_dispatch_cycle(plan_id_filter=plan_id)


@app.get("/api/patient-plan/{plan_id}/reminders/history")
def get_plan_reminder_history(
    plan_id: str,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    return {"plan_id": plan_id, "dispatches": db.list_reminder_dispatches(plan_id)}


@app.post("/api/webhooks/ivr/dtmf")
async def handle_ivr_dtmf_webhook(
    request: Request,
    plan_id: str = Query(...),
    slot: SlotName = Query(...),
    x_medchitra_webhook_secret: Optional[str] = Header(default=None),
) -> Response:
    """Regional IVR DTMF callback: Press 1 -> mark taken, Press 2 -> snooze 15m."""
    configured_secret = (os.getenv("MEDCHITRA_WEBHOOK_SECRET") or "").strip()
    if configured_secret:
        if not x_medchitra_webhook_secret or not hmac.compare_digest(x_medchitra_webhook_secret, configured_secret):
            raise HTTPException(status_code=403, detail="Invalid IVR webhook signature.")
    else:
        # Also allow signed capability token query param in dev
        cap = (request.query_params.get("token") or "").strip()
        if not security.verify_capability_token(cap, "plan", plan_id):
            raise HTTPException(status_code=403, detail="Webhook secret or capability token required.")

    digits = (request.query_params.get("Digits") or "").strip()
    if not digits:
        try:
            body_bytes = await request.body()
            raw_txt = body_bytes.decode("utf-8", errors="ignore")
            if raw_txt.startswith("{"):
                digits = str(json.loads(raw_txt).get("Digits", "")).strip()
            else:
                from urllib.parse import parse_qs

                parsed_qs = parse_qs(raw_txt)
                digits = (parsed_qs.get("Digits") or [""])[0].strip()
        except Exception:
            digits = ""

    plan = _require_plan(plan_id)
    if digits == "2":
        status_choice = "snoozed"
        say_msg = "MedChitra snoozed your dose reminder by 15 minutes."
    else:
        status_choice = "taken"
        say_msg = "Thank you. Your dose has been recorded in MedChitra."

    event = db.record_dose_event(
        plan_id=plan_id,
        slot=slot,
        status=status_choice,
        device_type="phone",
        snooze_minutes=15,
        timezone_name=plan.get("timezone", "Asia/Kolkata"),
    )
    bundle = _build_plan_bundle(plan)
    await broker.publish(
        f"plan:{plan_id}",
        "dose_logged",
        {"event": event, "adherence": bundle["adherence"], "schedule_state": bundle["schedule_state"]},
    )
    twiml = f'<?xml version="1.0" encoding="UTF-8"?><Response><Say>{say_msg}</Say></Response>'
    return Response(content=twiml, media_type="application/xml")


@app.get("/api/push/vapid-public-key")
def get_vapid_public_key() -> Dict[str, Any]:
    """Return the non-secret VAPID ECDSA public key for browser Web Push subscriptions."""
    return {
        "vapid_public_key": (os.getenv("VAPID_PUBLIC_KEY") or "").strip(),
        "configured": bool((os.getenv("VAPID_PUBLIC_KEY") or "").strip() and (os.getenv("VAPID_PRIVATE_KEY") or "").strip()),
    }


@app.post("/api/device/pair/{plan_id}")
async def pair_device(
    plan_id: str,
    req: DevicePairRequest,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    device = db.pair_device(plan_id, req.device_name, req.device_type)
    devices = db.list_devices(plan_id)
    await broker.publish(f"plan:{plan_id}", "device_paired", {"device": device, "devices": devices})
    return {"device": device, "devices": devices}


@app.get("/api/patient-plan/{plan_id}/devices")
def get_paired_devices(
    plan_id: str,
    _: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    return {"plan_id": plan_id, "devices": db.list_devices(plan_id)}


@app.get("/api/device/next-dose/{plan_id}")
def get_device_next_dose(
    plan_id: str,
    slot: Optional[SlotName] = Query(default=None),
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    """Lightweight payload for smart alarm clocks, watches, and IoT displays."""
    plan = auth["plan"]
    adherence = db.get_daily_adherence(plan_id, timezone_name=plan.get("timezone", "Asia/Kolkata"))
    state = compute_schedule_state(plan, adherence)
    target_slot = slot or state["active_slot"] or "morning"
    slot_data = state["slots"][target_slot]
    cap_tok = security.sign_capability_token("plan", plan_id)
    return {
        "plan_id": plan_id,
        "language": plan["language"],
        "timezone": state["timezone"],
        "server_time": state["server_time"],
        "active_slot": state["active_slot"],
        "next_slot": state["next_slot"],
        "next_alarm_time": state["next_alarm_time"],
        "minutes_until_next": state["minutes_until_next"],
        "is_alarm_ringing": state["is_alarm_ringing"],
        "slot": target_slot,
        "slot_status": slot_data["status"],
        "items": slot_data["items"],
        "voice_cue_text": slot_data["voice_cue_text"],
        "voice_cue_url": f"/api/device/voice-cue/{plan_id}/{target_slot}?token={cap_tok}",
    }


@app.get("/api/device/zero-word/{plan_id}")
def get_device_zero_word_plan(
    plan_id: str,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Dict[str, Any]:
    """Strict zero-word icon/audio payload (no medicine names, counts, or readable text)."""
    plan = auth["plan"]
    tz_name = plan.get("timezone") or "Asia/Kolkata"
    adherence = db.get_daily_adherence(plan_id, timezone_name=tz_name)
    state = compute_schedule_state(plan, adherence)
    from datetime import date as _date

    ref_date = _date.fromisoformat(state["dose_date"])
    return build_zero_word_payload(
        plan_id=plan_id,
        items=plan["items"],
        adherence=adherence,
        ref_date=ref_date,
    )


@app.get("/api/device/voice-cue/{plan_id}/{slot}")
async def get_slot_voice_cue(
    plan_id: str,
    slot: SlotName,
    auth: Dict[str, Any] = Depends(require_plan_access),
) -> Response:
    """GET audio endpoint for smart clocks, speakers, and cached PWA playback."""
    plan = auth["plan"]
    adherence = db.get_daily_adherence(plan_id, timezone_name=plan.get("timezone", "Asia/Kolkata"))
    state = compute_schedule_state(plan, adherence)
    cue_text = state["slots"][slot]["voice_cue_text"]
    try:
        audio_bytes, tts_provider, media_type = await synthesize_voice_audio(cue_text, plan.get("language", "en"))
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600", "X-TTS-Provider": tts_provider},
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"TTS unavailable: {str(e)}")


async def _execute_assistant_intent(
    plan_id: str,
    intent: str,
    slot: Optional[SlotName] = None,
    device_type: DeviceType = "voice_assistant",
    snooze_minutes: int = 15,
) -> Dict[str, Any]:
    plan = _require_plan(plan_id)
    tz_name = plan.get("timezone", "Asia/Kolkata")
    adherence = db.get_daily_adherence(plan_id, timezone_name=tz_name)
    state = compute_schedule_state(plan, adherence)
    target_slot = slot or state["active_slot"] or "morning"

    if intent in ("mark_taken", "snooze"):
        status = "taken" if intent == "mark_taken" else "snoozed"
        event = db.record_dose_event(
            plan_id=plan_id,
            slot=target_slot,
            status=status,
            device_type=device_type,
            snooze_minutes=snooze_minutes,
            timezone_name=tz_name,
        )
        adherence = db.get_daily_adherence(plan_id, timezone_name=tz_name)
        bundle = _build_plan_bundle(plan)
        await broker.publish(
            f"plan:{plan_id}",
            "dose_logged",
            {"event": event, "adherence": bundle["adherence"], "schedule_state": bundle["schedule_state"]},
        )

    return build_assistant_reply(
        plan=plan,
        adherence=adherence,
        intent=intent,
        requested_slot=target_slot,
    )


@app.post("/api/assistant/intent")
async def assistant_intent(
    req: AssistantIntentRequest,
    request: Request,
    x_patient_token: Optional[str] = Header(default=None),
    x_caregiver_pin: Optional[str] = Header(default=None),
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
    pin: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Unified webhook for Alexa, Google Assistant, Siri Shortcuts, and smart speakers."""
    _require_plan(req.plan_id)
    _authorize_patient_resource(
        "plan",
        req.plan_id,
        request=request,
        x_patient_token=x_patient_token,
        token=token,
        x_caregiver_pin=x_caregiver_pin,
        pin=pin,
        x_pharmacist_token=x_pharmacist_token,
        authorization=authorization,
    )
    return await _execute_assistant_intent(
        plan_id=req.plan_id,
        intent=req.intent,
        slot=req.slot,
        device_type=req.device_type,
        snooze_minutes=req.snooze_minutes,
    )


@app.post("/api/assistant/voice-intent")
async def assistant_voice_intent(
    request: Request,
    audio: UploadFile = File(...),
    plan_id: str = Form(...),
    device_type: DeviceType = Form(default="voice_assistant"),
    snooze_minutes: int = Form(default=15),
    language: Optional[str] = Form(default=None),
    x_patient_token: Optional[str] = Header(default=None),
    x_caregiver_pin: Optional[str] = Header(default=None),
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
    pin: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Transcribe patient spoken query with gpt-4o-mini-transcribe and execute schedule intent."""
    plan = _require_plan(plan_id)
    _authorize_patient_resource(
        "plan",
        plan_id,
        request=request,
        x_patient_token=x_patient_token,
        token=token,
        x_caregiver_pin=x_caregiver_pin,
        pin=pin,
        x_pharmacist_token=x_pharmacist_token,
        authorization=authorization,
    )
    if not plan.get("cloud_ai_consent", False):
        raise HTTPException(
            status_code=403,
            detail="Cloud voice transcription disabled by patient privacy preference (cloud_ai_consent=false).",
        )
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio clip.")
    try:
        transcript = transcribe_audio_with_openai(
            audio_bytes,
            filename=audio.filename or "query.webm",
            language=language,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Voice transcription unavailable: {exc}")

    detected_intent, detected_slot = parse_voice_intent_from_transcript(transcript)
    reply = await _execute_assistant_intent(
        plan_id=plan_id,
        intent=detected_intent,
        slot=detected_slot,  # type: ignore[arg-type]
        device_type=device_type,
        snooze_minutes=snooze_minutes,
    )
    return {
        **reply,
        "transcript": transcript,
        "detected_intent": detected_intent,
        "detected_slot": detected_slot,
        "transcribe_model": os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe"),
    }


@app.post("/api/voice-cue")
async def voice_cue(req: VoiceRequest) -> Response:
    try:
        audio_bytes, tts_provider, media_type = await synthesize_voice_audio(req.text, req.language)
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"X-TTS-Provider": tts_provider},
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"TTS unavailable: {str(e)}")


frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
