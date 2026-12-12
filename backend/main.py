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
from typing import Any, AsyncIterator, Dict, Optional, Set

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import db
from schemas import (
    DEFAULT_SLOT_TIMES,
    ApprovedPlanRequest,
    AssistantIntentRequest,
    DevicePairRequest,
    DoseActionRequest,
    DosingItem,
    LanguageCode,
    PharmacistApproveRequest,
    PharmacistLoginRequest,
    PharmacistRejectRequest,
    PrescriptionDraftResponse,
    SamplePrescriptionRequest,
    SlotName,
    UpdateScheduleRequest,
    VoiceRequest,
)
from services import (
    append_verified_items_to_dataset,
    build_adaption_prompt,
    build_assistant_reply,
    build_zero_word_payload,
    compute_needs_pharmacist_review,
    compute_schedule_state,
    extract_and_cross_verify,
    get_dataset_dir,
    synthesize_elevenlabs_audio,
)
from validate_and_split import validate_and_split

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
logger = logging.getLogger("medchitra")

PHARMACIST_SESSIONS: Dict[str, Dict[str, Any]] = {}


class ChannelBroker:
    """In-process pub/sub hub for syncing plans, requests, and pharmacist queue over SSE."""

    def __init__(self) -> None:
        self._subscribers: Dict[str, Set[asyncio.Queue]] = defaultdict(set)

    def subscribe(self, channel: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._subscribers[channel].add(q)
        return q

    def unsubscribe(self, channel: str, q: asyncio.Queue) -> None:
        subs = self._subscribers.get(channel)
        if subs and q in subs:
            subs.remove(q)
            if not subs:
                self._subscribers.pop(channel, None)

    async def publish(self, channel: str, event_type: str, payload: Dict[str, Any]) -> None:
        subs = list(self._subscribers.get(channel, ()))
        if not subs:
            return
        message = {"type": event_type, "channel": channel, **payload}
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(message)


broker = ChannelBroker()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    db.init_db()
    yield


app = FastAPI(title="MedChitra Two-Front API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _pharmacist_access_key() -> str:
    return os.getenv("PHARMACIST_ACCESS_KEY", "medchitra-pharm-2026")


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


def require_pharmacist(
    x_pharmacist_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    tok = _extract_token(x_pharmacist_token, authorization, token)
    if not tok or tok not in PHARMACIST_SESSIONS:
        raise HTTPException(
            status_code=401,
            detail="Pharmacist authentication required. Please log in on the Pharmacist Verification Portal.",
        )
    return PHARMACIST_SESSIONS[tok]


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
    adherence = db.get_daily_adherence(plan["plan_id"])
    schedule_state = compute_schedule_state(plan, adherence)
    devices = db.list_devices(plan["plan_id"])
    zero_word_plan = build_zero_word_payload(
        plan_id=plan["plan_id"],
        items=plan["items"],
        adherence=adherence,
    )
    return {
        **plan,
        "adherence": adherence,
        "schedule_state": schedule_state,
        "zero_word_plan": zero_word_plan,
        "devices": devices,
    }


def _customer_request_payload(req: Dict[str, Any]) -> Dict[str, Any]:
    payload = db.serialize_customer_request(req)
    if req["status"] == "approved" and req.get("plan_id"):
        plan = db.get_plan(req["plan_id"])
        if plan:
            payload["plan"] = _build_plan_bundle(plan)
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
def health() -> Dict[str, Any]:
    db.init_db()
    return {
        "status": "ok",
        "storage": "sqlite",
        "gemini_ready": bool(os.getenv("GEMINI_API_KEY")),
        "adaption_ready": bool(os.getenv("ADAPTION_MODEL_ID")),
        "elevenlabs_ready": bool(os.getenv("ELEVENLABS_API_KEY")),
    }


# ---------------------------------------------------------------------------
# FRONT 1: CUSTOMER / PATIENT PRESCRIPTION SUBMISSION & LIVE TRACKER
# ---------------------------------------------------------------------------

@app.post("/api/requests/upload")
async def upload_prescription_request(
    file: UploadFile = File(...),
    language: LanguageCode = Form(default="en"),
    patient_note: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Customer uploads a prescription; AI pre-parses if configured and queues for pharmacist."""
    db.init_db()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG prescription image.")
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    b64_img = base64.b64encode(img_bytes).decode("ascii")
    image_data_url = f"data:{file.content_type};base64,{b64_img}"

    extracted_lines = []
    draft_items: list = []
    engine = "manual_pharmacist_entry"
    status = "uploaded"
    cross_verification = None

    try:
        extracted_lines, parsed_items, engine, cross_verification = extract_and_cross_verify(
            img_bytes, file.content_type
        )
        draft_items = [item.model_dump() for item in parsed_items]
        status = "ai_parsed"
    except Exception as exc:
        # Still enqueue the uploaded photo cleanly so a pharmacist can manually enter & verify
        logger.warning("OCR extraction failed on upload: %s", exc)
        status = "uploaded"
        engine = "manual_pharmacist_entry"
        cross_verification = {
            "mode": "manual_pharmacist_entry",
            "overall_status": "ocr_error",
            "error": str(exc),
            "matched_count": 0,
            "mismatch_count": 0,
            "items": [],
        }

    request_id = str(uuid.uuid4())[:8]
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
    )
    await broker.publish("pharmacist:queue", "queue_updated", {"request": req})
    return _customer_request_payload(req)


@app.post("/api/requests/sample")
async def submit_sample_prescription_request(req_body: SamplePrescriptionRequest) -> Dict[str, Any]:
    """Submits a demo prescription into the live pharmacist verification queue."""
    db.init_db()
    sample_lines = [
        "Tab Dolo 650mg 1-0-1-0 PC x 5 days",
        "Cap Pan-D 1-0-0-0 AC x 7 days",
        "Syp Zincovit 0-1-0-0 PC x 10 days",
        "Tab Cetirizine 10mg 0-0-0-1 x 5 days",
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
            food_timing="any_time",
            duration_days=5,
        ),
    ]
    sample_items = [
        {**item.model_dump(), "needs_pharmacist_review": compute_needs_pharmacist_review(item)}
        for item in raw_sample_items
    ]
    request_id = str(uuid.uuid4())[:8]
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
    )
    await broker.publish("pharmacist:queue", "queue_updated", {"request": req})
    return _customer_request_payload(req)


@app.get("/api/requests/{request_id}")
def get_customer_request_status(request_id: str) -> Dict[str, Any]:
    req = _require_request(request_id)
    return _customer_request_payload(req)


@app.get("/api/requests/{request_id}/events")
async def stream_customer_request_events(request_id: str) -> StreamingResponse:
    req = _require_request(request_id)
    return await _stream_sse(
        f"request:{request_id}",
        {"type": "connected", "request": _customer_request_payload(req)},
    )


# ---------------------------------------------------------------------------
# FRONT 2: PHARMACIST & APP-DEV VERIFICATION PORTAL (AUTH PROTECTED)
# ---------------------------------------------------------------------------

@app.post("/api/pharmacist/login")
def pharmacist_login(body: PharmacistLoginRequest) -> Dict[str, Any]:
    expected = _pharmacist_access_key()
    if not hmac.compare_digest(body.access_key, expected):
        raise HTTPException(status_code=401, detail="Invalid pharmacist access key.")
    token = secrets.token_urlsafe(24)
    profile = {
        "name": body.name.strip(),
        "qualification": body.qualification.strip(),
        "license_id": body.license_id.strip(),
        "pharmacy_name": body.pharmacy_name.strip(),
    }
    PHARMACIST_SESSIONS[token] = profile
    return {"token": token, "pharmacist": profile}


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
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    _require_request(request_id)
    updated = db.claim_prescription_request(request_id, pharmacist)
    assert updated is not None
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


@app.post("/api/pharmacist/requests/{request_id}/approve")
async def approve_request(
    request_id: str,
    body: PharmacistApproveRequest,
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    existing = _require_request(request_id)
    plan_id = existing.get("plan_id") or str(uuid.uuid4())[:8]
    slot_times = body.slot_times.model_dump() if body.slot_times else dict(DEFAULT_SLOT_TIMES)
    pharm_with_notes = {**pharmacist, "notes": body.notes}
    verified_items = [{**item.model_dump(), "needs_pharmacist_review": False} for item in body.items]

    updated = db.approve_prescription_request(
        request_id=request_id,
        items=verified_items,
        language=body.language,
        slot_times=slot_times,
        pharmacist=pharm_with_notes,
        plan_id=plan_id,
    )
    assert updated is not None
    # Log pharmacist-verified items (with raw_line OCR text) into medchitra_real.jsonl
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
    return {"request": updated, "plan": customer_payload.get("plan")}


@app.post("/api/pharmacist/requests/{request_id}/reject")
async def reject_request(
    request_id: str,
    body: PharmacistRejectRequest,
    pharmacist: Dict[str, Any] = Depends(require_pharmacist),
) -> Dict[str, Any]:
    _require_request(request_id)
    updated = db.reject_prescription_request(request_id, pharmacist, body.reason)
    assert updated is not None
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


# ---------------------------------------------------------------------------
# PATIENT PLAN, CROSS-DEVICE SYNC, SMART CLOCK, WATCH & VOICE ASSISTANT APIs
# ---------------------------------------------------------------------------

@app.post("/api/scan-prescription", response_model=PrescriptionDraftResponse)
async def scan_prescription(
    file: UploadFile = File(...),
    _: Dict[str, Any] = Depends(require_pharmacist),
) -> PrescriptionDraftResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG prescription image.")
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        lines, items, engine, cross_verification = extract_and_cross_verify(
            img_bytes, file.content_type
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
async def approve_plan(req: ApprovedPlanRequest) -> Dict[str, Any]:
    db.init_db()
    plan_id = str(uuid.uuid4())[:8]
    slot_times = req.slot_times.model_dump() if req.slot_times else dict(DEFAULT_SLOT_TIMES)
    pharm_dict = req.pharmacist.model_dump() if req.pharmacist else None
    plan = db.save_plan(
        plan_id=plan_id,
        language=req.language,
        items=[item.model_dump() for item in req.items],
        slot_times=slot_times,
        patient_label=req.patient_label,
        pharmacist=pharm_dict,
    )
    bundle = _build_plan_bundle(plan)
    await broker.publish(f"plan:{plan_id}", "plan_updated", {"plan": bundle})
    return bundle


@app.get("/api/patient-plan/{plan_id}")
def get_patient_plan(plan_id: str) -> Dict[str, Any]:
    plan = _require_plan(plan_id)
    return _build_plan_bundle(plan)


@app.patch("/api/patient-plan/{plan_id}/schedule")
async def update_schedule(plan_id: str, req: UpdateScheduleRequest) -> Dict[str, Any]:
    _require_plan(plan_id)
    updated = db.update_plan_schedule(
        plan_id=plan_id,
        slot_times=req.slot_times.model_dump(),
        language=req.language,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Plan not found.")
    bundle = _build_plan_bundle(updated)
    await broker.publish(f"plan:{plan_id}", "plan_updated", {"plan": bundle})
    return bundle


@app.post("/api/patient-plan/{plan_id}/dose")
async def log_dose_action(plan_id: str, req: DoseActionRequest) -> Dict[str, Any]:
    plan = _require_plan(plan_id)
    event = db.record_dose_event(
        plan_id=plan_id,
        slot=req.slot,
        status=req.status,
        device_type=req.device_type,
        snooze_minutes=req.snooze_minutes,
        dose_date=req.dose_date,
    )
    bundle = _build_plan_bundle(plan)
    await broker.publish(
        f"plan:{plan_id}",
        "dose_logged",
        {"event": event, "adherence": bundle["adherence"], "schedule_state": bundle["schedule_state"]},
    )
    return {"event": event, **bundle}


@app.get("/api/patient-plan/{plan_id}/events")
async def stream_plan_events(plan_id: str) -> StreamingResponse:
    _require_plan(plan_id)
    return await _stream_sse(f"plan:{plan_id}", {"type": "connected", "plan_id": plan_id})


@app.post("/api/device/pair/{plan_id}")
async def pair_device(plan_id: str, req: DevicePairRequest) -> Dict[str, Any]:
    _require_plan(plan_id)
    device = db.pair_device(plan_id, req.device_name, req.device_type)
    devices = db.list_devices(plan_id)
    await broker.publish(f"plan:{plan_id}", "device_paired", {"device": device, "devices": devices})
    return {"device": device, "devices": devices}


@app.get("/api/patient-plan/{plan_id}/devices")
def get_paired_devices(plan_id: str) -> Dict[str, Any]:
    _require_plan(plan_id)
    return {"plan_id": plan_id, "devices": db.list_devices(plan_id)}


@app.get("/api/device/next-dose/{plan_id}")
def get_device_next_dose(
    plan_id: str,
    slot: Optional[SlotName] = Query(default=None),
) -> Dict[str, Any]:
    """Lightweight payload for smart alarm clocks, watches, and IoT displays."""
    plan = _require_plan(plan_id)
    adherence = db.get_daily_adherence(plan_id)
    state = compute_schedule_state(plan, adherence)
    target_slot = slot or state["active_slot"] or "morning"
    slot_data = state["slots"][target_slot]
    return {
        "plan_id": plan_id,
        "language": plan["language"],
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
        "voice_cue_url": f"/api/device/voice-cue/{plan_id}/{target_slot}",
    }


@app.get("/api/device/zero-word/{plan_id}")
def get_device_zero_word_plan(plan_id: str) -> Dict[str, Any]:
    """Strict zero-word icon/audio payload (no medicine names, counts, or readable text)."""
    plan = _require_plan(plan_id)
    adherence = db.get_daily_adherence(plan_id)
    return build_zero_word_payload(plan_id=plan_id, items=plan["items"], adherence=adherence)


@app.get("/api/device/voice-cue/{plan_id}/{slot}")
async def get_slot_voice_cue(plan_id: str, slot: SlotName) -> Response:
    """GET audio endpoint for smart clocks, speakers, and cached PWA playback."""
    plan = _require_plan(plan_id)
    adherence = db.get_daily_adherence(plan_id)
    state = compute_schedule_state(plan, adherence)
    cue_text = state["slots"][slot]["voice_cue_text"]
    try:
        audio_bytes = await synthesize_elevenlabs_audio(cue_text)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ElevenLabs unavailable: {str(e)}")


@app.post("/api/assistant/intent")
async def assistant_intent(req: AssistantIntentRequest) -> Dict[str, Any]:
    """Unified webhook for Alexa, Google Assistant, Siri Shortcuts, and smart speakers."""
    plan = _require_plan(req.plan_id)
    adherence = db.get_daily_adherence(req.plan_id)
    state = compute_schedule_state(plan, adherence)
    target_slot = req.slot or state["active_slot"] or "morning"

    if req.intent in ("mark_taken", "snooze"):
        status = "taken" if req.intent == "mark_taken" else "snoozed"
        event = db.record_dose_event(
            plan_id=req.plan_id,
            slot=target_slot,
            status=status,
            device_type=req.device_type,
            snooze_minutes=req.snooze_minutes,
        )
        adherence = db.get_daily_adherence(req.plan_id)
        bundle = _build_plan_bundle(plan)
        await broker.publish(
            f"plan:{req.plan_id}",
            "dose_logged",
            {"event": event, "adherence": bundle["adherence"], "schedule_state": bundle["schedule_state"]},
        )

    return build_assistant_reply(
        plan=plan,
        adherence=adherence,
        intent=req.intent,
        requested_slot=target_slot,
    )


@app.post("/api/voice-cue")
async def voice_cue(req: VoiceRequest) -> Response:
    try:
        audio_bytes = await synthesize_elevenlabs_audio(req.text)
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ElevenLabs unavailable: {str(e)}")


frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
