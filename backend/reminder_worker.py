"""Autonomous Omnichannel Adherence Worker (Web Push VAPID + WhatsApp Voice Notes + Regional IVR)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

import db
import infra_adapters
from schedule_engine import SLOT_ORDER, compute_schedule_state
from tts_router import synthesize_voice_audio

logger = logging.getLogger("medchitra.reminders")


def _recipient_hash(sub: Dict[str, Any], channel: str) -> str:
    raw = (sub.get("whatsapp_number") or sub.get("endpoint") or channel).strip()
    return hashlib.sha256(f"{channel}:{raw}".encode("utf-8")).hexdigest()[:24]


async def _send_webpush_notification(sub: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    vapid_priv = (os.getenv("VAPID_PRIVATE_KEY") or "").strip()
    vapid_sub = (os.getenv("VAPID_SUBJECT") or "mailto:care@medchitra.local").strip()
    endpoint = sub.get("endpoint") or ""
    if not vapid_priv or not endpoint.startswith("https://"):
        return {"status": "simulated", "provider_msg_id": "local-webpush-sim"}

    try:
        from pywebpush import WebPushException, webpush  # type: ignore

        resp = webpush(
            subscription_info={
                "endpoint": endpoint,
                "keys": {"p256dh": sub.get("p256dh") or "", "auth": sub.get("auth") or ""},
            },
            data=json.dumps(payload),
            vapid_private_key=vapid_priv,
            vapid_claims={"sub": vapid_sub},
            ttl=900,
        )
        return {"status": "sent", "provider_msg_id": f"webpush:{getattr(resp, 'status_code', 201)}"}
    except ImportError:
        return {"status": "simulated", "provider_msg_id": "pywebpush-not-installed"}
    except Exception as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in (404, 410):
            db.deactivate_push_subscription(sub["plan_id"], endpoint)
        return {"status": "failed", "error": str(exc)[:240]}


async def _send_whatsapp_voice_reminder(
    plan: Dict[str, Any],
    slot: str,
    cue_text: str,
    sub: Dict[str, Any],
) -> Dict[str, Any]:
    wa_num = (sub.get("whatsapp_number") or "").strip()
    if not wa_num:
        return {"status": "skipped", "error": "no whatsapp_number"}

    # Always prepare the local MMS-TTS / edge-tts patient voice audio
    audio_bytes, provider, media_type = await synthesize_voice_audio(cue_text, plan.get("language", "en"))

    meta_token = (os.getenv("WHATSAPP_CLOUD_TOKEN") or "").strip()
    phone_id = (os.getenv("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    if not meta_token or not phone_id:
        return {
            "status": "simulated",
            "provider_msg_id": f"local-wa-audio:{provider}:{len(audio_bytes)}b",
        }

    ext = "wav" if "wav" in media_type else "mp3"
    async with httpx.AsyncClient(timeout=15.0) as client:
        media_resp = await client.post(
            f"https://graph.facebook.com/v20.0/{phone_id}/media",
            headers={"Authorization": f"Bearer {meta_token}"},
            data={"messaging_product": "whatsapp"},
            files={"file": (f"medchitra_{slot}.{ext}", audio_bytes, media_type)},
        )
        if media_resp.status_code >= 400:
            return {"status": "failed", "error": f"WA media upload {media_resp.status_code}: {media_resp.text[:160]}"}
        media_id = media_resp.json().get("id")
        msg_resp = await client.post(
            f"https://graph.facebook.com/v20.0/{phone_id}/messages",
            headers={"Authorization": f"Bearer {meta_token}", "Content-Type": "application/json"},
            json={
                "messaging_product": "whatsapp",
                "to": wa_num,
                "type": "audio",
                "audio": {"id": media_id},
            },
        )
        if msg_resp.status_code >= 400:
            return {"status": "failed", "error": f"WA send {msg_resp.status_code}: {msg_resp.text[:160]}"}
        msg_id = ((msg_resp.json().get("messages") or [{}])[0]).get("id", "wa-sent")
        return {"status": "sent", "provider_msg_id": msg_id}


async def _trigger_ivr_call(
    plan: Dict[str, Any],
    slot: str,
    cue_text: str,
    sub: Dict[str, Any],
) -> Dict[str, Any]:
    phone = (sub.get("whatsapp_number") or "").strip()
    if not phone:
        return {"status": "skipped", "error": "no phone for IVR"}

    twilio_sid = (os.getenv("TWILIO_ACCOUNT_SID") or "").strip()
    twilio_tok = (os.getenv("TWILIO_AUTH_TOKEN") or "").strip()
    twilio_from = (os.getenv("TWILIO_FROM_NUMBER") or "").strip()
    public_base = (os.getenv("MEDCHITRA_PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if not (twilio_sid and twilio_tok and twilio_from and public_base):
        return {"status": "simulated", "provider_msg_id": f"local-ivr-sim:{slot}"}

    webhook_url = f"{public_base}/api/webhooks/ivr/dtmf?plan_id={plan['plan_id']}&slot={slot}"
    twiml = (
        f'<Response><Gather numDigits="1" action="{webhook_url}" method="POST">'
        f"<Say>{cue_text}. Press 1 after taking your medicine, or press 2 to snooze 15 minutes.</Say>"
        "</Gather></Response>"
    )
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{twilio_sid}/Calls.json",
            auth=(twilio_sid, twilio_tok),
            data={"To": phone, "From": twilio_from, "Twiml": twiml},
        )
        if resp.status_code >= 400:
            return {"status": "failed", "error": f"Twilio {resp.status_code}: {resp.text[:160]}"}
        return {"status": "sent", "provider_msg_id": resp.json().get("sid", "twilio-call")}


async def run_reminder_dispatch_cycle(
    now: Optional[datetime] = None,
    plan_id_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Single idempotent pass over active subscribed plans; never dispatches the same slot+channel twice."""
    lock_key = "medchitra:reminder:tick"
    if not infra_adapters.acquire_scheduler_lock(lock_key, ttl_seconds=50):
        return {"skipped": True, "reason": "lock_held_by_another_worker", "dispatched": []}

    try:
        db.init_db()
        plans = db.list_subscribed_plans(plan_id=plan_id_filter)
        dispatched: List[Dict[str, Any]] = []
        skipped_duplicates = 0

        for plan in plans:
            pid = plan["plan_id"]
            tz_name = plan.get("timezone", "Asia/Kolkata")
            target_date_str = now.strftime("%Y-%m-%d") if now is not None else None
            adherence = db.get_daily_adherence(pid, dose_date=target_date_str, timezone_name=tz_name)
            state = compute_schedule_state(plan, adherence, now=now)
            dose_date = state["dose_date"]
            due_slots = [s for s in SLOT_ORDER if state["slots"][s]["is_due"]]
            if not due_slots:
                continue

            subs = db.list_push_subscriptions(pid, active_only=True)
            for slot in due_slots:
                slot_info = state["slots"][slot]
                cue_text = slot_info["voice_cue_text"]
                for sub in subs:
                    channel = (sub.get("channel") or ("whatsapp" if sub.get("whatsapp_number") else "webpush")).lower()
                    if channel not in ("webpush", "whatsapp", "ivr"):
                        channel = "webpush"
                    r_hash = _recipient_hash(sub, channel)
                    claimed = db.try_claim_reminder_dispatch(
                        plan_id=pid,
                        dose_date=dose_date,
                        slot=slot,
                        channel=channel,
                        recipient_hash=r_hash,
                    )
                    if not claimed:
                        skipped_duplicates += 1
                        continue

                    if channel == "whatsapp":
                        outcome = await _send_whatsapp_voice_reminder(plan, slot, cue_text, sub)
                    elif channel == "ivr":
                        outcome = await _trigger_ivr_call(plan, slot, cue_text, sub)
                    else:
                        outcome = await _send_webpush_notification(
                            sub,
                            {
                                "plan_id": pid,
                                "slot": slot,
                                "title": f"MedChitra · {slot.capitalize()}",
                                "body": cue_text,
                                "voice_cue_url": f"/api/device/voice-cue/{pid}/{slot}",
                            },
                        )

                    db.update_reminder_dispatch_status(
                        plan_id=pid,
                        dose_date=dose_date,
                        slot=slot,
                        channel=channel,
                        recipient_hash=r_hash,
                        status=outcome.get("status", "sent"),
                        provider_msg_id=outcome.get("provider_msg_id"),
                        last_error=outcome.get("error"),
                    )
                    dispatched.append(
                        {
                            "plan_id": pid,
                            "dose_date": dose_date,
                            "slot": slot,
                            "channel": channel,
                            "status": outcome.get("status"),
                            "provider_msg_id": outcome.get("provider_msg_id"),
                        }
                    )

        return {
            "skipped": False,
            "plans_scanned": len(plans),
            "dispatched_count": len(dispatched),
            "skipped_duplicates": skipped_duplicates,
            "dispatched": dispatched,
        }
    finally:
        infra_adapters.release_scheduler_lock(lock_key)
