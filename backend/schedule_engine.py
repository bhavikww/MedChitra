"""Timezone-aware schedule engine, zero-word visual tokens (half-pill/mL/weekly), .ics export & reminder dispatcher."""

from datetime import date, datetime, timedelta
from html import escape as _html_escape
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from schemas import DEFAULT_SLOT_TIMES

SLOT_ORDER = ("morning", "afternoon", "evening", "night")
SLOT_FIELD_MAP = {
    "morning": "morning_count",
    "afternoon": "afternoon_count",
    "evening": "evening_count",
    "night": "night_count",
}
WEEKDAY_MAP = {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}


def get_local_now(timezone_name: Optional[str] = None, now: Optional[datetime] = None) -> datetime:
    """Return timezone-aware local datetime for the patient's plan timezone."""
    if now is not None:
        return now
    tz_name = (timezone_name or "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        return datetime.now(ZoneInfo(tz_name)).replace(tzinfo=None)
    except Exception:
        return datetime.now()


def _is_item_active_today(item: Dict[str, Any], ref_date: date) -> bool:
    """Enforce start_date / end_date course expiry and weekly_days schedules."""
    start_s = item.get("start_date")
    end_s = item.get("end_date")
    if start_s:
        try:
            if ref_date < date.fromisoformat(str(start_s)[:10]):
                return False
        except ValueError:
            pass
    if end_s:
        try:
            if ref_date > date.fromisoformat(str(end_s)[:10]):
                return False
        except ValueError:
            pass

    freq = item.get("frequency_type", "daily")
    if freq == "weekly_days":
        days = [str(d).lower() for d in (item.get("weekly_days") or [])]
        today_code = WEEKDAY_MAP[ref_date.weekday()]
        if days and today_code not in days:
            return False
    return True


def _slot_items(
    items: List[Dict[str, Any]],
    slot: str,
    ref_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    field = SLOT_FIELD_MAP[slot]
    out: List[Dict[str, Any]] = []
    for item in items:
        if ref_date is not None and not _is_item_active_today(item, ref_date):
            continue
        cnt = int(item.get(field, 0) or 0)
        if cnt > 0:
            out.append(
                {
                    "medicine_name": item.get("medicine_name", ""),
                    "dosage_form": item.get("dosage_form", "tablet"),
                    "pill_color": item.get("pill_color", "white"),
                    "pill_shape": item.get("pill_shape", "other"),
                    "count": cnt,
                    "dose_numerator": int(item.get("dose_numerator", 1) or 1),
                    "dose_denominator": int(item.get("dose_denominator", 1) or 1),
                    "dose_amount_ml": item.get("dose_amount_ml"),
                    "frequency_type": item.get("frequency_type", "daily"),
                    "weekly_days": list(item.get("weekly_days") or []),
                    "food_timing": item.get("food_timing", "any_time"),
                    "blister_thumb_url": item.get("blister_thumb_url"),
                    "package_visual_tag": item.get("package_visual_tag"),
                }
            )
    return out


def _format_dose_quantity_phrase(slot_items: List[Dict[str, Any]], language: str) -> str:
    total = sum(int(i.get("count", 0)) for i in slot_items)
    ml_items = [i for i in slot_items if i.get("dose_amount_ml")]
    half_items = [
        i for i in slot_items
        if int(i.get("dose_denominator", 1) or 1) == 2 and int(i.get("dose_numerator", 1) or 1) == 1
    ]
    if len(slot_items) == 1 and ml_items:
        ml = ml_items[0]["dose_amount_ml"]
        ml_str = f"{ml:g}"
        if language == "hi":
            return f"{ml_str} एमएल दवा"
        if language == "ta":
            return f"{ml_str} மில்லி மருந்து"
        return f"{ml_str} ml"
    if len(slot_items) == 1 and half_items and total == 1:
        if language == "hi":
            return "आधी गोली"
        if language == "ta":
            return "அரை மாத்திரை"
        return "half a tablet"
    if language == "hi":
        return f"{total} दवा"
    if language == "ta":
        return f"{total} மருந்து"
    unit = "dose" if total == 1 else "doses"
    return f"{total} {unit}"


def build_slot_cue_text(
    slot: str,
    slot_items: List[Dict[str, Any]],
    language: str = "en",
) -> str:
    total = sum(int(i.get("count", 0)) for i in slot_items)
    if total == 0:
        hi_slot = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[slot]
        ta_slot = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[slot]
        empty_msgs = {
            "en": f"No medicine scheduled for {slot}.",
            "hi": f"{hi_slot} के लिए कोई दवा नहीं है।",
            "ta": f"{ta_slot} நேரம் மருந்து எதுவும் இல்லை.",
        }
        return empty_msgs.get(language, empty_msgs["en"])

    primary_food = slot_items[0].get("food_timing", "any_time")
    qty_phrase = _format_dose_quantity_phrase(slot_items, language)

    if language == "hi":
        slot_label = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[slot]
        food_label = {
            "before_food": "खाने से पहले",
            "after_food": "खाने के बाद",
            "with_food": "खाने के साथ",
            "empty_stomach": "खाली पेट",
            "any_time": "",
        }.get(primary_food, "")
        return f"{slot_label}: {food_label} {qty_phrase} लें।".replace("  ", " ").strip()

    if language == "ta":
        slot_label = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[slot]
        food_label = {
            "before_food": "சாப்பிடுவதற்கு முன்",
            "after_food": "சாப்பிட்ட பிறகு",
            "with_food": "சாப்பாட்டுடன்",
            "empty_stomach": "வெறும் வயிற்றில்",
            "any_time": "",
        }.get(primary_food, "")
        return f"{slot_label}: {food_label} {qty_phrase} எடுத்துக்கொள்ளுங்கள்.".replace("  ", " ").strip()

    food_en = primary_food.replace("_", " ")
    if primary_food == "any_time":
        return f"{slot.capitalize()}: take {qty_phrase}."
    return f"{slot.capitalize()}: take {qty_phrase}, {food_en}."


def _parse_hhmm_today(hhmm: str, ref_now: datetime) -> datetime:
    hour_s, min_s = hhmm.split(":")
    return ref_now.replace(hour=int(hour_s), minute=int(min_s), second=0, microsecond=0)


def compute_schedule_state(
    plan: Dict[str, Any],
    adherence: Dict[str, Dict[str, Any]],
    now: Optional[datetime] = None,
    alarm_window_minutes: int = 90,
) -> Dict[str, Any]:
    tz_name = plan.get("timezone") or "Asia/Kolkata"
    ref_now = get_local_now(tz_name, now=now)
    slot_times = {**DEFAULT_SLOT_TIMES, **(plan.get("slot_times") or {})}
    items = plan.get("items") or []
    language = plan.get("language", "en")

    slots_detail: Dict[str, Dict[str, Any]] = {}
    scheduled_slots: List[str] = []

    for slot in SLOT_ORDER:
        s_items = _slot_items(items, slot, ref_date=ref_now.date())
        total_count = sum(i["count"] for i in s_items)
        if total_count > 0:
            scheduled_slots.append(slot)
        adh = adherence.get(slot, {"status": "pending"})
        alarm_dt = _parse_hhmm_today(slot_times[slot], ref_now)
        snooze_until_str = adh.get("snooze_until")
        snooze_elapsed = True
        if adh.get("status") == "snoozed" and snooze_until_str:
            try:
                snooze_elapsed = ref_now >= datetime.fromisoformat(snooze_until_str)
            except ValueError:
                snooze_elapsed = True

        in_window = alarm_dt <= ref_now < (alarm_dt + timedelta(minutes=alarm_window_minutes))
        is_due = (
            total_count > 0
            and in_window
            and (
                adh.get("status") == "pending"
                or (adh.get("status") == "snoozed" and snooze_elapsed)
            )
        )

        slots_detail[slot] = {
            "slot": slot,
            "alarm_time": slot_times[slot],
            "total_count": total_count,
            "items": s_items,
            "status": adh.get("status", "pending"),
            "device_type": adh.get("device_type"),
            "snooze_until": snooze_until_str,
            "recorded_at": adh.get("recorded_at"),
            "is_due": is_due,
            "voice_cue_text": build_slot_cue_text(slot, s_items, language),
        }

    active_slot = next((s for s in scheduled_slots if slots_detail[s]["is_due"]), None)

    next_slot: Optional[str] = active_slot
    minutes_until_next: Optional[int] = 0 if active_slot else None
    if not next_slot and scheduled_slots:
        upcoming_candidates: List[Tuple[int, str]] = []
        for s in scheduled_slots:
            if slots_detail[s]["status"] == "taken":
                continue
            alarm_dt = _parse_hhmm_today(slot_times[s], ref_now)
            diff_min = int((alarm_dt - ref_now).total_seconds() // 60)
            if diff_min >= 0:
                upcoming_candidates.append((diff_min, s))
        if upcoming_candidates:
            upcoming_candidates.sort()
            minutes_until_next, next_slot = upcoming_candidates[0]
        else:
            first_s = scheduled_slots[0]
            tomorrow_dt = _parse_hhmm_today(slot_times[first_s], ref_now) + timedelta(days=1)
            next_slot = first_s
            minutes_until_next = int((tomorrow_dt - ref_now).total_seconds() // 60)

    if not active_slot:
        active_slot = next_slot or "morning"

    return {
        "timezone": tz_name,
        "server_time": ref_now.isoformat(timespec="seconds"),
        "dose_date": ref_now.strftime("%Y-%m-%d"),
        "active_slot": active_slot,
        "next_slot": next_slot,
        "next_alarm_time": slot_times.get(next_slot, "08:00") if next_slot else None,
        "minutes_until_next": minutes_until_next,
        "is_alarm_ringing": any(slots_detail[s]["is_due"] for s in scheduled_slots),
        "slots": slots_detail,
    }


def build_assistant_reply(
    plan: Dict[str, Any],
    adherence: Dict[str, Dict[str, Any]],
    intent: str,
    requested_slot: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    state = compute_schedule_state(plan, adherence, now=now)
    target_slot = requested_slot or state["active_slot"] or "morning"
    slot_info = state["slots"][target_slot]
    language = plan.get("language", "en")

    if intent == "daily_summary":
        parts = []
        for s in SLOT_ORDER:
            d = state["slots"][s]
            if d["total_count"] > 0:
                parts.append(f"{s}: {d['total_count']} ({d['status']})")
        speech = (
            "Today's MedChitra plan: " + ", ".join(parts)
            if parts
            else "No medicines scheduled in this plan."
        )
        return {
            "speech_text": speech,
            "slot": target_slot,
            "schedule_state": state,
        }

    if intent == "mark_taken":
        hi_slot = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"}[target_slot]
        ta_slot = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை", "night": "இரவு"}[target_slot]
        confirm = {
            "en": f"Marked your {target_slot} medicine as taken.",
            "hi": f"{hi_slot} की दवा दर्ज हो गई है।",
            "ta": f"{ta_slot} மருந்து பதிவு செய்யப்பட்டது.",
        }
        return {
            "speech_text": confirm.get(language, confirm["en"]),
            "slot": target_slot,
            "schedule_state": state,
        }

    if intent == "snooze":
        snooze_msg = {
            "en": f"Snoozed your {target_slot} medicine reminder.",
            "hi": "दवा की याद दिलाने का समय आगे बढ़ा दिया गया है।",
            "ta": "மருந்து நினைவூட்டல் தள்ளிவைக்கப்பட்டது.",
        }
        return {
            "speech_text": snooze_msg.get(language, snooze_msg["en"]),
            "slot": target_slot,
            "schedule_state": state,
        }

    return {
        "speech_text": slot_info["voice_cue_text"],
        "slot": target_slot,
        "items": slot_info["items"],
        "voice_cue_url": f"/api/device/voice-cue/{plan['plan_id']}/{target_slot}",
        "schedule_state": state,
    }


def build_zero_word_payload(
    plan_id: str,
    items: List[Dict[str, Any]],
    adherence: Optional[Dict[str, Dict[str, Any]]] = None,
    ref_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Compile verified items into strict zero-word icon/audio tokens (half-pill, mL, weekly, SOS)."""
    slot_icon_map = {
        "morning": "sunrise",
        "afternoon": "noon_sun",
        "evening": "sunset",
        "night": "moon",
    }
    slots_out: Dict[str, Dict[str, Any]] = {}
    for slot in SLOT_ORDER:
        field = SLOT_FIELD_MAP[slot]
        groups: List[Dict[str, Any]] = []
        for item in items:
            if ref_date is not None and not _is_item_active_today(item, ref_date):
                continue
            cnt = int(item.get(field, 0) or 0)
            if cnt <= 0:
                continue
            pill_color = item.get("pill_color", "white")
            pill_shape = item.get("pill_shape", "other")
            num = int(item.get("dose_numerator", 1) or 1)
            den = int(item.get("dose_denominator", 1) or 1)
            ml = item.get("dose_amount_ml")
            freq = item.get("frequency_type", "daily")
            weekly_days = list(item.get("weekly_days") or [])
            pill_token: Dict[str, Any] = {"color": pill_color, "shape": pill_shape}
            if den > 1 or num != 1:
                pill_token["numerator"] = num
                pill_token["denominator"] = den
            if ml is not None:
                pill_token["ml"] = ml
            group_entry: Dict[str, Any] = {
                "food_icon": item.get("food_timing", "any_time"),
                "form_icon": item.get("dosage_form", "tablet"),
                "dose_numerator": num,
                "dose_denominator": den,
                "dose_amount_ml": ml,
                "frequency_type": freq,
                "weekly_days": weekly_days,
                "pills": [dict(pill_token) for _ in range(cnt)],
            }
            if item.get("blister_thumb_url"):
                group_entry["blister_thumb_url"] = item["blister_thumb_url"]
            if item.get("package_visual_tag"):
                group_entry["package_visual_tag"] = item["package_visual_tag"]
            groups.append(group_entry)
        slot_status = (adherence or {}).get(slot, {}).get("status", "pending")
        slots_out[slot] = {
            "slot_icon": slot_icon_map[slot],
            "bg_image": f"/assets/bg-{slot}.jpg",
            "status": slot_status,
            "voice_cue_url": f"/api/device/voice-cue/{plan_id}/{slot}",
            "groups": groups,
        }
    return {
        "plan_id": plan_id,
        "format": "zero_word_v1",
        "slots": slots_out,
    }


def build_ics_calendar(plan: Dict[str, Any], days_ahead: int = 14) -> str:
    """Generate RFC 5545 .ics calendar reminders for locked-screen phone/watch native OS alarms."""
    plan_id = plan["plan_id"]
    tz_name = plan.get("timezone") or "Asia/Kolkata"
    slot_times = {**DEFAULT_SLOT_TIMES, **(plan.get("slot_times") or {})}
    items = plan.get("items") or []
    language = plan.get("language", "en")
    now_local = get_local_now(tz_name)
    max_dur = max([int(it.get("duration_days") or 7) for it in items] or [7])
    span = max(1, min(days_ahead, max_dur))

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//MedChitra//Medication Schedule//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:MedChitra {plan_id}",
        f"X-WR-TIMEZONE:{tz_name}",
    ]
    for offset in range(span):
        day = now_local.date() + timedelta(days=offset)
        for slot in SLOT_ORDER:
            s_items = _slot_items(items, slot, ref_date=day)
            if not s_items:
                continue
            hhmm = slot_times.get(slot, "08:00")
            hh, mm = [int(x) for x in hhmm.split(":")]
            start_dt = datetime(day.year, day.month, day.day, hh, mm, 0)
            end_dt = start_dt + timedelta(minutes=15)
            cue = build_slot_cue_text(slot, s_items, language)
            uid = f"medchitra-{plan_id}-{day.strftime('%Y%m%d')}-{slot}@medchitra.app"
            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{uid}",
                    f"DTSTAMP:{now_local.strftime('%Y%m%dT%H%M%S')}",
                    f"DTSTART;TZID={tz_name}:{start_dt.strftime('%Y%m%dT%H%M%S')}",
                    f"DTEND;TZID={tz_name}:{end_dt.strftime('%Y%m%dT%H%M%S')}",
                    f"SUMMARY:MedChitra ({slot.capitalize()})",
                    f"DESCRIPTION:{cue}",
                    "BEGIN:VALARM",
                    "TRIGGER:-PT0M",
                    "ACTION:DISPLAY",
                    f"DESCRIPTION:{cue}",
                    "END:VALARM",
                    "END:VEVENT",
                ]
            )
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def build_due_reminders(
    plan: Dict[str, Any],
    adherence: Dict[str, Dict[str, Any]],
    subscriptions: List[Dict[str, Any]],
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compile Web Push + WhatsApp/IVR fallback notification payloads for due slots."""
    state = compute_schedule_state(plan, adherence, now=now)
    due_slots = [s for s in SLOT_ORDER if state["slots"][s]["is_due"]]
    notifications: List[Dict[str, Any]] = []
    for slot in due_slots:
        info = state["slots"][slot]
        for sub in subscriptions:
            notifications.append(
                {
                    "plan_id": plan["plan_id"],
                    "slot": slot,
                    "device_type": sub.get("device_type", "phone"),
                    "endpoint": sub.get("endpoint"),
                    "whatsapp_number": sub.get("whatsapp_number"),
                    "title": f"MedChitra · {slot.capitalize()}",
                    "body": info["voice_cue_text"],
                    "voice_cue_url": f"/api/device/voice-cue/{plan['plan_id']}/{slot}",
                }
            )
    return {
        "plan_id": plan["plan_id"],
        "timezone": state["timezone"],
        "due_slots": due_slots,
        "subscription_count": len(subscriptions),
        "dispatched": notifications,
    }


SLOT_STICKER_COLORS = {
    "morning": ("#F59E0B", "M"),
    "afternoon": ("#0284C7", "A"),
    "evening": ("#7C3AED", "E"),
    "night": ("#1E3A8A", "N"),
}


def build_color_dot_sticker_svg(plan: Dict[str, Any], voice_base_url: str = "") -> str:
    """Render printable pharmacy blister-strip Color-Dot Sticker Sheet SVG (one row per medicine)."""
    items = plan.get("items") or []
    plan_id = str(plan.get("plan_id") or "")
    row_h = 110
    width = 640
    height = max(140, 44 + len(items) * row_h)
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="18" y="26" font-family="Helvetica,Arial,sans-serif" font-size="14" font-weight="700" fill="#0F172A">MedChitra Blister Strip Stickers · Plan {_html_escape(plan_id[:12])}</text>',
    ]
    for idx, it in enumerate(items):
        y = 40 + idx * row_h
        name = _html_escape(str(it.get("medicine_name") or f"Medicine {idx + 1}")[:34])
        tag = _html_escape(str(it.get("package_visual_tag") or it.get("dosage_form") or "strip")[:26])
        num = int(it.get("dose_numerator", 1) or 1)
        den = int(it.get("dose_denominator", 1) or 1)
        ml = it.get("dose_amount_ml")
        qty_label = f"{ml:g}mL" if ml else (f"{num}/{den}" if den > 1 else str(num))
        parts.append(
            f'<rect x="16" y="{y}" width="{width - 32}" height="{row_h - 12}" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="32" y="{y + 30}" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="700" fill="#0F172A">{name}</text>'
        )
        parts.append(
            f'<text x="32" y="{y + 52}" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#475569">Visual cue: {tag} · Food: {_html_escape(str(it.get("food_timing", "any_time")))}</text>'
        )
        dx = 32
        for slot in SLOT_ORDER:
            cnt = int(it.get(SLOT_FIELD_MAP[slot], 0) or 0)
            if cnt <= 0:
                continue
            hex_c, short_c = SLOT_STICKER_COLORS[slot]
            parts.append(f'<circle cx="{dx + 16}" cy="{y + 76}" r="14" fill="{hex_c}"/>')
            parts.append(
                f'<text x="{dx + 16}" y="{y + 81}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">{short_c}</text>'
            )
            parts.append(
                f'<text x="{dx + 36}" y="{y + 80}" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="700" fill="#0F172A">{cnt}x ({_html_escape(qty_label)})</text>'
            )
            dx += 112
        cue_url = _html_escape((voice_base_url or "") + f"/api/device/voice-cue/{plan_id}/morning")
        parts.append(
            f'<rect x="{width - 134}" y="{y + 14}" width="104" height="70" rx="8" fill="#0F172A"/>'
        )
        parts.append(
            f'<text x="{width - 82}" y="{y + 42}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="700" fill="#38BDF8">VOICE CUE</text>'
        )
        parts.append(
            f'<text x="{width - 82}" y="{y + 60}" text-anchor="middle" font-family="Courier,monospace" font-size="10" fill="#E2E8F0">#{_html_escape(plan_id[:8])}</text>'
        )
        parts.append(f'<title>{cue_url}</title>')
    parts.append("</svg>")
    return "\n".join(parts)
