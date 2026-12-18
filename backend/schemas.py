from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

SlotName = Literal["morning", "afternoon", "evening", "night"]
LanguageCode = Literal["en", "ta", "hi"]
DoseStatus = Literal["pending", "taken", "snoozed", "missed"]
RequestStatus = Literal["uploaded", "ai_parsed", "under_review", "approved", "rejected"]
FrequencyType = Literal["daily", "weekly_days", "prn_sos", "taper"]
WeekdayCode = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DeviceType = Literal[
    "phone",
    "tablet",
    "laptop",
    "watch",
    "smart_clock",
    "voice_assistant",
    "other",
]

DEFAULT_SLOT_TIMES: Dict[str, str] = {
    "morning": "08:00",
    "afternoon": "13:00",
    "evening": "18:00",
    "night": "21:00",
}


def _validate_hhmm(value: str) -> str:
    parts = value.strip().split(":")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError("Time must be in HH:MM 24-hour format.")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("Hour must be 00-23 and minute 00-59.")
    return f"{hour:02d}:{minute:02d}"


class SlotTimes(BaseModel):
    morning: str = "08:00"
    afternoon: str = "13:00"
    evening: str = "18:00"
    night: str = "21:00"

    @field_validator("morning", "afternoon", "evening", "night")
    @classmethod
    def check_hhmm(cls, v: str) -> str:
        return _validate_hhmm(v)


class PharmacistProfile(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    qualification: str = Field(min_length=1, max_length=120)
    license_id: str = Field(min_length=1, max_length=64)
    pharmacy_name: str = Field(default="MedChitra Verified Partner", max_length=120)
    verified_at: Optional[str] = None
    notes: Optional[str] = None


class PharmacistLoginRequest(BaseModel):
    username: str = Field(default="ananya.rao", min_length=2, max_length=64)
    password: Optional[str] = Field(default=None, min_length=1, max_length=128)
    access_key: Optional[str] = Field(default=None, min_length=1, max_length=128)


class PharmacistAccountCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=2, max_length=80)
    qualification: str = Field(min_length=2, max_length=120)
    license_id: str = Field(min_length=6, max_length=32)
    council_registry: str = Field(default="PCI-KA", min_length=2, max_length=24)
    hpr_id: Optional[str] = Field(default=None, max_length=32)
    pharmacy_name: str = Field(default="MedChitra Verified Partner", max_length=120)
    role: Literal["pharmacist", "senior_pharmacist", "admin"] = "pharmacist"


class DosingItem(BaseModel):
    raw_line: str = Field(default="")
    medicine_name: str
    dosage_form: Literal[
        "tablet", "capsule", "syrup", "drops", "injection", "inhaler", "other"
    ] = "tablet"
    pill_color: Literal[
        "white", "yellow", "red", "blue", "green", "orange", "brown", "other"
    ] = "white"
    pill_shape: Literal["round", "oval", "capsule", "other"] = "other"
    morning_count: int = Field(default=0, ge=0)
    afternoon_count: int = Field(default=0, ge=0)
    evening_count: int = Field(default=0, ge=0)
    night_count: int = Field(default=0, ge=0)
    dose_numerator: int = Field(default=1, ge=1, le=12)
    dose_denominator: int = Field(default=1, ge=1, le=4)
    dose_amount_ml: Optional[float] = Field(default=None, gt=0, le=100)
    frequency_type: FrequencyType = "daily"
    weekly_days: List[WeekdayCode] = Field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    food_timing: Literal[
        "before_food", "after_food", "with_food", "any_time", "empty_stomach"
    ] = "any_time"
    duration_days: Optional[int] = None
    blister_thumb_url: Optional[str] = Field(default=None, max_length=250000)
    package_visual_tag: Optional[str] = Field(default=None, max_length=80)
    needs_pharmacist_review: bool = True


class PrescriptionDraftResponse(BaseModel):
    extracted_lines: List[str]
    adaption_prompts: List[str]
    items: List[DosingItem]
    parser_engine_used: str
    cross_verification: Optional[Dict[str, object]] = None


class ApprovedPlanRequest(BaseModel):
    items: List[DosingItem]
    language: LanguageCode = "en"
    slot_times: Optional[SlotTimes] = None
    timezone: str = Field(default="Asia/Kolkata", min_length=2, max_length=64)
    patient_label: Optional[str] = None
    pharmacist: Optional[PharmacistProfile] = None
    pin: Optional[str] = Field(default=None, min_length=4, max_length=12)
    consent_accepted: bool = True
    cloud_ai_consent: bool = False


class SamplePrescriptionRequest(BaseModel):
    language: LanguageCode = "en"
    timezone: str = Field(default="Asia/Kolkata", min_length=2, max_length=64)
    patient_note: Optional[str] = Field(default=None, max_length=200)
    consent_accepted: bool = True
    cloud_ai_consent: bool = False
    pin: Optional[str] = Field(default=None, min_length=4, max_length=12)


class PharmacistApproveRequest(BaseModel):
    items: List[DosingItem]
    language: LanguageCode = "en"
    slot_times: Optional[SlotTimes] = None
    timezone: Optional[str] = Field(default=None, min_length=2, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=300)


class ClinicalVerifyRequest(BaseModel):
    items: List[DosingItem]
    patient_health_profile: Optional[str] = Field(default=None, max_length=500)


class PharmacistRejectRequest(BaseModel):
    reason: str = Field(
        default="Prescription image is unclear. Please upload a sharper photo.",
        min_length=3,
        max_length=300,
    )


class UpdateScheduleRequest(BaseModel):
    slot_times: SlotTimes
    language: Optional[LanguageCode] = None
    timezone: Optional[str] = Field(default=None, min_length=2, max_length=64)


class VoiceRequest(BaseModel):
    text: str
    language: LanguageCode = "en"


class DoseActionRequest(BaseModel):
    slot: SlotName
    status: Literal["taken", "snoozed", "missed"] = "taken"
    device_type: DeviceType = "phone"
    snooze_minutes: int = Field(default=15, ge=1, le=180)
    dose_date: Optional[str] = None


class DevicePairRequest(BaseModel):
    device_name: str = Field(min_length=1, max_length=64)
    device_type: DeviceType = "phone"


class PushSubscribeRequest(BaseModel):
    endpoint: str = Field(min_length=8, max_length=1000)
    p256dh: Optional[str] = None
    auth: Optional[str] = None
    device_type: DeviceType = "phone"
    channel: Literal["webpush", "whatsapp", "ivr"] = "webpush"
    whatsapp_number: Optional[str] = Field(default=None, max_length=24)


class AssistantIntentRequest(BaseModel):
    plan_id: str
    intent: Literal["whats_next", "mark_taken", "snooze", "daily_summary"] = "whats_next"
    slot: Optional[SlotName] = None
    device_type: DeviceType = "voice_assistant"
    snooze_minutes: int = Field(default=15, ge=1, le=180)
