from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

SlotName = Literal["morning", "afternoon", "evening", "night"]
LanguageCode = Literal["en", "ta", "hi"]
DoseStatus = Literal["pending", "taken", "snoozed", "missed"]
RequestStatus = Literal["uploaded", "ai_parsed", "under_review", "approved", "rejected"]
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
    access_key: str = Field(min_length=1)
    name: str = Field(default="Dr. Ananya Rao", min_length=1, max_length=80)
    qualification: str = Field(default="B.Pharm, M.Pharm (Clinical)", min_length=1, max_length=120)
    license_id: str = Field(default="RPH-IN-48291", min_length=1, max_length=64)
    pharmacy_name: str = Field(default="MedChitra Central Verification", max_length=120)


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
    food_timing: Literal[
        "before_food", "after_food", "with_food", "any_time", "empty_stomach"
    ] = "any_time"
    duration_days: Optional[int] = None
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
    patient_label: Optional[str] = None
    pharmacist: Optional[PharmacistProfile] = None


class SamplePrescriptionRequest(BaseModel):
    language: LanguageCode = "en"
    patient_note: Optional[str] = Field(default=None, max_length=200)


class PharmacistApproveRequest(BaseModel):
    items: List[DosingItem]
    language: LanguageCode = "en"
    slot_times: Optional[SlotTimes] = None
    notes: Optional[str] = Field(default=None, max_length=300)


class PharmacistRejectRequest(BaseModel):
    reason: str = Field(default="Prescription image is unclear. Please upload a sharper photo.", min_length=3, max_length=300)


class UpdateScheduleRequest(BaseModel):
    slot_times: SlotTimes
    language: Optional[LanguageCode] = None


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


class AssistantIntentRequest(BaseModel):
    plan_id: str
    intent: Literal["whats_next", "mark_taken", "snooze", "daily_summary"] = "whats_next"
    slot: Optional[SlotName] = None
    device_type: DeviceType = "voice_assistant"
    snooze_minutes: int = Field(default=15, ge=1, le=180)
