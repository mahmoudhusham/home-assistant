"""Pydantic models shared by the API, the rules engine and the UI."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Source = Literal["yolo", "vlm", "user", "text"]
Reason = Literal[
    "below_threshold", "ambiguous_top2", "vlm_estimate", "color_estimate", "fabric_estimate",
    "no_symbols", "missing_category", "dish_from_photo", "dish_text_unsure", "missing_info",
]
ColorGroup = Literal["white", "light", "dark", "bright"]
Fabric = Literal["cotton", "synthetics", "delicates", "wool", "mixed"]


class Alternative(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)


class Detection(BaseModel):
    """One perceived fact. `needs_confirmation` is decided by the confidence gate, never by the model."""
    id: str
    image_index: int = 0
    category: str  # wash / bleach / dry / iron / professional / modifier / color / fabric / dish / quantity / ingredient
    label: Optional[str] = None  # None = unknown / skipped
    box: Optional[list[float]] = None  # [x1, y1, x2, y2] in original image pixels
    confidence: float = Field(ge=0, le=1)
    alternatives: list[Alternative] = []
    source: Source
    needs_confirmation: bool = False
    reason: Optional[Reason] = None
    skipped: bool = False  # user answered "not sure"


class ImageInfo(BaseModel):
    index: int
    sha1: str
    width: int
    height: int
    annotated_png_b64: Optional[str] = None


class AnalyzeResponse(BaseModel):
    module: Literal["laundry", "oven", "fridge"]
    images: list[ImageInfo] = []
    detections: list[Detection]
    pending_count: int
    notes: list[str] = []
    detector: str = ""  # which perception path ran (yolo / vlm / text / none)
    latency_ms: int = 0


# ---------- laundry ----------
class LaundryItem(BaseModel):
    item_id: str
    name: str = ""
    facts: list[Detection]


class LaundryRecommendRequest(BaseModel):
    confirmed_items: list[LaundryItem]
    washer_id: str = "generic"
    load_kg: float = Field(4.5, gt=0, le=20)
    soil: Literal["light", "normal", "heavy"] = "normal"
    water_hardness: Literal["soft", "medium", "hard"] = "medium"


class LoadSettings(BaseModel):
    load_no: int
    items: list[str]
    color_group: str
    care_class: Literal["normal", "gentle", "hand"]
    fabric: str
    program: str
    temperature_c: int
    spin_rpm: int
    detergent_ml: int
    bleach: Literal["none", "oxygen_only", "any"]
    tumble_dry: str
    duration_min: int
    warnings: list[str] = []
    allowed_programs: list[str] = []
    explanation: str = ""


# ---------- oven ----------
class OvenRecommendRequest(BaseModel):
    confirmed_dish: str
    quantity: float = Field(1, gt=0, le=50)
    oven_id: str = "generic"
    pending: list[Detection] = []  # optional echo of analyze detections, enforced by the gate


class OvenSettings(BaseModel):
    dish: str
    mode: str
    mode_name: str
    heating: str
    temperature_c: int
    rack_level: int
    time_min: int
    preheat: bool
    doneness: str
    safe_internal_c: Optional[int] = None
    rest_min: int = 0
    allowed_modes: list[str] = []


# ---------- fridge ----------
class FridgeRecipesRequest(BaseModel):
    confirmed_ingredients: list[Detection]
    diet: Optional[Literal["vegetarian", "vegan"]] = None


class RecipeSuggestion(BaseModel):
    id: str
    name: str
    uses: list[str]
    missing: list[str]
    time_min: int
    steps: str
    why: str = ""


# ---------- shared ----------
class TraceStep(BaseModel):
    step: str
    detail: str


class RecommendResponse(BaseModel):
    result: dict
    explanation: str
    warnings: list[str] = []
    source: Literal["llm", "rule_fallback"]
    assumptions: list[str] = []
    latency_ms: int = 0
    trace: list[TraceStep] = []


class FeedbackRecord(BaseModel):
    module: str
    image_sha1: Optional[str] = None
    box: Optional[list[float]] = None
    category: str
    model_guess: Optional[str] = None
    model_confidence: Optional[float] = None
    model_source: Optional[str] = None
    user_answer: Optional[str] = None  # None = removed / skipped
    action: Literal["confirm", "pick_other", "remove", "manual", "skip"]
