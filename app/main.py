"""FastAPI backend. Interactive docs at /docs."""
from __future__ import annotations

import logging
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import services
from .knowledge import dishes, fridge_classes, list_profiles, save_custom_profile, taxonomy
from .llm.client import client
from .schemas import (AnalyzeResponse, FeedbackRecord, FridgeRecipesRequest, LaundryRecommendRequest,
                      OvenRecommendRequest, RecommendResponse)
from .vision.detector import get_detector

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Appliance Copilot", version="1.0",
              description="Photo → confirmed facts → rules → LLM choice → validator → settings card")

MAX_BYTES = 15 * 1024 * 1024


async def _read(files: list[UploadFile] | None) -> list[bytes]:
    out = []
    for f in files or []:
        data = await f.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than 15 MB")
        if data:
            out.append(data)
    return out


@app.get("/health")
def health():
    return {"status": "ok",
            "llm": {"model": client().cfg["model"], "available": client().available()},
            "models": {"care_labels": get_detector("care") is not None, "fridge": get_detector("fridge") is not None}}


@app.get("/appliances")
def appliances(type: Literal["washer", "oven"] = Query(...)):
    return list_profiles(type)


class WasherProgram(BaseModel):
    name: str
    max_temp_c: int = Field(ge=20, le=95)
    max_spin_rpm: int = Field(ge=0, le=2000)
    suitable_for: list[Literal["cotton", "synthetics", "delicates", "wool", "mixed"]]
    duration_min: int = Field(gt=0)
    special: bool = False  # niche program (quick, bedding...) - rule fallback avoids it


class OvenMode(BaseModel):
    id: Literal["conventional", "bottom_only", "grill", "fan", "fan_grill", "fan_bottom"]
    name: str
    heating: str
    min_temp_c: int = Field(ge=30, le=300)
    max_temp_c: int = Field(ge=50, le=300)
    fan: bool


class CustomProfile(BaseModel):
    id: str
    type: Literal["washer", "oven"]
    brand: str
    model: str
    capacity_kg: Optional[float] = None
    max_spin_rpm: Optional[int] = None
    programs: Optional[list[WasherProgram]] = None
    rack_levels: Optional[int] = None
    fan_offset_c: Optional[int] = 20
    modes: Optional[list[OvenMode]] = None


@app.post("/appliances")
def add_appliance(p: CustomProfile):
    if p.type == "washer" and not p.programs:
        raise HTTPException(422, "a washer profile needs at least one program")
    if p.type == "oven" and not p.modes:
        raise HTTPException(422, "an oven profile needs at least one mode")
    return save_custom_profile(p.model_dump(exclude_none=True))


@app.get("/meta")
def meta():
    """Option lists for the UI (taxonomy, dishes, ingredients)."""
    return {"taxonomy": taxonomy(), "dishes": {k: {"name": v["name"], "unit": v["unit"],
                                                   "base_quantity": v["base_quantity"]} for k, v in dishes().items()},
            "ingredients": fridge_classes()}


@app.post("/laundry/analyze", response_model=AnalyzeResponse)
async def laundry_analyze(images: list[UploadFile] = File(...),
                          garment_images: list[UploadFile] | None = File(None),
                          garment_index: Optional[str] = Form(None)):
    """`images` = care-label photos (one per garment). Optional `garment_images` with `garment_index`
    (comma-separated label indexes they belong to) let the VLM suggest colour and fabric."""
    labels = await _read(images)
    if not labels:
        raise HTTPException(422, "upload at least one care-label photo")
    g = await _read(garment_images)
    garments: list[bytes | None] = [None] * len(labels)
    idx = [int(x) for x in garment_index.split(",") if x.strip()] if garment_index else list(range(len(g)))
    for j, data in zip(idx, g):
        if 0 <= j < len(labels):
            garments[j] = data
    return services.analyze_laundry(labels, garments)


@app.post("/laundry/recommend", response_model=RecommendResponse)
def laundry_recommend(req: LaundryRecommendRequest):
    return _guard(services.recommend_laundry, req)


@app.post("/oven/analyze", response_model=AnalyzeResponse)
async def oven_analyze(image: UploadFile | None = File(None), dish_text: Optional[str] = Form(None)):
    imgs = await _read([image] if image else None)
    return services.analyze_oven(imgs[0] if imgs else None, dish_text)


@app.post("/oven/recommend", response_model=RecommendResponse)
def oven_recommend(req: OvenRecommendRequest):
    return _guard(services.recommend_oven, req)


@app.post("/fridge/analyze", response_model=AnalyzeResponse)
async def fridge_analyze(images: list[UploadFile] = File(...)):
    imgs = await _read(images)
    if not imgs:
        raise HTTPException(422, "upload at least one photo")
    return services.analyze_fridge(imgs)


@app.post("/fridge/recipes", response_model=RecommendResponse)
def fridge_recipes(req: FridgeRecipesRequest):
    return _guard(services.recipes, req)


@app.post("/feedback")
def feedback(rec: FeedbackRecord):
    services.log_feedback(rec)
    return {"logged": True}


def _guard(fn, req):
    try:
        return fn(req)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(422, str(e))
