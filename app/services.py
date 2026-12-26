"""Pipeline orchestration: perceive -> gate -> rules -> LLM choice -> validator -> (fallback)."""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from typing import Callable

from . import gate
from . import validator as V
from .config import path, settings
from .knowledge import dishes, fridge_classes, get_profile, symbol_category, taxonomy
from .llm import prompts
from .llm.client import LLMUnavailable, client
from .rules import fridge as fridge_rules
from .rules import laundry as laundry_rules
from .rules import oven as oven_rules
from .schemas import (AnalyzeResponse, Detection, FeedbackRecord, FridgeRecipesRequest, ImageInfo,
                      LaundryRecommendRequest, OvenRecommendRequest, RecommendResponse, TraceStep)
from .vision.detector import get_detector
from .vision.draw import annotate, open_image, sha1

log = logging.getLogger(__name__)
COLORS = ["white", "light", "dark", "bright"]
FABRICS = ["cotton", "synthetics", "delicates", "wool", "mixed"]


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _vlm(user_schema: tuple[str, dict], image: bytes) -> dict | None:
    """Perception call to the VLM. Returns None when it is unavailable or answers garbage."""
    try:
        out = client().chat_json(prompts.SYSTEM_VISION, user_schema[0], user_schema[1], images=[image])
        return None if "_raw" in out else out
    except LLMUnavailable as e:
        log.info("VLM unavailable: %s", e)
        return None


def _image_infos(images: list[bytes], dets: list[Detection]) -> list[ImageInfo]:
    out = []
    for i, data in enumerate(images):
        im = open_image(data)
        out.append(ImageInfo(index=i, sha1=sha1(data), width=im.width, height=im.height,
                             annotated_png_b64=annotate(data, [d for d in dets if d.image_index == i])))
    return out


# =============================== LAUNDRY ===============================
def analyze_laundry(images: list[bytes], garments: list[bytes | None]) -> AnalyzeResponse:
    t0 = time.perf_counter()
    dets: list[Detection] = []
    notes, used = [], set()
    cats = taxonomy()["categories"]
    required = settings()["laundry"]["required_categories"]
    det = get_detector("care")
    for i, data in enumerate(images):
        item = []
        if det:
            used.add("yolo")
            for g in det.detect(data):
                cat = symbol_category(g.candidates[0][0])
                if cat:
                    item.append(gate.from_candidates("laundry", cat, g.candidates, g.box, i, "yolo"))
        missing = [c for c in required if not any(d.category == c for d in item)]
        # VLM call costs ~20-45 s on CPU: always when the detector found nothing, for gaps only if configured
        if not item or (missing and settings()["laundry"].get("vlm_fill_missing", False)):
            out = _vlm(prompts.care_symbols(), data)
            vsyms = {}
            for s in (out or {}).get("symbols", []):
                c = symbol_category(s.get("code", ""))
                if c and c not in vsyms:
                    vsyms[c] = (s["code"], float(s.get("confidence", 0.5)))
            if out is not None:
                used.add("vlm")
            if not item:  # detector missed everything: every VLM symbol is a suggestion to confirm
                for c, (code, conf) in vsyms.items():
                    item.append(gate.vlm_fact(c, code, [x for x in cats[c] if x != code], i, self_conf=conf))
            else:
                for c in missing:
                    if c in vsyms:
                        item.append(gate.vlm_fact(c, vsyms[c][0], cats[c], i, self_conf=vsyms[c][1]))
            if not item:
                item.append(gate.ask_user("label", "no_symbols", i))
                notes.append(f"Label {i + 1}: no care symbols found — retake the photo or enter them manually.")
        for c in required:
            if not any(d.category == c for d in item):
                item.append(gate.ask_user(c, "missing_category", i, cats[c]))
        # colour + fabric: from garment photo (VLM estimate, always confirmed) or asked directly
        g_img = garments[i] if i < len(garments) else None
        est = _vlm(prompts.garment(), g_img) if g_img else None
        if est:
            used.add("vlm")
            conf = float(est.get("confidence", 0.5))
            item.append(gate.vlm_fact("color", est.get("color_group"), COLORS, i, "color_estimate", conf))
            item.append(gate.vlm_fact("fabric", est.get("fabric"), FABRICS, i, "fabric_estimate", conf))
        else:
            item.append(gate.ask_user("color", "missing_info", i, COLORS))
            item.append(gate.ask_user("fabric", "missing_info", i, FABRICS))
        dets += item
    return AnalyzeResponse(module="laundry", images=_image_infos(images, dets), detections=dets,
                           pending_count=len(gate.pending(dets)), notes=notes,
                           detector="+".join(sorted(used)) or "none", latency_ms=_ms(t0))


def _llm_loop(user: str, schema: dict, validate: Callable[[dict], list[str]]):
    """Ask the LLM up to twice. Returns (output | None, status, errors)."""
    errors: list[str] = []
    for attempt in range(2):
        prompt = user if not errors else (
            user + "\n\nYour previous answer was rejected: " + "; ".join(errors) + ". Fix it.")
        try:
            out = client().chat_json(prompts.SYSTEM_CHOOSER, prompt, schema)
        except LLMUnavailable as e:
            return None, "llm_unavailable", [str(e)]
        errors = validate(out) if "_raw" not in out else ["answer was not valid JSON"]
        if not errors:
            return out, "ok" if attempt == 0 else "ok_after_retry", []
    return None, "validator_failed", errors


def _fallback_note(status: str, errors: list[str]) -> str:
    if status == "llm_unavailable":
        return "The language model is not running, so this recommendation is rule-based."
    return ("The language model's answer failed the safety validator twice (" + "; ".join(errors[:2]) +
            "), so this recommendation is rule-based.")


def _detection_trace(facts: list[Detection]) -> TraceStep:
    by = Counter(d.source for d in facts)
    return TraceStep(step="Detections", detail=f"{len(facts)} facts — " +
                     ", ".join(f"{n} from {s}" for s, n in by.items()) + "; all confirmed or high-confidence")


def recommend_laundry(req: LaundryRecommendRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    facts = [f for it in req.confirmed_items for f in it.facts]
    gate.enforce(facts)
    profile = get_profile("washer", req.washer_id)
    plan = laundry_rules.plan(req.confirmed_items, profile, req.load_kg, req.soil, req.water_hardness)
    trace = [_detection_trace(facts), TraceStep(step="Rules applied", detail=" · ".join(plan.rules_applied))]
    assumptions, source, summary = list(plan.assumptions), "rule_fallback", ""
    loads = plan.loads
    if loads:
        user, schema = prompts.laundry_choice(plan, profile)
        out, status, errs = _llm_loop(user, schema, lambda o: V.validate_laundry_choice(o, plan, profile))
        if out:
            chosen = {e["load_no"]: e for e in out["loads"]}
            cand = [laundry_rules.apply_program(l, chosen[l.load_no]["program"], profile,
                                                laundry_rules.load_temp(l, req.confirmed_items))
                    .model_copy(update={"explanation": chosen[l.load_no].get("explanation", "")}) for l in loads]
            final_errs = V.check_laundry_result(cand, req.confirmed_items, profile)
            if not final_errs:
                loads, source, summary = cand, "llm", out.get("summary", "")
            else:
                status, errs = "validator_failed", final_errs
        trace.append(TraceStep(step="LLM choice", detail=(
            ", ".join(f"load {l.load_no}: {l.program}" for l in loads) if source == "llm" else f"not used ({status})")))
        if source != "llm":
            assumptions.append(_fallback_note(status, errs))
            loads = [l.model_copy(update={"explanation": _laundry_rule_expl(l)}) for l in loads]
    errs = V.check_laundry_result(loads, req.confirmed_items, profile)
    if errs:  # should be impossible: rules output is constructed within limits
        raise RuntimeError("rule result failed validation: " + "; ".join(errs))
    trace.append(TraceStep(step="Validator", detail="passed — every program exists on the washer and respects the labels"))
    if not summary:
        summary = (f"{len(loads)} load(s) for your {profile['brand']} {profile['model']}."
                   if loads else "Nothing can be machine washed.")
    return RecommendResponse(
        result={"loads": [l.model_dump() for l in loads], "excluded": plan.excluded, "washer": profile["id"]},
        explanation=summary, warnings=plan.warnings, source=source, assumptions=assumptions,
        latency_ms=_ms(t0), trace=trace)


def _laundry_rule_expl(l) -> str:
    return (f"{l.program} suits {l.fabric} items with {l.care_class} care; {l.temperature_c} °C is the lowest "
            f"temperature allowed by the labels in this load.")


# =============================== OVEN ===============================
def analyze_oven(image: bytes | None, dish_text: str | None) -> AnalyzeResponse:
    t0 = time.perf_counter()
    dets, notes, used, images = [], [], "none", []
    names = {k: v["name"] for k, v in dishes().items()}
    if dish_text and dish_text.strip():
        used = "text"
        ranked = oven_rules.match_dish(dish_text)
        top, score = ranked[0]
        d = Detection(id=gate.new_id(), category="dish", label=top, confidence=round(score, 3), source="text",
                      alternatives=[{"label": l, "confidence": round(s, 3)} for l, s in ranked[1:4]])
        if score < settings()["confidence"]["oven"]["text_match_threshold"]:
            d.needs_confirmation, d.reason = True, "dish_text_unsure"
        dets.append(d)
    elif image:
        images = [image]
        out = _vlm(prompts.dish(list(names), names), image)
        if out and out.get("dish") in names:
            used = "vlm"
            dets.append(gate.vlm_fact("dish", out["dish"], [a for a in out.get("alternatives", []) if a in names],
                                      0, "dish_from_photo", float(out.get("confidence", 0.5))))
            q = out.get("quantity")
            dets.append(gate.vlm_fact("quantity", str(q) if q else None, [], 0, "dish_from_photo", 0.5))
        else:
            dets.append(gate.ask_user("dish", "dish_from_photo", 0, list(names)[:8]))
            notes.append("Couldn't recognise the dish from the photo — pick it from the list.")
    else:
        dets.append(gate.ask_user("dish", "missing_info", 0, list(names)[:8]))
    return AnalyzeResponse(module="oven", images=_image_infos(images, dets), detections=dets,
                           pending_count=len(gate.pending(dets)), notes=notes, detector=used, latency_ms=_ms(t0))


def recommend_oven(req: OvenRecommendRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    gate.enforce(req.pending)
    if req.confirmed_dish not in dishes():
        from fastapi import HTTPException
        raise HTTPException(422, f"unknown dish '{req.confirmed_dish}'")
    profile = get_profile("oven", req.oven_id)
    dish = dishes()[req.confirmed_dish]
    plan = oven_rules.plan(req.confirmed_dish, req.quantity, profile)
    trace = [TraceStep(step="Detections", detail=f"dish = {dish['name']} (confirmed), quantity {req.quantity:g} {dish['unit']}"),
             TraceStep(step="Rules applied", detail=" · ".join(plan.rules_applied) +
                       f" · allowed modes: {', '.join(f'{k} {v}°C' for k, v in plan.candidates.items())}")]
    s, source, expl, assumptions = plan.settings, "rule_fallback", "", list(plan.assumptions)
    user, schema = prompts.oven_choice(plan, dish, profile, req.quantity)
    out, status, errs = _llm_loop(user, schema, lambda o: V.validate_oven_choice(o, plan, profile))
    if out:
        cand = oven_rules.build_settings(dish, profile, out["mode"], plan.candidates[out["mode"]], req.quantity)
        cand.allowed_modes = list(plan.candidates)
        e2 = V.check_oven_result(cand, req.confirmed_dish, profile)
        if not e2:
            s, source, expl = cand, "llm", out.get("explanation", "")
        else:
            status, errs = "validator_failed", e2
    trace.append(TraceStep(step="LLM choice", detail=f"mode {s.mode}" if source == "llm" else f"not used ({status})"))
    if source != "llm":
        assumptions.append(_fallback_note(status, errs))
        expl = (f"{s.mode_name} at {s.temperature_c} °C is the standard setting for {dish['name'].lower()} "
                f"on your oven" + (" (20 °C lower than conventional because the fan spreads heat)." if "fan" in s.mode else "."))
    errs = V.check_oven_result(s, req.confirmed_dish, profile)
    if errs:
        raise RuntimeError("; ".join(errs))
    trace.append(TraceStep(step="Validator", detail="passed — mode exists on the oven, temperature in range, food-safety temperature attached"))
    return RecommendResponse(result=s.model_dump() | {"oven": profile["id"], "quantity": req.quantity, "unit": dish["unit"]},
                             explanation=expl, warnings=plan.warnings, source=source,
                             assumptions=assumptions, latency_ms=_ms(t0), trace=trace)


# =============================== FRIDGE ===============================
def analyze_fridge(images: list[bytes]) -> AnalyzeResponse:
    t0 = time.perf_counter()
    dets, notes, used = [], [], set()
    det = get_detector("fridge")
    classes = fridge_classes()
    for i, data in enumerate(images):
        found = []
        if det:
            used.add("yolo")
            for g in det.detect(data):
                found.append(gate.from_candidates("fridge", "ingredient", g.candidates, g.box, i, "yolo"))
        if not found:
            out = _vlm(prompts.fridge_items(classes), data)
            if out is not None:
                used.add("vlm")
            seen = set()
            for it in (out or {}).get("items", []):
                n = it.get("name")
                if n in classes and n not in seen:
                    seen.add(n)
                    found.append(gate.vlm_fact("ingredient", n, [], i, self_conf=float(it.get("confidence", 0.5))))
        if not found:
            notes.append(f"Photo {i + 1}: no food recognised — add ingredients manually.")
        dets += found
    return AnalyzeResponse(module="fridge", images=_image_infos(images, dets), detections=dets,
                           pending_count=len(gate.pending(dets)), notes=notes,
                           detector="+".join(sorted(used)) or "none", latency_ms=_ms(t0))


def recipes(req: FridgeRecipesRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    gate.enforce(req.confirmed_ingredients)
    have = [d.label for d in req.confirmed_ingredients if d.label and not d.skipped]
    plan = fridge_rules.plan(have, req.diet)
    trace = [_detection_trace(req.confirmed_ingredients),
             TraceStep(step="Rules applied", detail=" · ".join(plan.rules_applied) +
                       f" · {len(plan.candidates)} candidate recipes")]
    sugs, source, summary, assumptions = plan.suggestions, "rule_fallback", "", []
    if plan.candidates:
        user, schema = prompts.fridge_choice(plan, req.diet)
        out, status, errs = _llm_loop(user, schema, lambda o: V.validate_fridge_choice(o, plan))
        if out:
            byid = {c.id: c for c in plan.candidates}
            cand = [byid[r["id"]].model_copy(update={"why": r.get("why", "")}) for r in out["recipes"]]
            e2 = V.check_fridge_result(cand, have)
            if not e2:
                sugs, source, summary = cand, "llm", out.get("summary", "")
            else:
                status, errs = "validator_failed", e2
        trace.append(TraceStep(step="LLM choice", detail=", ".join(s.id for s in sugs) if source == "llm" else f"not used ({status})"))
        if source != "llm":
            assumptions.append(_fallback_note(status, errs))
            sugs = [s.model_copy(update={"why": f"Uses {len(s.uses)} of your ingredients"
                                         + (f", missing {len(s.missing)}." if s.missing else ", nothing missing.")})
                    for s in sugs]
    errs = V.check_fridge_result(sugs, have)
    if errs:
        raise RuntimeError("; ".join(errs))
    trace.append(TraceStep(step="Validator", detail="passed — recipes only use confirmed ingredients + pantry staples"))
    if not summary:
        summary = (f"{len(sugs)} ideas from {len(have)} ingredients." if sugs else
                   "No recipe matches these ingredients yet — add a few more.")
    return RecommendResponse(result={"ingredients": plan.have, "recipes": [s.model_dump() for s in sugs],
                                     "pantry_staples": sorted(fridge_rules.pantry())},
                             explanation=summary, warnings=[], source=source, assumptions=assumptions,
                             latency_ms=_ms(t0), trace=trace)


# =============================== FEEDBACK ===============================
def log_feedback(rec: FeedbackRecord) -> None:
    p = path("feedback")
    p.parent.mkdir(parents=True, exist_ok=True)
    line = rec.model_dump() | {"ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
