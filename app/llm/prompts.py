"""Prompts and JSON schemas. Every schema restricts choices to an enum built from the rule plan,
so the model can only pick options the rules already allow; the validator double-checks anyway."""
from __future__ import annotations

import json

from ..knowledge import taxonomy

TEXT = {"type": "string", "maxLength": 180}  # grammar-enforced cap: stops repetition loops on CPU
SHORT = {"type": "string", "maxLength": 90}

SYSTEM_CHOOSER = ("You are a careful home-appliance assistant. You only choose among the options you are "
                  "given and explain the choice in plain, friendly English (max 3 short sentences per item). "
                  "Never invent settings. Reply with JSON only.")

SYSTEM_VISION = ("You look at photos for a home-appliance assistant. Answer only with JSON matching the schema. "
                 "If you are unsure, still give your best guess and a low confidence.")


# ---------- choosing + explaining ----------
def laundry_choice(plan, profile: dict) -> tuple[str, dict]:
    loads = [{"load_no": l.load_no, "items": l.items, "colour": l.color_group, "care": l.care_class,
              "fabric": l.fabric, "max_temp_c": l.temperature_c, "bleach": l.bleach,
              "allowed_programs": l.allowed_programs} for l in plan.loads]
    all_allowed = sorted({p for l in plan.loads for p in l.allowed_programs})
    user = (f"Washer: {profile['brand']} {profile['model']}.\nLoads (hard limits already applied):\n"
            f"{json.dumps(loads, ensure_ascii=False)}\n\nFor each load choose exactly one program from its "
            "allowed_programs and explain why in 1-2 sentences mentioning the temperature limit. "
            "Then write a one-sentence overall summary.")
    schema = {"type": "object", "properties": {
        "loads": {"type": "array", "items": {"type": "object", "properties": {
            "load_no": {"type": "integer"},
            "program": {"type": "string", "enum": all_allowed},
            "explanation": TEXT}, "required": ["load_no", "program", "explanation"]}},
        "summary": SHORT}, "required": ["loads", "summary"]}
    return user, schema


def oven_choice(plan, dish: dict, profile: dict, qty: float) -> tuple[str, dict]:
    modes = {m["id"]: m["name"] for m in profile["modes"]}
    opts = [{"mode": k, "name": modes[k], "temperature_c": v} for k, v in plan.candidates.items()]
    user = (f"Dish: {dish['name']} ({qty:g} {dish['unit']}). Oven: {profile['brand']} {profile['model']}.\n"
            f"Allowed heating modes with their temperatures: {json.dumps(opts)}\n"
            "Choose the best mode for this dish and explain in at most 2 short sentences why that heat source suits it "
            "(e.g. bottom heat for crisp bases, fan for even browning).")
    schema = {"type": "object", "properties": {
        "mode": {"type": "string", "enum": list(plan.candidates)},
        "explanation": TEXT}, "required": ["mode", "explanation"]}
    return user, schema


def fridge_choice(plan, diet: str | None) -> tuple[str, dict]:
    c = [{"id": s.id, "name": s.name, "uses": s.uses, "missing": s.missing, "time_min": s.time_min}
         for s in plan.candidates]
    n = min(3, len(plan.candidates))
    user = (f"Ingredients available: {', '.join(plan.have)}. Diet: {diet or 'none'}.\nCandidate recipes: "
            f"{json.dumps(c)}\nPick the {n} best recipes: fewest missing items first, then variety. Give each a "
            "reason of at most 12 words, and a summary of at most 15 words.")
    schema = {"type": "object", "properties": {
        "recipes": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string", "enum": [s.id for s in plan.candidates]},
            "why": SHORT}, "required": ["id", "why"]}},
        "summary": SHORT}, "required": ["recipes", "summary"]}
    return user, schema


# ---------- perception (VLM suggestions; always confirmed by the user) ----------
def care_symbols() -> tuple[str, dict]:
    cats = taxonomy()["categories"]
    disp = taxonomy()["display"]
    legend = "; ".join(f"{k} = {disp[k]}" for c in cats.values() for k in c)
    user = ("This is a clothing care label. List the laundry care symbols you can see, using only these codes: "
            f"{legend}. Give a confidence 0-1 for each.")
    all_codes = [k for c in cats.values() for k in c]
    schema = {"type": "object", "properties": {"symbols": {"type": "array", "items": {"type": "object", "properties": {
        "code": {"type": "string", "enum": all_codes}, "confidence": {"type": "number"}},
        "required": ["code", "confidence"]}}}, "required": ["symbols"]}
    return user, schema


def garment() -> tuple[str, dict]:
    user = ("This is a photo of a piece of clothing. Which laundry colour group is it (white, light = pastels/"
            "light greys, dark = black/navy/dark colours, bright = strong reds/oranges/etc.) and what is the "
            "most likely fabric type (cotton, synthetics, delicates = silk/lace/viscose, wool, mixed)?")
    schema = {"type": "object", "properties": {
        "color_group": {"type": "string", "enum": ["white", "light", "dark", "bright"]},
        "fabric": {"type": "string", "enum": ["cotton", "synthetics", "delicates", "wool", "mixed"]},
        "confidence": {"type": "number"}}, "required": ["color_group", "fabric", "confidence"]}
    return user, schema


def dish(dish_ids: list[str], names: dict[str, str]) -> tuple[str, dict]:
    opts = "; ".join(f"{i} = {names[i]}" for i in dish_ids)
    user = (f"What dish is in this photo, and how much? Choose the closest from: {opts}. "
            "Give your top guess and up to 2 alternatives, and estimate the quantity as a number.")
    schema = {"type": "object", "properties": {
        "dish": {"type": "string", "enum": dish_ids},
        "alternatives": {"type": "array", "items": {"type": "string", "enum": dish_ids}},
        "quantity": {"type": "number"}, "confidence": {"type": "number"}},
        "required": ["dish", "alternatives", "quantity", "confidence"]}
    return user, schema


def fridge_items(classes: list[str]) -> tuple[str, dict]:
    user = ("This is a photo of the inside of a fridge or of groceries. List the food items you can see, using "
            f"only these names: {', '.join(classes)}.")
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string", "enum": classes}, "confidence": {"type": "number"}},
        "required": ["name", "confidence"]}}}, "required": ["items"]}
    return user, schema
