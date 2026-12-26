"""Validator: the last line of defence.

`validate_*_choice` checks raw LLM output against the rule plan (only allowed options, every load/item covered).
`check_*_result` checks the final settings against hard limits; it runs on LLM *and* rule-fallback results.
Both return a list of human-readable errors; empty = valid.
"""
from __future__ import annotations

from .config import settings
from .knowledge import dishes, food_safety
from .rules import fridge as fridge_rules
from .rules import laundry as laundry_rules
from .rules.laundry import BLEACH_ORDER, LaundryPlan
from .rules.oven import OvenPlan
from .schemas import LaundryItem, LoadSettings, OvenSettings, RecipeSuggestion


# ---------------- laundry ----------------
def validate_laundry_choice(out: dict, plan: LaundryPlan, profile: dict) -> list[str]:
    errs = []
    names = {p["name"] for p in profile["programs"]}
    by_no = {l.load_no: l for l in plan.loads}
    got = out.get("loads") if isinstance(out, dict) else None
    if not isinstance(got, list):
        return ["output has no 'loads' list"]
    seen = set()
    for entry in got:
        n, prog = entry.get("load_no"), entry.get("program")
        if n not in by_no:
            errs.append(f"unknown load_no {n}")
            continue
        if n in seen:
            errs.append(f"load {n} listed twice")
        seen.add(n)
        if prog not in names:
            errs.append(f"load {n}: program '{prog}' does not exist on this washer")
        elif prog not in by_no[n].allowed_programs:
            errs.append(f"load {n}: program '{prog}' is not allowed for this load "
                        f"(allowed: {', '.join(by_no[n].allowed_programs)})")
    missing = set(by_no) - seen
    if missing:
        errs.append(f"loads not covered: {sorted(missing)}")
    return errs


def check_laundry_result(loads: list[LoadSettings], items: list[LaundryItem], profile: dict) -> list[str]:
    errs = []
    progs = {p["name"]: p for p in profile["programs"]}
    caps = settings()["laundry"]["spin_cap_rpm"]
    item_by_name = {laundry_rules._label(i): laundry_rules.profile_item(i) for i in items}
    for l in loads:
        p = progs.get(l.program)
        if not p:
            errs.append(f"load {l.load_no}: program '{l.program}' not in profile")
            continue
        limit = laundry_rules.load_temp(l, items)
        if l.temperature_c > limit:
            errs.append(f"load {l.load_no}: {l.temperature_c} °C exceeds care-label limit {limit} °C")
        if l.temperature_c > p["max_temp_c"]:
            errs.append(f"load {l.load_no}: {l.temperature_c} °C exceeds program max {p['max_temp_c']} °C")
        if l.spin_rpm > min(p["max_spin_rpm"], caps[l.care_class]):
            errs.append(f"load {l.load_no}: spin {l.spin_rpm} too high")
        allowed_bleach = min((item_by_name[n].bleach for n in l.items if n in item_by_name),
                             key=BLEACH_ORDER.get, default="none")
        if BLEACH_ORDER[l.bleach] > BLEACH_ORDER[allowed_bleach]:
            errs.append(f"load {l.load_no}: bleach '{l.bleach}' not allowed by labels")
        for n in l.items:
            ip = item_by_name.get(n)
            if ip and ip.excluded:
                errs.append(f"load {l.load_no}: '{n}' must not be machine washed")
    return errs


# ---------------- oven ----------------
def validate_oven_choice(out: dict, plan: OvenPlan, profile: dict) -> list[str]:
    mode = out.get("mode") if isinstance(out, dict) else None
    if mode not in {m["id"] for m in profile["modes"]}:
        return [f"mode '{mode}' does not exist on this oven"]
    if mode not in plan.candidates:
        return [f"mode '{mode}' is not suitable for this dish (allowed: {', '.join(plan.candidates)})"]
    return []


def check_oven_result(s: OvenSettings, dish_id: str, profile: dict) -> list[str]:
    errs = []
    m = next((x for x in profile["modes"] if x["id"] == s.mode), None)
    if not m:
        return [f"mode '{s.mode}' not in profile"]
    if not (m["min_temp_c"] <= s.temperature_c <= m["max_temp_c"]):
        errs.append(f"{s.temperature_c} °C outside {m['name']} range")
    cat = dishes()[dish_id]["food_category"]
    fs = food_safety()["categories"].get(cat)
    if fs and s.safe_internal_c != fs["min_internal_c"]:
        errs.append(f"food-safety temperature missing or wrong for {cat}")
    if not (1 <= s.rack_level <= profile.get("rack_levels", 5)):
        errs.append("rack level out of range")
    return errs


# ---------------- fridge ----------------
def validate_fridge_choice(out: dict, plan: fridge_rules.FridgePlan) -> list[str]:
    ids = [r.get("id") for r in (out.get("recipes") or [])] if isinstance(out, dict) else []
    allowed = {c.id for c in plan.candidates}
    want = min(settings()["fridge"]["suggestions"], len(plan.candidates))
    errs = [f"recipe '{i}' is not one of the candidates" for i in ids if i not in allowed]
    if len(set(ids)) != len(ids):
        errs.append("duplicate recipes")
    if len(ids) != want:
        errs.append(f"expected {want} recipes, got {len(ids)}")
    return errs


def check_fridge_result(sugs: list[RecipeSuggestion], have: list[str]) -> list[str]:
    errs = []
    avail = fridge_rules.expand(set(have))
    for s in sugs:
        recomputed = fridge_rules.score(next(r for r in fridge_rules.recipes() if r["id"] == s.id), set(have))
        if not set(s.uses) <= avail:
            errs.append(f"{s.name}: uses ingredients you don't have")
        if sorted(s.missing) != sorted(recomputed.missing):
            errs.append(f"{s.name}: missing-items list is wrong")
    return errs
