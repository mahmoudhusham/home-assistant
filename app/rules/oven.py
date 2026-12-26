"""Deterministic oven rules: mode must exist in the profile, fan offset, food-safety temperatures."""
from __future__ import annotations

import difflib
from dataclasses import dataclass

from ..knowledge import dishes, food_safety
from ..schemas import OvenSettings


@dataclass
class OvenPlan:
    settings: OvenSettings
    candidates: dict[str, int]  # mode id -> temperature for that mode
    warnings: list[str]
    assumptions: list[str]
    rules_applied: list[str]


def match_dish(text: str) -> list[tuple[str, float]]:
    """Fuzzy match free text onto known dishes: [(dish_id, score)], best first."""
    t = text.lower().strip()
    scores = {}
    for did, d in dishes().items():
        names = [d["name"].lower(), did.replace("_", " ")] + [a.lower() for a in d["aliases"]]
        best = 0.0
        for n in names:
            r = difflib.SequenceMatcher(None, t, n).ratio()
            if t == n:
                r = 1.0
            elif t and (t in n.split(" / ") or n in t):
                r = max(r, 0.9 if len(n) > 3 else r)
            best = max(best, r)
        scores[did] = best
    return sorted(scores.items(), key=lambda kv: -kv[1])


def mode_temp(mode: dict, base_c: int, offset: int) -> int:
    """Base recipe temperatures are for conventional heat; any fan mode runs `offset` lower."""
    return base_c - offset if mode["fan"] else base_c


def candidate_modes(dish: dict, profile: dict) -> dict[str, int]:
    modes = {m["id"]: m for m in profile["modes"]}
    out = {}
    for mid in dish["preferred_modes"]:
        m = modes.get(mid)
        if not m:
            continue
        t = mode_temp(m, dish["conventional_temp_c"], profile.get("fan_offset_c", 20))
        if m["min_temp_c"] <= t <= m["max_temp_c"]:
            out[mid] = t
    if not out:  # dish's preferred modes unavailable: any profile mode whose range fits
        for m in profile["modes"]:
            t = mode_temp(m, dish["conventional_temp_c"], profile.get("fan_offset_c", 20))
            if m["min_temp_c"] <= t <= m["max_temp_c"] and m["heating"] != "top":
                out[m["id"]] = t
    return out


def cook_time(dish: dict, qty: float) -> int:
    t = dish["base_time_min"] + dish["time_per_extra_unit_min"] * (qty - dish["base_quantity"])
    return int(round(max(t, dish["base_time_min"] * 0.6)))


def build_settings(dish: dict, profile: dict, mode_id: str, temp: int, qty: float) -> OvenSettings:
    m = next(x for x in profile["modes"] if x["id"] == mode_id)
    fs = food_safety()["categories"].get(dish["food_category"])
    rack = min(max(1, dish["rack_level"]), profile.get("rack_levels", 5))
    return OvenSettings(dish=dish["name"], mode=mode_id, mode_name=m["name"], heating=m["heating"],
                        temperature_c=temp, rack_level=rack, time_min=cook_time(dish, qty),
                        preheat=dish["preheat"], doneness=dish["doneness"],
                        safe_internal_c=fs["min_internal_c"] if fs else None,
                        rest_min=fs["rest_min"] if fs else 0)


def plan(dish_id: str, qty: float, profile: dict) -> OvenPlan:
    dish = dishes()[dish_id]
    cands = candidate_modes(dish, profile)
    warnings, assumptions = [], []
    rules = ["Mode and temperature must exist in the selected oven profile",
             f"Fan modes run {profile.get('fan_offset_c', 20)} °C below the conventional recipe temperature",
             "Food-safety internal temperature attached for meat, poultry, fish and egg dishes"]
    if not cands:
        raise ValueError(f"No mode of oven '{profile['id']}' can cook {dish['name']} at a safe temperature")
    first = next(iter(cands))
    if first not in dish["preferred_modes"]:
        assumptions.append("The usual heating modes for this dish aren't on your oven; using the closest one.")
    s = build_settings(dish, profile, first, cands[first], qty)
    s.allowed_modes = list(cands)
    if dish["food_category"] in food_safety()["requires_probe"]:
        warnings.append(f"Use a meat thermometer: the centre must reach {s.safe_internal_c} °C"
                        + (f", then rest {s.rest_min} min." if s.rest_min else "."))
    elif s.safe_internal_c:
        warnings.append(f"Heat until the centre reaches {s.safe_internal_c} °C.")
    if s.heating == "top" or s.mode == "fan_grill":
        warnings.append("Grilling burns quickly — stay close and check every couple of minutes.")
    if qty > dish["base_quantity"] * 2:
        warnings.append("Large quantity: use fan mode on two racks or cook in batches; check early.")
    assumptions.append(f"Times are estimates for {qty:g} {dish['unit']} — check doneness, not just the clock.")
    return OvenPlan(s, cands, warnings, assumptions, rules)
