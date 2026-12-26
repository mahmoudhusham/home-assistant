"""Deterministic laundry rules (spec section 6). No ML here; everything is unit-tested."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import settings
from ..knowledge import detergent, symbol_category, taxonomy
from ..schemas import LaundryItem, LoadSettings

CARE_ORDER = {"normal": 0, "gentle": 1, "hand": 2}
BLEACH_ORDER = {"none": 0, "oxygen_only": 1, "any": 2}
CAUTIOUS_TEMP = 30


@dataclass
class ItemProfile:
    item_id: str
    name: str
    symbols: set[str]
    color: str | None
    fabric: str | None
    temp_c: int = CAUTIOUS_TEMP
    care: str = "normal"
    bleach: str = "none"
    excluded: str | None = None
    assumptions: list[str] = field(default_factory=list)


@dataclass
class Group:
    color: str
    care: str
    items: list[ItemProfile]

    @property
    def temp(self) -> int:
        return min(i.temp_c for i in self.items)


@dataclass
class LaundryPlan:
    loads: list[LoadSettings]
    excluded: list[dict]
    assumptions: list[str]
    warnings: list[str]
    rules_applied: list[str]


def _label(item: LaundryItem) -> str:
    return item.name or item.item_id


def profile_item(item: LaundryItem) -> ItemProfile:
    syms, color, fabric = set(), None, None
    for f in item.facts:
        if f.label is None:
            continue
        if f.category == "color":
            color = f.label
        elif f.category == "fabric":
            fabric = f.label
        elif symbol_category(f.label):
            syms.add(f.label)
    p = ItemProfile(item.item_id, _label(item), syms, color, fabric)
    temps = taxonomy()["wash_temp_c"]
    wash = [s for s in syms if s in taxonomy()["categories"]["wash"]]

    # exclusions
    if "do_not_wash" in syms:
        p.excluded = "Do not wash — take it to a dry cleaner or spot-clean it."
        return p
    if not wash and "dry_clean" in syms:
        p.excluded = "Dry-clean only — no wash symbol on the label."
        return p

    # temperature: the lowest wash symbol present
    if wash:
        p.temp_c = min(temps[s] for s in wash)
    else:
        p.temp_c, p.care, p.bleach = CAUTIOUS_TEMP, "gentle", "none"
        p.assumptions.append(f"{p.name}: wash temperature unknown — used the most cautious setting "
                             f"({CAUTIOUS_TEMP} °C, gentle program, no bleach).")

    # care class
    if "hand_wash" in syms or "very_gentle" in syms or fabric == "wool":
        p.care = "hand"
    elif "gentle" in syms or fabric == "delicates" or not wash:
        p.care = "gentle"

    # bleach
    if "do_not_bleach" in syms or not wash:
        p.bleach = "none"
    elif "non_chlorine" in syms:
        p.bleach = "oxygen_only"
    elif "any_bleach" in syms:
        p.bleach = "any"
    else:
        p.bleach = "none"

    if color is None:
        p.assumptions.append(f"{p.name}: colour unknown — washed in its own load so it can't stain others.")
    if fabric is None:
        p.assumptions.append(f"{p.name}: fabric unknown — treated as mixed fabric.")
    return p


def _colors_compatible(a: str, b: str) -> bool:
    if a == "unknown" or b == "unknown":
        return False
    if a == b:
        return True
    return any({a, b} == set(pair) for pair in settings()["laundry"]["compatible_colors"])


def group_items(items: list[ItemProfile]) -> tuple[list[Group], list[str]]:
    """Group by colour, then by care class; merge small groups only when it breaks no constraint."""
    cfg = settings()["laundry"]
    groups: dict[tuple[str, str], Group] = {}
    for it in items:
        key = (it.color or "unknown", it.care)
        groups.setdefault(key, Group(key[0], key[1], [])).items.append(it)
    gl = list(groups.values())
    notes = []
    changed = True
    while changed:
        changed = False
        gl.sort(key=lambda g: (len(g.items), g.color, g.care))
        for small in gl:
            if len(small.items) >= cfg["merge_small_groups_below"]:
                continue
            # hand-wash items never share a drum with normal-care items (abrasion/felting), only with gentle ones
            targets = [g for g in gl if g is not small and _colors_compatible(g.color, small.color)
                       and abs(CARE_ORDER[g.care] - CARE_ORDER[small.care]) <= 1
                       and abs(g.temp - small.temp) <= cfg["merge_max_temp_gap_c"]]
            if not targets:
                continue
            tgt = max(targets, key=lambda g: (len(g.items), -abs(g.temp - small.temp)))
            care = max(tgt.care, small.care, key=CARE_ORDER.get)
            color = tgt.color if tgt.color == small.color else "+".join(sorted({tgt.color, small.color}))
            notes.append(f"Merged {len(small.items)} {small.color}/{small.care} item(s) into the "
                         f"{tgt.color}/{tgt.care} load (gentlest care and lowest temperature kept).")
            merged = Group(color, care, tgt.items + small.items)
            gl = [g for g in gl if g is not small and g is not tgt] + [merged]
            changed = True
            break
    gl.sort(key=lambda g: (g.color, CARE_ORDER[g.care]))
    return gl, notes


def load_fabric(items: list[ItemProfile]) -> str:
    fabrics = {i.fabric or "mixed" for i in items}
    for f in ("wool", "delicates"):
        if f in fabrics:
            return f
    return fabrics.pop() if len(fabrics) == 1 else "mixed"


def allowed_programs(profile: dict, care: str, fabric: str, temp: int) -> list[dict]:
    """Programs in the profile that suit the load. The LLM may only choose from this list."""
    if care == "hand":
        want = {"wool"} if fabric == "wool" else {"wool", "delicates"}
    elif care == "gentle":
        want = {"delicates", "synthetics"} if fabric not in ("wool",) else {"wool"}
    else:
        want = {fabric}
    progs = [p for p in profile["programs"] if want & set(p["suitable_for"])]
    if care == "normal":
        progs = [p for p in progs if p["max_temp_c"] >= temp] or progs
    if not progs:  # fall back to the gentlest programs of the machine
        lowest = min(p["max_spin_rpm"] for p in profile["programs"])
        progs = [p for p in profile["programs"] if p["max_spin_rpm"] == lowest]
    return progs


def rule_choice(progs: list[dict], fabric: str, temp: int) -> dict:
    """Prefer programs that reach the load temperature, made for this fabric, with the closest max temperature."""
    def key(p):
        covers = p["max_temp_c"] >= temp
        quick = p.get("special", False) or p["duration_min"] < 30  # express / niche cycles last
        return (not covers, quick, (p["suitable_for"] or [""])[0] != fabric,
                p["max_temp_c"] if covers else -p["max_temp_c"], p["duration_min"])
    return sorted(progs, key=key)[0]


def detergent_dose(kg: float, soil: str, hardness: str, care: str) -> int:
    d = detergent()
    dose = d["base_dose"] * (kg / d["standard_load_kg"])
    dose *= d["soil_multiplier"][soil] * d["water_hardness_multiplier"][hardness] * d["care_class_multiplier"][care]
    dose = max(d["min_dose"], min(d["max_dose"], dose))
    return int(round(dose / 5.0) * 5)


def apply_program(load: LoadSettings, program_name: str, profile: dict, load_temp: int) -> LoadSettings:
    """Settings for a chosen program, clamped to every hard limit. Used for both LLM and rule choices."""
    prog = next(p for p in profile["programs"] if p["name"] == program_name)
    cap = settings()["laundry"]["spin_cap_rpm"][load.care_class]
    return load.model_copy(update=dict(
        program=prog["name"],
        temperature_c=min(load_temp, prog["max_temp_c"]),
        spin_rpm=min(prog["max_spin_rpm"], cap, profile.get("max_spin_rpm", 10_000)),
        duration_min=prog["duration_min"],
    ))


def _tumble(items: list[ItemProfile]) -> tuple[str, list[str]]:
    no = [i.name for i in items if "do_not_tumble" in i.symbols]
    low = any("tumble_low" in i.symbols for i in items)
    unknown = [i.name for i in items if not ({"tumble_low", "tumble_normal", "do_not_tumble"} & i.symbols)]
    if no:
        return "line dry", [f"Do not tumble dry: {', '.join(no)}."]
    if low:
        return "low heat", []
    if unknown:
        return "line dry", [f"Dryer symbol unknown for: {', '.join(unknown)} — line dry to be safe."]
    return "normal", []


def plan(items: list[LaundryItem], profile: dict, load_kg: float, soil: str, hardness: str) -> LaundryPlan:
    profiles = [profile_item(i) for i in items]
    rules = ["Load temperature = minimum wash temperature of its items",
             "Any do-not-bleach → no bleach for the load",
             "Hand wash / very gentle → wool or delicates program, low spin, mesh bag",
             "Do-not-wash / dry-clean only → excluded",
             "Loads split by colour, then care class; small groups merged only if no constraint breaks"]
    excluded = [{"item": p.name, "reason": p.excluded} for p in profiles if p.excluded]
    washable = [p for p in profiles if not p.excluded]
    assumptions = [a for p in profiles for a in p.assumptions]
    warnings: list[str] = []
    if not washable:
        return LaundryPlan([], excluded, assumptions, ["Nothing here can go in the washing machine."], rules)

    groups, merge_notes = group_items(washable)
    assumptions += merge_notes
    loads = []
    for n, g in enumerate(groups, 1):
        fabric = load_fabric(g.items)
        temp = g.temp
        progs = allowed_programs(profile, g.care, fabric, temp)
        bleach = min((i.bleach for i in g.items), key=BLEACH_ORDER.get)
        kg = round(load_kg * len(g.items) / len(washable), 2)
        tumble, tw = _tumble(g.items)
        w = list(tw)
        if g.care == "hand":
            w.append("Put the hand-wash / very-gentle items in a mesh laundry bag.")
        if g.color in ("dark", "bright") or "bright" in g.color or "dark" in g.color:
            w.append("Turn items inside out and wash with similar colours — dyes can bleed.")
        if g.color == "unknown":
            w.append("Colour unknown — washing this separately.")
        cap = profile.get("capacity_kg", 7) * (0.5 if g.care != "normal" else 1.0)
        if kg > cap:
            w.append(f"About {kg} kg is more than this program handles well (~{cap:g} kg) — split it.")
        if any("do_not_iron" in i.symbols for i in g.items):
            w.append("Do not iron: " + ", ".join(i.name for i in g.items if "do_not_iron" in i.symbols) + ".")
        load = LoadSettings(load_no=n, items=[i.name for i in g.items], color_group=g.color, care_class=g.care,
                            fabric=fabric, program="", temperature_c=temp, spin_rpm=0,
                            detergent_ml=detergent_dose(kg, soil, hardness, g.care), bleach=bleach,
                            tumble_dry=tumble, duration_min=0, warnings=w,
                            allowed_programs=[p["name"] for p in progs])
        loads.append(apply_program(load, rule_choice(progs, fabric, temp)["name"], profile, temp))
    warnings.append(detergent()["label_reminder"])
    return LaundryPlan(loads, excluded, assumptions, warnings, rules)


def load_temp(load: LoadSettings, items: list[LaundryItem]) -> int:
    """Recompute the hard temperature limit of a load from its items (used by the validator)."""
    names = set(load.items)
    temps = [profile_item(i).temp_c for i in items if _label(i) in names]
    return min(temps) if temps else CAUTIOUS_TEMP
