import pytest

from app.knowledge import get_profile
from app.rules import laundry as L
from tests.conftest import item

GENERIC = get_profile("washer", "generic")


def run(items, **kw):
    return L.plan(items, kw.get("profile", GENERIC), kw.get("kg", 4.5), kw.get("soil", "normal"), kw.get("hard", "medium"))


def test_load_temperature_is_minimum_of_items():
    p = run([item("A", "60C", "any_bleach"), item("B", "40C", "any_bleach"), item("C", "30C", "any_bleach")])
    assert len(p.loads) == 1
    assert p.loads[0].temperature_c == 30


def test_do_not_bleach_disables_bleach_for_whole_load():
    p = run([item("A", "40C", "any_bleach", color="white"), item("B", "40C", "do_not_bleach", color="white"),
             item("C", "40C", "any_bleach", color="white")])
    assert p.loads[0].bleach == "none"


def test_non_chlorine_only():
    p = run([item("A", "40C", "non_chlorine"), item("B", "40C", "any_bleach"), item("C", "40C", "any_bleach")])
    assert p.loads[0].bleach == "oxygen_only"


@pytest.mark.parametrize("sym", ["hand_wash", "very_gentle"])
def test_hand_wash_gets_delicate_program_low_spin_and_mesh_bag(sym):
    syms = ("hand_wash",) if sym == "hand_wash" else ("30C", "very_gentle")
    p = run([item("Silk", *syms, fabric="delicates")])
    l = p.loads[0]
    assert l.care_class == "hand"
    prog = next(x for x in GENERIC["programs"] if x["name"] == l.program)
    assert {"wool", "delicates"} & set(prog["suitable_for"])
    assert l.spin_rpm <= 600
    assert any("mesh" in w.lower() for w in l.warnings)


def test_do_not_wash_excluded():
    p = run([item("Suit", "do_not_wash"), item("Tee", "40C")])
    assert [e["item"] for e in p.excluded] == ["Suit"]
    assert all("Suit" not in l.items for l in p.loads)


def test_dry_clean_only_excluded():
    p = run([item("Coat", "dry_clean")])
    assert p.loads == [] and p.excluded[0]["item"] == "Coat"


def test_dry_clean_with_wash_symbol_is_washable():
    p = run([item("Shirt", "30C", "dry_clean")])
    assert not p.excluded and p.loads


def test_split_by_colour():
    items = [item(f"W{i}", "60C", color="white") for i in range(3)] + [item(f"D{i}", "40C", color="dark") for i in range(3)]
    p = run(items)
    assert sorted(l.color_group for l in p.loads) == ["dark", "white"]


def test_split_by_care_class_when_groups_are_big():
    items = [item(f"N{i}", "40C", color="dark") for i in range(3)] + \
            [item(f"H{i}", "hand_wash", color="dark", fabric="wool") for i in range(3)]
    p = run(items)
    assert sorted(l.care_class for l in p.loads) == ["hand", "normal"]


def test_small_group_merged_into_compatible_load_with_strictest_constraints():
    items = [item(f"N{i}", "40C", color="dark") for i in range(3)] + [item("G", "30C", "gentle", color="dark")]
    p = run(items)
    assert len(p.loads) == 1
    l = p.loads[0]
    assert l.care_class == "gentle" and l.temperature_c == 30


def test_no_merge_across_incompatible_colours():
    p = run([item("W", "60C", color="white"), item("D", "40C", color="dark")])
    assert len(p.loads) == 2


def test_white_and_light_may_merge():
    p = run([item("W", "40C", color="white"), item("L", "40C", color="light")])
    assert len(p.loads) == 1


def test_no_merge_when_temperature_gap_too_big():
    p = run([item("W", "95C", color="white"), item("W2", "95C", color="white"), item("G", "30C", "gentle", color="white")])
    assert sorted(l.care_class for l in p.loads) == ["gentle", "normal"]
    assert max(l.temperature_c for l in p.loads) > 60


def test_unknown_colour_washed_alone():
    p = run([item("X", "40C", color=None), item("Y", "40C", color="light")])
    assert len(p.loads) == 2
    assert any("colour unknown" in a.lower() for a in p.assumptions)


def test_missing_wash_symbol_uses_most_cautious_settings():
    p = run([item("Mystery", "do_not_tumble", color="light")])
    l = p.loads[0]
    assert l.temperature_c == 30 and l.care_class == "gentle" and l.bleach == "none"
    assert any("most cautious" in a for a in p.assumptions)


def test_do_not_tumble_warning():
    p = run([item("A", "40C", "do_not_tumble")])
    assert p.loads[0].tumble_dry == "line dry"
    assert any("tumble" in w.lower() for w in p.loads[0].warnings)


def test_program_respects_profile_and_temperature():
    for pid in ("generic", "bosch_serie6_wat28400", "samsung_ww90t534daw", "lg_f4v5vyp0w"):
        prof = get_profile("washer", pid)
        p = run([item("A", "60C", color="white"), item("B", "60C", color="white"), item("C", "60C", color="white")], profile=prof)
        l = p.loads[0]
        prog = next(x for x in prof["programs"] if x["name"] == l.program)
        assert l.program in l.allowed_programs
        assert l.temperature_c <= prog["max_temp_c"] and l.temperature_c <= 60
        assert l.spin_rpm <= prog["max_spin_rpm"]


def test_detergent_dose_scales():
    base = L.detergent_dose(4.5, "normal", "medium", "normal")
    assert base == 75
    assert L.detergent_dose(4.5, "heavy", "hard", "normal") > base
    assert L.detergent_dose(4.5, "light", "soft", "normal") < base
    assert L.detergent_dose(100, "heavy", "hard", "normal") == 150  # clamped
    assert L.detergent_dose(0.5, "light", "soft", "hand") == 35


def test_detergent_reminder_always_present():
    p = run([item("A", "40C")])
    assert any("detergent" in w.lower() and "label" in w.lower() for w in p.warnings)


def test_rule_fallback_prefers_everyday_programs():
    from app.knowledge import list_profiles
    for prof in list_profiles("washer"):
        p = run([item(f"J{i}", "40C", color="dark") for i in range(3)], profile=prof)
        prog = next(x for x in prof["programs"] if x["name"] == p.loads[0].program)
        assert not prog.get("special") and prog["duration_min"] >= 30
