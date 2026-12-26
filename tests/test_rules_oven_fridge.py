import pytest

from app.knowledge import dishes, get_profile, list_profiles
from app.rules import fridge as F
from app.rules import oven as O

GENERIC = get_profile("oven", "generic")


def test_fan_offset_applied():
    p = O.plan("cake", 1, GENERIC)
    assert p.candidates["conventional"] == 180
    assert p.candidates["fan"] == 160


@pytest.mark.parametrize("dish,temp,rest", [("whole_chicken", 74, 0), ("meatloaf", 71, 0),
                                            ("roast_beef", 63, 3), ("salmon_fillet", 63, 0)])
def test_food_safety_temperature_attached(dish, temp, rest):
    s = O.plan(dish, 1, GENERIC).settings
    assert s.safe_internal_c == temp and s.rest_min == rest


def test_no_safety_temp_for_cake():
    assert O.plan("cake", 1, GENERIC).settings.safe_internal_c is None


def test_every_dish_on_every_oven_uses_an_existing_mode_in_range():
    for prof in list_profiles("oven"):
        modes = {m["id"]: m for m in prof["modes"]}
        for did in dishes():
            p = O.plan(did, dishes()[did]["base_quantity"], prof)
            for mid, t in p.candidates.items():
                assert mid in modes
                assert modes[mid]["min_temp_c"] <= t <= modes[mid]["max_temp_c"]


def test_missing_mode_falls_back_to_available_one():
    prof = get_profile("oven", "samsung_nv7b4040vbs")  # no bottom_only
    p = O.plan("quiche", 1, prof)
    assert "bottom_only" not in p.candidates and p.settings.mode in {m["id"] for m in prof["modes"]}


def test_time_scales_with_quantity():
    a = O.plan("whole_chicken", 1.5, GENERIC).settings.time_min
    b = O.plan("whole_chicken", 2.5, GENERIC).settings.time_min
    assert b == a + 20


def test_match_dish():
    assert O.match_dish("roast chicken")[0][0] == "whole_chicken"
    assert O.match_dish("pizza")[0] == ("pizza", 1.0)
    assert O.match_dish("xqzv")[0][1] < 0.85


# ---------------- fridge ----------------
def test_recipes_only_use_confirmed_plus_pantry():
    p = F.plan(["eggs", "potato", "onion"])
    top = p.suggestions[0]
    assert top.id == "spanish_tortilla" and top.missing == []
    for s in p.suggestions:
        assert set(s.uses) <= {"eggs", "potato", "onion"}


def test_missing_items_listed():
    p = F.plan(["eggs"])
    for s in p.suggestions:
        recipe = next(r for r in F.recipes() if r["id"] == s.id)
        assert set(s.missing) == set(recipe["ingredients"]) - {"eggs"} - F.pantry()


def test_diet_filter():
    p = F.plan(["chicken_breast", "spinach", "tomato", "mushrooms", "onion"], diet="vegan")
    assert p.suggestions and all("vegan" in next(r for r in F.recipes() if r["id"] == s.id)["diet"] for s in p.suggestions)


def test_specific_covers_generic():
    p = F.plan(["chicken_breast", "potato", "carrot", "onion"])
    roast = next(s for s in p.candidates if s.id == "roast_chicken_veg")
    assert roast.missing == []


def test_no_ingredients_no_recipes():
    assert F.plan([]).suggestions == []
