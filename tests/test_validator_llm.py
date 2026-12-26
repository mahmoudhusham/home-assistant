"""The LLM can never return a program/mode/recipe outside the allowed set, and failures fall back to rules."""
from app import validator as V
from app.knowledge import get_profile
from app.rules import fridge as F
from app.rules import laundry as L
from app.rules import oven as O
from app.schemas import LaundryRecommendRequest
from tests.conftest import fact, item

WASHER = get_profile("washer", "generic")
OVEN = get_profile("oven", "generic")


def laundry_plan():
    items = [item("Wool jumper", "hand_wash", color="dark", fabric="wool")]
    return items, L.plan(items, WASHER, 2, "normal", "medium")


def test_invented_program_rejected():
    _, p = laundry_plan()
    errs = V.validate_laundry_choice({"loads": [{"load_no": 1, "program": "Turbo Steam 9000"}]}, p, WASHER)
    assert errs and "does not exist" in errs[0]


def test_existing_but_disallowed_program_rejected():
    _, p = laundry_plan()
    errs = V.validate_laundry_choice({"loads": [{"load_no": 1, "program": "Cotton"}]}, p, WASHER)
    assert errs and "not allowed" in errs[0]


def test_missing_and_duplicate_loads_rejected():
    items = [item("W", "60C", color="white"), item("D", "40C", color="dark")]
    p = L.plan(items, WASHER, 4, "normal", "medium")
    prog = p.loads[0].program
    errs = V.validate_laundry_choice({"loads": [{"load_no": 1, "program": prog}, {"load_no": 1, "program": prog}]}, p, WASHER)
    assert any("twice" in e for e in errs) and any("not covered" in e for e in errs)
    assert V.validate_laundry_choice({"_raw": "oops"}, p, WASHER)


def test_valid_choice_accepted():
    _, p = laundry_plan()
    assert V.validate_laundry_choice({"loads": [{"load_no": 1, "program": p.loads[0].allowed_programs[0]}]}, p, WASHER) == []


def test_result_check_catches_temperature_spin_and_bleach_violations():
    items, p = laundry_plan()
    l = p.loads[0]
    assert V.check_laundry_result([l], items, WASHER) == []
    assert V.check_laundry_result([l.model_copy(update={"temperature_c": 60})], items, WASHER)
    assert V.check_laundry_result([l.model_copy(update={"spin_rpm": 1400})], items, WASHER)
    assert V.check_laundry_result([l.model_copy(update={"bleach": "any"})], items, WASHER)
    assert V.check_laundry_result([l.model_copy(update={"program": "Nope"})], items, WASHER)


def test_oven_choice_validation():
    p = O.plan("pizza", 1, OVEN)
    assert V.validate_oven_choice({"mode": "microwave"}, p, OVEN)
    assert V.validate_oven_choice({"mode": "grill"}, p, OVEN)  # exists, but not suitable for pizza
    assert V.validate_oven_choice({"mode": "fan_bottom"}, p, OVEN) == []


def test_oven_result_check():
    p = O.plan("whole_chicken", 1.5, OVEN)
    assert V.check_oven_result(p.settings, "whole_chicken", OVEN) == []
    assert V.check_oven_result(p.settings.model_copy(update={"safe_internal_c": None}), "whole_chicken", OVEN)
    assert V.check_oven_result(p.settings.model_copy(update={"temperature_c": 400}), "whole_chicken", OVEN)


def test_fridge_choice_validation():
    p = F.plan(["eggs", "potato", "onion", "cheese"])
    ids = [c.id for c in p.candidates[:3]]
    assert V.validate_fridge_choice({"recipes": [{"id": i} for i in ids]}, p) == []
    assert V.validate_fridge_choice({"recipes": [{"id": "caviar_blini"}, {"id": ids[0]}, {"id": ids[1]}]}, p)
    assert V.validate_fridge_choice({"recipes": [{"id": ids[0]}] * 3}, p)


# ---------------- end-to-end through the service with a scripted LLM ----------------
def _req(items):
    return LaundryRecommendRequest(confirmed_items=items, washer_id="generic", load_kg=3)


def test_llm_good_answer_is_used(fake_llm):
    from app.services import recommend_laundry
    items, p = laundry_plan()
    fake_llm.replies = [{"loads": [{"load_no": 1, "program": "Wool / Hand wash", "explanation": "wool!"}], "summary": "s"}]
    r = recommend_laundry(_req(items))
    assert r.source == "llm" and r.result["loads"][0]["program"] == "Wool / Hand wash"
    assert r.result["loads"][0]["temperature_c"] <= 30


def test_llm_bad_then_good_uses_retry(fake_llm):
    from app.services import recommend_laundry
    items, _ = laundry_plan()
    fake_llm.replies = [{"loads": [{"load_no": 1, "program": "Cotton", "explanation": "x"}], "summary": ""},
                        {"loads": [{"load_no": 1, "program": "Wool / Hand wash", "explanation": "y"}], "summary": ""}]
    r = recommend_laundry(_req(items))
    assert r.source == "llm" and r.result["loads"][0]["explanation"] == "y"
    assert "rejected" in fake_llm.calls[1]["user"]


def test_llm_fails_validator_twice_falls_back_and_tells_user(fake_llm):
    from app.services import recommend_laundry
    items, _ = laundry_plan()
    bad = {"loads": [{"load_no": 1, "program": "Hyper Spin", "explanation": "x"}], "summary": ""}
    fake_llm.replies = [bad, bad]
    r = recommend_laundry(_req(items))
    assert r.source == "rule_fallback"
    assert any("rule-based" in a and "twice" in a for a in r.assumptions)
    assert r.result["loads"][0]["program"] in r.result["loads"][0]["allowed_programs"]


def test_llm_unavailable_falls_back(no_llm):
    from app.services import recipes as rec, recommend_oven
    from app.schemas import FridgeRecipesRequest, OvenRecommendRequest
    r = recommend_oven(OvenRecommendRequest(confirmed_dish="pizza", quantity=1, oven_id="generic"))
    assert r.source == "rule_fallback" and any("not running" in a for a in r.assumptions)
    r = rec(FridgeRecipesRequest(confirmed_ingredients=[fact("ingredient", "eggs")]))
    assert r.source == "rule_fallback"


def test_oven_llm_choice_used_with_rule_temperature(fake_llm):
    from app.services import recommend_oven
    from app.schemas import OvenRecommendRequest
    fake_llm.replies = [{"mode": "conventional", "explanation": "classic"}]
    r = recommend_oven(OvenRecommendRequest(confirmed_dish="cake", quantity=1, oven_id="generic"))
    assert r.source == "llm" and r.result["mode"] == "conventional" and r.result["temperature_c"] == 180


def test_fridge_llm_choice(fake_llm):
    from app.services import recipes as rec
    from app.schemas import FridgeRecipesRequest
    ings = [fact("ingredient", x) for x in ["eggs", "potato", "onion", "cheese"]]
    fake_llm.default = lambda user, schema: {"recipes": [{"id": i, "why": "w"} for i in
                                                         schema["properties"]["recipes"]["items"]["properties"]["id"]["enum"][:3]],
                                             "summary": "ok"}
    r = rec(FridgeRecipesRequest(confirmed_ingredients=ings))
    assert r.source == "llm" and len(r.result["recipes"]) == 3
