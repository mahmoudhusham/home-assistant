"""Every rule of spec section 5a triggers a question, and /recommend refuses unconfirmed items (HTTP 409)."""
import json

import pytest

from app import gate
from tests.conftest import G, png


def by_reason(resp):
    return {d["reason"] for d in resp["detections"] if d["needs_confirmation"]}


def label_post(api, n=1, garments=0):
    files = [("images", (f"l{i}.png", png(), "image/png")) for i in range(n)]
    files += [("garment_images", (f"g{i}.png", png(), "image/png")) for i in range(garments)]
    return api.post("/laundry/analyze", files=files)


# ---------------- gate unit rules ----------------
def test_below_threshold():
    d = gate.from_candidates("laundry", "wash", [("40C", 0.55)])
    assert d.needs_confirmation and d.reason == "below_threshold"


def test_ambiguous_top2():
    d = gate.from_candidates("laundry", "wash", [("40C", 0.82), ("30C", 0.75)])
    assert d.needs_confirmation and d.reason == "ambiguous_top2"
    assert d.alternatives[0].label == "30C"


def test_confident_clear_winner_passes():
    d = gate.from_candidates("laundry", "wash", [("40C", 0.92), ("30C", 0.40)])
    assert not d.needs_confirmation


def test_vlm_always_needs_confirmation_even_if_confident():
    d = gate.from_candidates("laundry", "wash", [("40C", 0.99)], source="vlm")
    assert d.needs_confirmation and d.reason == "vlm_estimate"
    assert gate.vlm_fact("wash", "40C", self_conf=1.0).needs_confirmation


def test_confirmation_sets_user_source_and_full_confidence():
    d = gate.confirm(gate.from_candidates("laundry", "wash", [("40C", 0.5)]), "30C")
    assert d.source == "user" and d.confidence == 1.0 and not d.needs_confirmation and d.label == "30C"


def test_threshold_is_configurable():
    from app.config import settings
    c = settings()["confidence"]["laundry"]
    old = c["threshold"]
    c["threshold"] = 0.5
    try:
        assert not gate.from_candidates("laundry", "wash", [("40C", 0.55)]).needs_confirmation
    finally:
        c["threshold"] = old


# ---------------- laundry analyze ----------------
def test_yolo_low_and_ambiguous_detections_flagged(api, detectors, no_llm):
    detectors("care", [[G([10, 10, 50, 50], ("40C", 0.82), ("30C", 0.78)),
                        G([60, 10, 100, 50], ("do_not_bleach", 0.5)),
                        G([110, 10, 150, 50], ("tumble_low", 0.95))]])
    r = label_post(api).json()
    reasons = {d["label"]: d["reason"] for d in r["detections"] if d["box"]}
    assert reasons == {"40C": "ambiguous_top2", "do_not_bleach": "below_threshold", "tumble_low": None}
    assert r["pending_count"] == len([d for d in r["detections"] if d["needs_confirmation"]])
    assert r["images"][0]["annotated_png_b64"]


def test_no_symbols_found_asks_retake_or_manual(api, detectors, no_llm):
    detectors("care", [[]])
    r = label_post(api).json()
    assert {"no_symbols", "missing_category"} <= by_reason(r)
    assert any("retake" in n for n in r["notes"])


def test_missing_required_category_asked(api, detectors, no_llm):
    detectors("care", [[G([0, 0, 20, 20], ("do_not_bleach", 0.95))]])
    r = label_post(api).json()
    wash = [d for d in r["detections"] if d["category"] == "wash"]
    assert wash and wash[0]["reason"] == "missing_category" and wash[0]["needs_confirmation"]
    assert {a["label"] for a in wash[0]["alternatives"]} >= {"30C", "40C"}


def test_vlm_fills_missing_symbol_but_still_asks(api, detectors, fake_llm):
    from app.config import settings
    detectors("care", [[G([0, 0, 20, 20], ("do_not_bleach", 0.95))]])
    fake_llm.replies = [{"symbols": [{"code": "40C", "confidence": 0.97}]}]
    settings()["laundry"]["vlm_fill_missing"] = True
    try:
        r = label_post(api).json()
    finally:
        settings()["laundry"]["vlm_fill_missing"] = False
    wash = next(d for d in r["detections"] if d["category"] == "wash")
    assert wash["label"] == "40C" and wash["source"] == "vlm" and wash["needs_confirmation"]


def test_no_detector_uses_vlm_suggestions(api, detectors, fake_llm):
    detectors("care", None)
    fake_llm.replies = [{"symbols": [{"code": "30C", "confidence": 0.9}, {"code": "do_not_tumble", "confidence": 0.9}]}]
    r = label_post(api).json()
    syms = [d for d in r["detections"] if d["category"] in ("wash", "dry")]
    assert len(syms) == 2 and all(d["needs_confirmation"] and d["reason"] == "vlm_estimate" for d in syms)


def test_garment_colour_and_fabric_always_confirmed(api, detectors, fake_llm):
    detectors("care", [[G([0, 0, 20, 20], ("40C", 0.99))]])
    fake_llm.replies = [{"color_group": "dark", "fabric": "cotton", "confidence": 0.99}]
    r = label_post(api, garments=1).json()
    cf = {d["category"]: d for d in r["detections"] if d["category"] in ("color", "fabric")}
    assert cf["color"]["label"] == "dark" and cf["color"]["reason"] == "color_estimate" and cf["color"]["needs_confirmation"]
    assert cf["fabric"]["reason"] == "fabric_estimate" and cf["fabric"]["needs_confirmation"]


# ---------------- oven / fridge analyze ----------------
def test_oven_dish_from_photo_always_confirmed(api, fake_llm):
    fake_llm.replies = [{"dish": "pizza", "alternatives": ["bread_loaf"], "quantity": 1, "confidence": 0.99}]
    r = api.post("/oven/analyze", files=[("image", ("p.png", png(), "image/png"))]).json()
    cats = {d["category"]: d for d in r["detections"]}
    assert cats["dish"]["needs_confirmation"] and cats["dish"]["reason"] == "dish_from_photo"
    assert cats["quantity"]["needs_confirmation"]


def test_oven_text_exact_match_needs_no_question(api, no_llm):
    r = api.post("/oven/analyze", data={"dish_text": "pizza"}).json()
    assert r["pending_count"] == 0 and r["detections"][0]["label"] == "pizza"


def test_oven_text_unclear_asks(api, no_llm):
    r = api.post("/oven/analyze", data={"dish_text": "something tasty"}).json()
    assert r["detections"][0]["reason"] == "dish_text_unsure"


def test_fridge_below_threshold_goes_to_not_sure(api, detectors, no_llm):
    detectors("fridge", [[G([0, 0, 40, 40], ("eggs", 0.93)), G([50, 0, 90, 40], ("milk", 0.41))]])
    r = api.post("/fridge/analyze", files=[("images", ("f.png", png(), "image/png"))]).json()
    st = {d["label"]: d["needs_confirmation"] for d in r["detections"]}
    assert st == {"eggs": False, "milk": True}


# ---------------- 409 gate on /recommend ----------------
def _unconfirmed(cat="wash", label="40C"):
    return {"id": "x1", "category": cat, "label": label, "confidence": 0.5, "source": "yolo",
            "needs_confirmation": True, "reason": "below_threshold"}


def test_laundry_recommend_409(api):
    body = {"confirmed_items": [{"item_id": "1", "facts": [_unconfirmed()]}], "washer_id": "generic"}
    r = api.post("/laundry/recommend", json=body)
    assert r.status_code == 409 and r.json()["detail"]["pending_ids"] == ["x1"]


def test_oven_recommend_409(api):
    r = api.post("/oven/recommend", json={"confirmed_dish": "pizza", "quantity": 1, "pending": [_unconfirmed("dish", "pizza")]})
    assert r.status_code == 409


def test_fridge_recipes_409(api):
    r = api.post("/fridge/recipes", json={"confirmed_ingredients": [_unconfirmed("ingredient", "milk")]})
    assert r.status_code == 409


def test_laundry_recommend_ok_after_confirmation(api, no_llm):
    f = _unconfirmed() | {"needs_confirmation": False, "source": "user", "confidence": 1.0, "reason": None}
    body = {"confirmed_items": [{"item_id": "1", "name": "Tee", "facts": [
        f, {"id": "c", "category": "color", "label": "dark", "confidence": 1, "source": "user"},
        {"id": "f", "category": "fabric", "label": "cotton", "confidence": 1, "source": "user"}]}],
        "washer_id": "bosch_serie6_wat28400", "load_kg": 3}
    r = api.post("/laundry/recommend", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "rule_fallback" and j["result"]["loads"][0]["temperature_c"] == 40
    assert {t["step"] for t in j["trace"]} >= {"Detections", "Rules applied", "LLM choice", "Validator"}


def test_skipped_wash_temperature_uses_cautious_and_says_so(api, no_llm):
    body = {"confirmed_items": [{"item_id": "1", "name": "Scarf", "facts": [
        {"id": "w", "category": "wash", "label": None, "confidence": 1, "source": "user", "skipped": True},
        {"id": "c", "category": "color", "label": "bright", "confidence": 1, "source": "user"}]}]}
    j = api.post("/laundry/recommend", json=body).json()
    l = j["result"]["loads"][0]
    assert l["temperature_c"] == 30 and l["bleach"] == "none" and l["care_class"] == "gentle"
    assert any("most cautious" in a for a in j["assumptions"])


# ---------------- misc endpoints ----------------
def test_health_and_appliances(api):
    assert api.get("/health").json()["status"] == "ok"
    assert len(api.get("/appliances?type=washer").json()) >= 4
    assert len(api.get("/appliances?type=oven").json()) >= 4


def test_custom_profile_saved(api, tmp_paths):
    body = {"id": "My Washer!", "type": "washer", "brand": "Acme", "model": "W1", "capacity_kg": 6,
            "programs": [{"name": "Daily", "max_temp_c": 40, "max_spin_rpm": 1000, "suitable_for": ["cotton"], "duration_min": 60}]}
    r = api.post("/appliances", json=body)
    assert r.status_code == 200 and r.json()["id"] == "my_washer"
    assert any(p["id"] == "my_washer" for p in api.get("/appliances?type=washer").json())
    assert api.post("/appliances", json=body | {"programs": []}).status_code == 422


def test_feedback_logged(api, tmp_paths):
    rec = {"module": "laundry", "image_sha1": "abc", "box": [1, 2, 3, 4], "category": "wash",
           "model_guess": "40C", "model_confidence": 0.6, "model_source": "yolo", "user_answer": "30C", "action": "pick_other"}
    assert api.post("/feedback", json=rec).json() == {"logged": True}
    line = json.loads((tmp_paths / "corrections.jsonl").read_text().strip())
    assert line["model_guess"] == "40C" and line["user_answer"] == "30C"


def test_unknown_washer_404(api, no_llm):
    body = {"confirmed_items": [], "washer_id": "nope"}
    assert api.post("/laundry/recommend", json=body).status_code == 404
