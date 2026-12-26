"""Appliance Copilot — Streamlit UI. Talks to the FastAPI backend at API_URL."""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.schemas import Detection  # noqa: E402
from app.vision.draw import annotate  # noqa: E402

API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
COLORS = ["white", "light", "dark", "bright"]
FABRICS = ["cotton", "synthetics", "delicates", "wool", "mixed"]
REASONS = {
    "below_threshold": "low detector confidence", "ambiguous_top2": "two symbols look alike",
    "vlm_estimate": "AI vision guess — please check", "color_estimate": "colour guessed from photo",
    "fabric_estimate": "fabric guessed from photo", "no_symbols": "no symbols found on this label",
    "missing_category": "this symbol wasn't found", "dish_from_photo": "recognised from the photo",
    "dish_text_unsure": "not sure which dish you mean", "missing_info": "please tell us",
}
SKIP, REMOVE = "— not sure —", "— remove —"

st.set_page_config(page_title="Appliance Copilot", page_icon="🏠", layout="wide")
st.markdown("""
<style>
.card{border-radius:14px;padding:18px 22px;margin:8px 0 14px;background:var(--secondary-background-color);
      border:1px solid rgba(128,128,128,.25)}
.card h3{margin:0 0 10px}
.big{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0 12px}
.big div{flex:1 1 120px;background:var(--background-color);border-radius:10px;padding:10px 14px;
         border:1px solid rgba(128,128,128,.2)}
.big b{display:block;font-size:1.45rem;line-height:1.2}
.big span{font-size:.78rem;opacity:.7;text-transform:uppercase;letter-spacing:.04em}
.warn{background:rgba(245,166,35,.15);border-left:4px solid #F5A623;padding:8px 12px;border-radius:6px;margin:6px 0}
.ok{background:rgba(34,160,90,.12);border-left:4px solid #22A05A;padding:8px 12px;border-radius:6px;margin:6px 0}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:600;margin-right:6px}
.llm{background:#22A05A;color:white}.rule{background:#F5A623;color:black}
.amber{border-left:5px solid #F5A623;padding-left:10px;margin:4px 0}
.green{border-left:5px solid #22A05A;padding-left:10px;margin:4px 0}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def api(method: str, url: str, **kw):
    try:
        r = httpx.request(method, API + url, timeout=180, **kw)
    except httpx.HTTPError as e:
        st.error(f"Backend not reachable at {API} ({e}). Start it with `uvicorn app.main:app`.")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text
        return None, (r.status_code, detail)
    return r.json(), None


@st.cache_data(ttl=30)
def meta():
    return api("GET", "/meta")[0]


@st.cache_data(ttl=10)
def profiles(kind: str):
    return api("GET", f"/appliances?type={kind}")[0] or []


def state(module: str) -> dict:
    return st.session_state.setdefault(module, {"analysis": None, "answers": {}, "files": [], "result": None,
                                                "manual": {}})


def nice(label: str | None, category: str = "") -> str:
    if label is None:
        return "?"
    m = meta()
    if category == "dish" and label in m["dishes"]:
        return m["dishes"][label]["name"]
    return m["taxonomy"]["display"].get(label, label.replace("_", " ").capitalize())


def options_for(det: dict) -> list[str]:
    m = meta()
    cat = det["category"]
    if cat in m["taxonomy"]["categories"]:
        base = m["taxonomy"]["categories"][cat]
    else:
        base = {"color": COLORS, "fabric": FABRICS, "dish": list(m["dishes"]), "ingredient": m["ingredients"]}.get(cat, [])
    first = [det["label"]] if det["label"] else []
    alts = [a["label"] for a in det["alternatives"] if a["label"] != det["label"]]
    return list(dict.fromkeys(first + alts + list(base)))


def answer(module: str, det: dict, label, action: str):
    s = state(module)
    s["answers"][det["id"]] = {"label": label, "action": action}
    s["result"] = None
    img = s["analysis"]["images"][det["image_index"]]["sha1"] if s["analysis"]["images"] else None
    api("POST", "/feedback", json={"module": module, "image_sha1": img, "box": det["box"], "category": det["category"],
                                   "model_guess": det["label"], "model_confidence": det["confidence"],
                                   "model_source": det["source"], "user_answer": label, "action": action})


def resolved_facts(module: str) -> list[dict]:
    """Detections after the user's answers: confirmed facts get source=user, confidence=1.0; removed are dropped."""
    s = state(module)
    out = []
    for d in s["analysis"]["detections"]:
        a = s["answers"].get(d["id"])
        if a is None:
            out.append(d)
        elif a["action"] == "remove":
            continue
        else:
            out.append(d | {"label": a["label"], "source": "user", "confidence": 1.0, "needs_confirmation": False,
                            "reason": None, "skipped": a["label"] is None})
    for img_idx, syms in s["manual"].items():
        for sym in syms:
            cat = next(c for c, v in meta()["taxonomy"]["categories"].items() if sym in v)
            out.append({"id": f"m{img_idx}_{sym}", "image_index": int(img_idx), "category": cat, "label": sym,
                        "confidence": 1.0, "source": "user", "needs_confirmation": False, "alternatives": []})
    return out


def pending_count(module: str) -> int:
    return sum(1 for d in resolved_facts(module) if d["needs_confirmation"])


def show_image(module: str, idx: int, caption: str):
    s = state(module)
    facts = [Detection(**f) for f in resolved_facts(module) if f.get("image_index", 0) == idx and f.get("box")]
    try:
        png = annotate(s["files"][idx], facts)  # redrawn so confirmed boxes turn green
        st.image(base64.b64decode(png), caption=caption, use_container_width=True)
    except Exception:
        b64 = s["analysis"]["images"][idx]["annotated_png_b64"]
        st.image(base64.b64decode(b64), caption=caption, use_container_width=True)


def review_detection(module: str, d: dict, n: int, allow_skip: bool = False):
    """One row of the confirmation step: Confirm / Pick another / Remove (+ Not sure)."""
    s = state(module)
    a = s["answers"].get(d["id"])
    cat = d["category"]
    if d["needs_confirmation"] and a is None:
        st.markdown(f"<div class='amber'><b>#{n} {cat.capitalize()}:</b> {nice(d['label'], cat)} "
                    f"<small>({d['confidence']:.2f} · {d['source']} · {REASONS.get(d['reason'], d['reason'])})</small></div>",
                    unsafe_allow_html=True)
        opts = options_for(d) + ([SKIP] if allow_skip else [])
        pick = st.selectbox("Answer", opts, key=f"sel_{d['id']}", label_visibility="collapsed",
                            format_func=lambda x: x if x == SKIP else nice(x, cat))
        c2, c3, c4 = st.columns(3)
        if c2.button("✓ Confirm", key=f"ok_{d['id']}", disabled=d["label"] is None, use_container_width=True):
            answer(module, d, d["label"], "confirm"); st.rerun()
        if c3.button("Pick another", key=f"pk_{d['id']}", use_container_width=True):
            answer(module, d, None if pick == SKIP else pick, "skip" if pick == SKIP else "pick_other"); st.rerun()
        if c4.button("✕ Remove", key=f"rm_{d['id']}", use_container_width=True):
            answer(module, d, None, "remove"); st.rerun()
    else:
        label = a["label"] if a else d["label"]
        if a and a["action"] == "remove":
            txt, cls = f"<s>{nice(d['label'], cat)}</s> removed", "amber"
        else:
            txt, cls = nice(label, cat) if label else "not sure → cautious default", "green"
        c1, c2 = st.columns([5, 1])
        who = "you" if a else "{:.2f} · {}".format(d["confidence"], d["source"])
        c1.markdown(f"<div class='{cls}'>☑ <b>#{n} {cat.capitalize()}:</b> {txt} <small>({who})</small></div>",
                    unsafe_allow_html=True)
        if c2.button("Change", key=f"ch_{d['id']}"):
            s["answers"].pop(d["id"], None)
            s["analysis"]["detections"] = [x | ({"needs_confirmation": True, "reason": x["reason"] or "missing_info"}
                                                if x["id"] == d["id"] else {}) for x in s["analysis"]["detections"]]
            st.rerun()


def badge(res: dict) -> str:
    return ("<span class='badge llm'>AI-chosen · validated</span>" if res["source"] == "llm"
            else "<span class='badge rule'>Rule-based</span>") + f"<small>{res['latency_ms'] / 1000:.1f} s</small>"


def tiles(pairs: list[tuple[str, str]]) -> str:
    return "<div class='big'>" + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in pairs) + "</div>"


def notes_block(res: dict):
    for w in res.get("warnings", []):
        st.markdown(f"<div class='warn'>⚠️ {w}</div>", unsafe_allow_html=True)
    for a in res.get("assumptions", []):
        st.markdown(f"<div class='warn'>ℹ️ {a}</div>", unsafe_allow_html=True)


def how_it_works(res: dict, module: str):
    with st.expander("How it works"):
        facts = resolved_facts(module) if state(module)["analysis"] else []
        if facts:
            st.caption("Facts used: " + ", ".join(f"{nice(f['label'], f['category'])} ({f['source']})"
                                                  for f in facts if f.get("label")))
        for t in res.get("trace", []):
            st.markdown(f"**{t['step']}** — {t['detail']}")


def gate_bar(module: str, button: str) -> bool:
    n = pending_count(module)
    if n:
        st.markdown(f"<div class='warn'><b>{n} item{'s' if n > 1 else ''} need{'s' if n == 1 else ''} your check</b> "
                    f"— {button} unlocks when every amber item is answered.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='ok'>Everything confirmed.</div>", unsafe_allow_html=True)
    return st.button(button, type="primary", disabled=n > 0, use_container_width=True)


def reset(module: str):
    st.session_state.pop(module, None)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🏠 Appliance Copilot")
module = st.sidebar.radio("Module", ["Laundry", "Oven", "Fridge"], horizontal=True).lower()
health, _ = api("GET", "/health")
appliance_id = None
if module in ("laundry", "oven"):
    kind = "washer" if module == "laundry" else "oven"
    profs = profiles(kind)
    appliance_id = st.sidebar.selectbox(f"Your {kind}", [p["id"] for p in profs],
                                        format_func=lambda i: next(f"{p['brand']} {p['model']}" + (" (custom)" if p.get("custom") else "")
                                                                   for p in profs if p["id"] == i))
    with st.sidebar.expander(f"Add a custom {kind}"):
        template = next(p for p in profs if p["id"] == "generic")
        template = {k: v for k, v in template.items() if k != "custom"} | {"id": f"my_{kind}", "brand": "My", "model": kind}
        txt = st.text_area("Profile JSON (edit programs/modes)", json.dumps(template, indent=1), height=260)
        if st.button("Save profile"):
            try:
                body = json.loads(txt)
                res, err = api("POST", "/appliances", json=body)
                if err:
                    st.error(err[1])
                else:
                    st.success(f"Saved as '{res['id']}'")
                    profiles.clear()
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
st.sidebar.divider()
if health:
    st.sidebar.caption(f"LLM `{health['llm']['model']}`: {'🟢 ready' if health['llm']['available'] else '🟠 offline (rule-based answers)'}")
    st.sidebar.caption(f"Care-label model: {'🟢' if health['models']['care_labels'] else '🟠 missing (AI vision fallback)'} · "
                       f"Fridge model: {'🟢' if health['models']['fridge'] else '🟠 missing (AI vision fallback)'}")
if st.sidebar.button("Start over"):
    reset(module); st.rerun()

# ------------------------------------------------------------------ LAUNDRY
if module == "laundry":
    st.title("👕 Laundry")
    st.caption("Upload one care-label photo per garment. Add a photo of the garment itself so we can suggest its colour group.")
    s = state("laundry")
    with st.form("laundry_up"):
        labels = st.file_uploader("Care-label photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        garments = st.file_uploader("Garment photos (optional, same order as labels)", type=["jpg", "jpeg", "png", "webp"],
                                    accept_multiple_files=True)
        go = st.form_submit_button("Analyze labels", type="primary")
    if st.button("…or enter symbols manually (no photo)"):
        s.update(analysis={"module": "laundry", "images": [], "detections": [], "pending_count": 0, "notes": []},
                 files=[], answers={}, manual={"0": []}, result=None)
    if go and labels:
        files = [("images", (f.name, f.getvalue(), f.type)) for f in labels]
        files += [("garment_images", (f.name, f.getvalue(), f.type)) for f in (garments or [])]
        with st.spinner("Reading the labels…"):
            res, err = api("POST", "/laundry/analyze", files=files)
        if err:
            st.error(err[1])
        else:
            s.update(analysis=res, files=[f.getvalue() for f in labels], answers={}, manual={}, result=None)

    if s["analysis"]:
        a = s["analysis"]
        for n in a.get("notes", []):
            st.markdown(f"<div class='warn'>{n}</div>", unsafe_allow_html=True)
        n_items = max(len(a["images"]), len(s["manual"]) or 0, 1)
        names = s.setdefault("names", {})
        all_syms = [x for c in meta()["taxonomy"]["categories"].values() for x in c]
        st.subheader("Check what we found")
        k = 0
        for i in range(n_items):
            with st.container(border=True):
                cols = st.columns([1, 1.4]) if a["images"] else [None, st.container()]
                if a["images"]:
                    with cols[0]:
                        show_image("laundry", i, f"Label {i + 1}")
                with cols[1]:
                    names[i] = st.text_input("Item name", names.get(i, f"Item {i + 1}"), key=f"nm{i}")
                    for d in [d for d in a["detections"] if d["image_index"] == i]:
                        k += 1
                        review_detection("laundry", d, k, allow_skip=d["category"] in ("wash", "color", "fabric", "label"))
                    nosym = any(d["reason"] == "no_symbols" for d in a["detections"] if d["image_index"] == i)
                    with st.expander("Enter / add symbols manually", expanded=nosym or not a["images"]):
                        s["manual"][str(i)] = st.multiselect("Symbols on this label", all_syms,
                                                             default=s["manual"].get(str(i), []),
                                                             format_func=lambda x: nice(x), key=f"man{i}")
                        if not a["images"]:
                            c1, c2 = st.columns(2)
                            s.setdefault("manual_cf", {})[i] = (
                                c1.selectbox("Colour", COLORS, key=f"mc{i}"), c2.selectbox("Fabric", FABRICS, key=f"mf{i}"))
        if not a["images"] and st.button("+ Add another item"):
            s["manual"][str(len(s["manual"]))] = []; st.rerun()

        st.subheader("Your load")
        c1, c2, c3 = st.columns(3)
        load_kg = c1.slider("Total laundry (kg)", 1.0, 12.0, 4.5, 0.5)
        soil = c2.select_slider("How dirty", ["light", "normal", "heavy"], "normal")
        hard = c3.select_slider("Water hardness", ["soft", "medium", "hard"], "medium")
        if gate_bar("laundry", "Get settings"):
            facts = resolved_facts("laundry")
            items = []
            for i in range(n_items):
                f = [x for x in facts if x.get("image_index", 0) == i and x["category"] != "label"]
                if not a["images"]:
                    col, fab = s.get("manual_cf", {}).get(i, ("light", "mixed"))
                    f += [{"id": f"c{i}", "image_index": i, "category": "color", "label": col, "confidence": 1, "source": "user"},
                          {"id": f"f{i}", "image_index": i, "category": "fabric", "label": fab, "confidence": 1, "source": "user"}]
                items.append({"item_id": str(i), "name": names.get(i, f"Item {i + 1}"), "facts": f})
            with st.spinner("Working out your loads…"):
                res, err = api("POST", "/laundry/recommend", json={"confirmed_items": items, "washer_id": appliance_id,
                                                                    "load_kg": load_kg, "soil": soil, "water_hardness": hard})
            s["result"] = res if not err else None
            if err:
                st.error(f"{err[0]}: {err[1]}")

    res = s["result"]
    if res:
        st.subheader("Your settings")
        st.markdown(badge(res) + f" &nbsp; {res['explanation']}", unsafe_allow_html=True)
        for l in res["result"]["loads"]:
            bleach = {"none": "No bleach", "oxygen_only": "Oxygen only", "any": "Allowed"}[l["bleach"]]
            st.markdown(f"<div class='card'><h3>Load {l['load_no']} · {l['color_group']} · {l['care_class']} care</h3>"
                        + tiles([("Program", l["program"]), ("Temperature", f"{l['temperature_c']} °C"),
                                 ("Spin", f"{l['spin_rpm']} rpm"), ("Detergent", f"~{l['detergent_ml']} ml"),
                                 ("Bleach", bleach), ("Dryer", l["tumble_dry"])])
                        + f"<p><b>Items:</b> {', '.join(l['items'])} · about {l['duration_min']} min</p>"
                        + f"<p>{l['explanation']}</p>"
                        + "".join(f"<div class='warn'>⚠️ {w}</div>" for w in l["warnings"]) + "</div>",
                        unsafe_allow_html=True)
        for e in res["result"]["excluded"]:
            st.markdown(f"<div class='warn'>🚫 <b>{e['item']}</b>: {e['reason']}</div>", unsafe_allow_html=True)
        notes_block(res)
        how_it_works(res, "laundry")

# ------------------------------------------------------------------ OVEN
elif module == "oven":
    st.title("🍗 Oven")
    s = state("oven")
    dish_meta = meta()["dishes"]
    with st.form("oven_up"):
        c1, c2 = st.columns(2)
        text = c1.text_input("What are you cooking?", placeholder="e.g. roast chicken, pizza, salmon")
        photo = c2.file_uploader("…or a photo of the food", type=["jpg", "jpeg", "png", "webp"])
        go = st.form_submit_button("Identify dish", type="primary")
    if go and (text or photo):
        with st.spinner("Identifying the dish…"):
            res, err = api("POST", "/oven/analyze", data={"dish_text": text} if text else {},
                           files=[("image", (photo.name, photo.getvalue(), photo.type))] if photo and not text else None)
        if err:
            st.error(err[1])
        else:
            s.update(analysis=res, files=[photo.getvalue()] if photo and not text else [], answers={}, manual={}, result=None)

    if s["analysis"]:
        a = s["analysis"]
        for n in a.get("notes", []):
            st.markdown(f"<div class='warn'>{n}</div>", unsafe_allow_html=True)
        cols = st.columns([1, 1.4]) if a["images"] else [None, st.container()]
        if a["images"]:
            with cols[0]:
                show_image("oven", 0, "Your dish")
        with cols[1]:
            dish_det = next(d for d in a["detections"] if d["category"] == "dish")
            review_detection("oven", dish_det, 1)
            facts = {f["category"]: f for f in resolved_facts("oven")}
            dish_id = facts.get("dish", {}).get("label")
            qdet = next((d for d in a["detections"] if d["category"] == "quantity"), None)
            unit = dish_meta.get(dish_id, {}).get("unit", "")
            default_q = float(dish_meta.get(dish_id, {}).get("base_quantity", 1))
            if qdet and qdet["label"]:
                try:
                    default_q = float(qdet["label"])
                except ValueError:
                    pass
            qty = st.number_input(f"Quantity ({unit or 'units'})" + (" — estimated from the photo, please check" if qdet else ""),
                                  0.1, 50.0, default_q, 0.1 if unit == "kg" else 1.0)
        if qdet:  # quantity from a photo is confirmed by the user editing/accepting the number above
            s["answers"][qdet["id"]] = {"label": str(qty), "action": "confirm"}
        if gate_bar("oven", "Get settings") and dish_id:
            pend = [d for d in resolved_facts("oven")]
            with st.spinner("Choosing the best mode…"):
                res, err = api("POST", "/oven/recommend", json={"confirmed_dish": dish_id, "quantity": qty,
                                                                 "oven_id": appliance_id, "pending": pend})
            s["result"] = res if not err else None
            if err:
                st.error(f"{err[0]}: {err[1]}")

    res = s["result"]
    if res:
        r = res["result"]
        st.subheader("Your settings")
        st.markdown(badge(res), unsafe_allow_html=True)
        safe = (f"<div class='ok'>🌡️ <b>Safe when the centre reaches {r['safe_internal_c']} °C</b>"
                + (f" — then rest {r['rest_min']} min" if r["rest_min"] else "") + "</div>") if r["safe_internal_c"] else ""
        st.markdown(f"<div class='card'><h3>{r['dish']} · {r['quantity']:g} {r['unit']}</h3>"
                    + tiles([("Mode", r["mode_name"]), ("Temperature", f"{r['temperature_c']} °C"),
                             ("Rack", f"Level {r['rack_level']} (from bottom)"), ("Time", f"~{r['time_min']} min"),
                             ("Preheat", "Yes" if r["preheat"] else "No")])
                    + f"<p>{res['explanation']}</p><p><b>Doneness check:</b> {r['doneness']}</p>{safe}</div>",
                    unsafe_allow_html=True)
        notes_block(res)
        how_it_works(res, "oven")

# ------------------------------------------------------------------ FRIDGE
else:
    st.title("🥕 Fridge")
    s = state("fridge")
    with st.form("fridge_up"):
        photos = st.file_uploader("Fridge photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        go = st.form_submit_button("Find ingredients", type="primary")
    if st.button("…or type ingredients (no photo)"):
        s.update(analysis={"module": "fridge", "images": [], "detections": [], "pending_count": 0, "notes": []},
                 files=[], answers={}, manual={}, result=None)
    if go and photos:
        with st.spinner("Looking in your fridge…"):
            res, err = api("POST", "/fridge/analyze", files=[("images", (f.name, f.getvalue(), f.type)) for f in photos])
        if err:
            st.error(err[1])
        else:
            s.update(analysis=res, files=[f.getvalue() for f in photos], answers={}, manual={}, result=None)

    if s["analysis"]:
        a = s["analysis"]
        for n in a.get("notes", []):
            st.markdown(f"<div class='warn'>{n}</div>", unsafe_allow_html=True)
        if a["images"]:
            cols = st.columns(min(3, len(a["images"])))
            for i in range(len(a["images"])):
                with cols[i % len(cols)]:
                    show_image("fridge", i, f"Photo {i + 1}")
        sure = [d for d in a["detections"] if not d["needs_confirmation"]]
        unsure = [d for d in a["detections"] if d["needs_confirmation"]]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Found")
            for n, d in enumerate(sure, 1):
                review_detection("fridge", d, n)
            if not sure:
                st.caption("Nothing confidently detected.")
        with c2:
            st.subheader("Not sure about these")
            for n, d in enumerate(unsure, len(sure) + 1):
                review_detection("fridge", d, n)
            if not unsure:
                st.caption("Nothing to check.")
        extra = st.multiselect("Add ingredients by hand", meta()["ingredients"] +
                               ["rice", "pasta", "yogurt", "pepper_bell", "zucchini", "lemon"],
                               format_func=lambda x: x.replace("_", " "))
        diet = st.selectbox("Diet", ["none", "vegetarian", "vegan"])
        if gate_bar("fridge", "Get recipes"):
            facts = [f for f in resolved_facts("fridge") if f["category"] == "ingredient"]
            facts += [{"id": f"x{n}", "category": "ingredient", "label": e, "confidence": 1, "source": "user"}
                      for n, e in enumerate(extra)]
            with st.spinner("Finding recipes…"):
                res, err = api("POST", "/fridge/recipes", json={"confirmed_ingredients": facts,
                                                                 "diet": None if diet == "none" else diet})
            s["result"] = res if not err else None
            if err:
                st.error(f"{err[0]}: {err[1]}")

    res = s["result"]
    if res:
        st.subheader("Ideas")
        st.markdown(badge(res) + f" &nbsp; {res['explanation']}", unsafe_allow_html=True)
        st.caption("Ingredients: " + ", ".join(i.replace("_", " ") for i in res["result"]["ingredients"]))
        cols = st.columns(max(1, len(res["result"]["recipes"])))
        for c, rcp in zip(cols, res["result"]["recipes"]):
            with c:
                miss = ("".join(f"<div class='warn'>🛒 missing: {m.replace('_', ' ')}</div>" for m in rcp["missing"])
                        or "<div class='ok'>You have everything</div>")
                st.markdown(f"<div class='card'><h3>{rcp['name']}</h3><small>⏱ {rcp['time_min']} min</small>"
                            f"<p>✅ {', '.join(u.replace('_', ' ') for u in rcp['uses'])}</p>{miss}"
                            f"<p>{rcp['steps']}</p><p><i>{rcp['why']}</i></p></div>", unsafe_allow_html=True)
        st.caption("Pantry staples assumed: " + ", ".join(p.replace("_", " ") for p in res["result"]["pantry_staples"]))
        notes_block(res)
        how_it_works(res, "fridge")
