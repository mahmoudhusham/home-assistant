# Appliance Copilot — build spec

A local web app that tells you how to use your home appliances. You upload a photo, pick your appliance, and get exact settings with a short explanation.

Three modules share one pipeline:

| Module | Input | Output |
|---|---|---|
| Laundry | Care-label photos (+ optional garment photos), washer model, load size, soil level | How to split the loads, then for each load: program, temperature, spin, detergent dose, warnings |
| Oven | Dish name or food photo, oven model, quantity | Heating mode (top / bottom / both / fan / grill), temperature, rack level, time, preheat, doneness check |
| Fridge | Fridge photo(s) | Editable ingredient list, 3 recipe suggestions with any missing items |

Grading is on a **working app**, so reliability and a clean demo come before extra features.

---

## 1. Constraints

- **Inference runs on a CPU laptop** (i5, 8 GB RAM). No GPU at runtime.
- **Training runs on Google Colab** (free T4 GPU). Trained weights are copied into `models/`.
- Only **one LLM** is loaded at runtime, to stay inside 8 GB.
- Target response time is **≤ 15 s per request** on CPU.
- Everything runs locally. No paid APIs.

## 2. Stack

| Layer | Choice | Why |
|---|---|---|
| Backend | FastAPI (Python 3.11) | Typed endpoints, auto-generated docs at `/docs` |
| Frontend | Streamlit | One Python codebase, quick to make look clean |
| Detection models | Ultralytics **YOLO26n**, fine-tuned | Current recommended Ultralytics generation, tiny, fast on CPU, mAP metrics to report |
| Vision LLM | **`qwen3-vl:4b` via Ollama** (fallback `qwen3-vl:2b` if RAM is tight) | One model handles both image fallback and text reasoning. Requires Ollama ≥ 0.12.7 |
| Appliance knowledge | JSON profiles in `data/appliances/` | Deterministic, no hallucinated modes. Full RAG over manuals is a stretch goal |
| Packaging | Docker Compose (`api`, `ui`); Ollama runs on the host | Reproducible demo |
| Tests | pytest | Rules engine and validator must be fully tested |

## 3. Architecture

```
            Streamlit UI
                 │  (image + form fields)
                 ▼
            FastAPI backend
                 │
   ┌─────────────┼───────────────────────────┐
   ▼             ▼                           ▼
Care-label    Fridge-food            qwen3-vl (Ollama)
YOLO26n       YOLO26n                fallback: low-confidence /
(trained)     (trained)              no label / oven food photo
   └─────────────┼───────────────────────────┘
                 ▼
     Canonical facts (Pydantic models)
                 ▼
   Confidence gate ── any low-confidence item? ──► ASK THE USER
                 │                                 (confirm / correct / remove)
                 │◄────────── confirmed facts ─────────┘
                 ▼
   Rules engine  ← appliance profile JSON
   (hard constraints: max temp, no bleach,
    load separation, detergent dose, food-safety temps)
                 ▼
   qwen3-vl, structured JSON output
   (choose a program FROM THE PROFILE'S LIST + explanation)
                 ▼
   Validator: program exists in profile and respects rules?
        yes → return      no → rule-based fallback answer
                 ▼
            Settings card in UI
```

**Core principle:** the models *perceive*, the **user confirms anything uncertain**, the rules *constrain*, the LLM *chooses and explains*, and the validator *guarantees*. No recommendation is ever generated from a fact the system was unsure about and the user didn't confirm. The LLM never invents a mode the appliance does not have, and it can never break a care-label or food-safety limit.

## 4. Models

### 4.1 Care-label detector (trained, required)
- Fine-tune `yolo26n.pt` on a Roboflow Universe laundry care-symbol dataset. Candidates: `decodelaundrysymbols/care_symbols-ks36q` (MIT), `laundrymanager/laundry-symbols-wbu41` (CC BY 4.0), `laundrycoach/laundry-coach`, and the larger "Care-Labels" projects. Pick the largest one with a permissive license. Merging two datasets is allowed if their classes map cleanly.
- **Map the dataset classes onto one canonical taxonomy** in `data/care_taxonomy.json`:
  - wash: `30C, 40C, 50C, 60C, 95C, hand_wash, do_not_wash`
  - bleach: `any_bleach, non_chlorine, do_not_bleach`
  - dry: `tumble_low, tumble_normal, do_not_tumble`
  - iron: `iron_low, iron_med, iron_high, do_not_iron`
  - professional: `dry_clean, do_not_dry_clean`
  - wash modifiers: `gentle, very_gentle` (the bars under the tub)
- Colab notebook: `notebooks/train_care_labels.ipynb`. About 100 epochs, imgsz 640, early stopping.
- Save to `reports/care_labels/`: mAP50, mAP50-95, per-class AP, confusion matrix, sample predictions.

### 4.2 Fridge-food detector (trained, required)
- Fine-tune `yolo26n.pt` on the **aicook** fridge dataset (30 common ingredients, ~3,050 images, Roboflow Universe, MIT).
- Notebook: `notebooks/train_fridge.ipynb`. Same reporting under `reports/fridge/`.

### 4.3 Vision LLM (pretrained, no training)
- `qwen3-vl:4b` through the Ollama HTTP API, using **structured outputs** (`format` = JSON schema) for every call.
- Used for:
  1. Suggesting a label for items the detector misses or scores low. The VLM's answer is only a **suggestion** shown to the user for confirmation (see section 5a); it never replaces the user's confirmation.
  2. Garment photos with no readable label: suggest the colour group (white / light / dark / bright) and likely fabric. Always sent to the user for confirmation.
  3. Oven food photos: identify the dish and quantity.
  4. Choosing from the allowed options and writing the explanation.

### 4.4 Optional: MLflow
Log both training runs (params, metrics, artifacts) to a local MLflow tracking dir. Nice to have, not required.

## 5. Knowledge files (`data/`)

- `appliances/washers/*.json`: at least 3 real-style profiles plus `generic.json`. Each program has `name`, `max_temp_c`, `max_spin_rpm`, `suitable_for` (cotton / synthetics / delicates / wool / mixed), `duration_min`.
- `appliances/ovens/*.json`: at least 3 profiles plus `generic.json`. Modes: `conventional (top+bottom)`, `bottom_only`, `top_only/grill`, `fan`, `fan_grill`, `fan_bottom (pizza)`. Each mode has a temperature range and the fan-offset rule (fan ≈ 20 °C lower than conventional).
- `detergent.json`: base dose for a standard load, with multipliers for load size, soil level and water hardness. Configurable. The UI always adds "check your detergent's label".
- `food_safety.json`: minimum internal temperatures (poultry 74 °C, ground meat 71 °C, whole cuts of beef/pork/lamb 63 °C + 3 min rest, fish 63 °C). The oven card must show the right one.
- `care_taxonomy.json`: as in 4.1.
- Users can add a custom washer/oven profile from the UI (saved as JSON).

## 5a. Confidence gate: ask the user on every low-confidence event

Every perceived fact carries a `confidence` (0–1) and a `source` (`yolo` / `vlm` / `user`). A fact is **low-confidence** and must be confirmed by the user when any of these is true:

| Event | Rule |
|---|---|
| YOLO detection below threshold | `conf < 0.70` (configurable per module in `config.yaml`) |
| Two classes compete for the same box | top-2 class scores within 0.15 of each other, e.g. `30C` vs `40C` |
| Anything that came from the VLM | always. VLM self-reported confidence is not calibrated, so it is never trusted on its own |
| Garment colour/fabric estimate | always |
| Care label photo with no symbols found | ask: retake photo, or enter symbols manually |
| A required category is missing from a label | e.g. no wash symbol detected → ask the user for it rather than assuming |
| Oven: dish identified from a photo | always shown for confirmation, with the quantity |
| Fridge: item below threshold | shown in a "Not sure about these" list |
| LLM output fails the validator twice | tell the user the recommendation is rule-based and why |

How the user is asked:
- The UI shows each uncertain item **on the image, with its box highlighted in amber**, the model's best guess, its top alternatives, and buttons: **Confirm / Pick another / Remove**. Plus a manual-entry option.
- High-confidence items are listed too, already ticked, so the user can still fix them.
- The **Get settings** button stays disabled until every low-confidence item has been answered.
- Confirmed facts get `source: "user"` and `confidence: 1.0`.
- Every correction is logged to `data/feedback/corrections.jsonl` (image hash, box, model guess, user answer). This becomes extra training data for the next model version.

Safety bias: if the user skips or can't decide on a wash temperature, the rules use the **most cautious** option (lowest temperature, gentle program, no bleach), and the result card says so.

## 6. Rules engine (`app/rules/`), deterministic and fully tested

Laundry:
- Load temperature = **minimum** wash temp over every item in that load.
- Any `do_not_bleach` → no bleach for that load.
- Any `hand_wash` / `very_gentle` → delicates or wool program, low spin, mesh-bag warning.
- `do_not_wash` / `dry_clean` only → exclude the item and tell the user.
- Load splitting: group by colour (whites / lights / darks / brights), then by care class (normal / gentle / hand). Merge small groups only when that breaks no constraint.
- Detergent dose from `detergent.json`.

Oven:
- Mode and temperature must exist in the selected oven profile.
- Fan mode → apply the fan offset if the base recipe temperature is conventional.
- Always attach the food-safety internal temperature for meat, poultry and fish.

Fridge:
- Recipes may use only detected/confirmed ingredients plus a pantry-staples list (salt, oil, etc.). Anything else is listed as "missing".

## 7. API

Each module works in **two steps**: analyze, then recommend. The confirmation step for the user sits between them.

```
GET  /health
GET  /appliances?type=washer|oven
POST /appliances                         (custom profile)

POST /laundry/analyze    multipart: images[]
POST /laundry/recommend  json: confirmed_items[], washer_id, load_kg, soil, water_hardness

POST /oven/analyze       multipart: image?, dish_text?
POST /oven/recommend     json: confirmed_dish, quantity, oven_id

POST /fridge/analyze     multipart: images[]
POST /fridge/recipes     json: confirmed_ingredients[], diet?

POST /feedback           json: correction record (see 5a)
```

`/analyze` returns `detections[]`, each with `box`, `label`, `confidence`, `alternatives[]`, `source`, `needs_confirmation: bool`, `reason` (e.g. `"below_threshold"`, `"ambiguous_top2"`, `"vlm_estimate"`), plus a top-level `pending_count`.

`/recommend` **rejects with HTTP 409** if any item still has `needs_confirmation: true`. The UI can't skip the gate.

`/recommend` returns `result`, `explanation`, `warnings[]`, `source` (`llm` / `rule_fallback`), `assumptions[]` (e.g. "lowest temperature used because the user skipped item 3"), `latency_ms`.

## 8. UI (Streamlit)

- Sidebar: pick module, pick/add appliance.
- Upload → show the image **with detection boxes drawn**. This is the demo's "wow" moment.
- **Confirmation step** (section 5a): uncertain items highlighted in amber with Confirm / Pick another / Remove; a counter like "2 items need your check"; **Get settings** disabled until it reaches 0.
- Result as a clean card: big settings, explanation underneath, warnings in amber.
- A "How it works" expander showing detections → rules applied → LLM choice → validator status.

## 9. Repo layout

```
appliance-copilot/
  app/
    main.py            # FastAPI
    schemas.py         # Pydantic models
    vision/            # yolo wrappers, drawing
    llm/               # ollama client, prompts, json schemas
    rules/             # laundry.py, oven.py, fridge.py
    validator.py
  ui/streamlit_app.py
  data/                # profiles, taxonomy, detergent, food_safety
  models/              # care_labels.pt, fridge.pt (git-ignored, download script)
  notebooks/           # Colab training notebooks
  reports/             # metrics, confusion matrices
  tests/               # pytest + fixtures/ images
  docker-compose.yml
  README.md
```

## 10. Milestones (build in this order, demo-able after each)

1. **Skeleton:** FastAPI + Streamlit + Docker Compose; laundry module working with **manual symbol checkboxes** and rules only (no ML yet). Tests for the rules.
2. **Care-label model + confidence gate:** Colab training, metrics in `reports/`, wired into `/laundry/analyze` with drawn boxes, the confirmation UI, and the 409 rule on `/recommend`. Use the validation set to check the 0.70 threshold: report what share of wrong predictions it catches and how many correct ones it asks about needlessly.
3. **LLM layer:** Ollama client, structured outputs, validator, rule fallback.
4. **Oven module.**
5. **Fridge module:** training + detection + recipes.
6. **Polish:** UI card styling, "How it works" panel, README with design decisions, demo script, sample images.
7. *(Stretch)* LoRA fine-tune `Qwen3-VL-2B` on Colab (e.g. with Unsloth) on care-label image→JSON pairs, and compare it with YOLO + rules on the same test set.
8. *(Stretch)* RAG over real washer/oven PDF manuals instead of hand-written profiles.

## 11. Definition of done

- `docker compose up` + `ollama serve` → the app runs from a clean clone.
- All three modules work on the sample images in `tests/fixtures/`.
- Both trained models have their metrics in `reports/`.
- Rules and validator have pytest coverage; the LLM can never return a program missing from the profile.
- Tests prove that `/recommend` refuses unconfirmed low-confidence items, and that every rule in section 5a triggers a question.
- The README explains every design decision in section 3 and section 6.
