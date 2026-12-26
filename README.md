# Appliance Copilot

A local web app that tells you how to use your home appliances. Upload a photo, pick your appliance, get exact
settings with a short explanation.

| Module | Input | Output |
|---|---|---|
| **Laundry** | Care-label photos (+ optional garment photos), washer, load size, soil, water hardness | Load split; per load: program, temperature, spin, detergent dose, bleach, dryer, warnings |
| **Oven** | Dish name or food photo, oven, quantity | Heating mode, temperature, rack level, time, preheat, doneness check, safe internal temperature |
| **Fridge** | Fridge photo(s) | Editable ingredient list, 3 recipes with missing items |

Everything runs locally on a CPU laptop (i5, 8 GB). No paid APIs.

---

## Pictures

**1. It reads the care label and asks you to confirm anything it is unsure about**

![Care-label symbols detected and confirmed](docs/pictures/check.png)

**2. You get exact settings for your washing machine**

![Recommended washing settings for a navy T-shirt](docs/pictures/settings.png)

**The detector on a real label photo**

![Detected symbols on a real care label](reports/care_labels/samples/pred_0.jpg)

The first two pictures use the drawn sample label in `tests/fixtures`.

## Run it start to finish (Windows, no Docker)

1. Install Python packages once: `pip install -r requirements.txt`
2. Make sure Ollama is running (tray icon, or `ollama serve`) and the model is present: `ollama pull qwen3.5:4b`
3. Terminal 1 — backend: `uvicorn app.main:app --port 8000` (wait for "Application startup complete")
4. Terminal 2 — UI: `streamlit run ui/streamlit_app.py` → opens http://localhost:8501
   (if 8501 is busy: `streamlit run ui/streamlit_app.py --server.port 8510`)
5. In the sidebar check: LLM ready, care-label model loaded. The first photo after start takes ~30 s (model load);
   after that ~0.1–0.3 s.
6. Follow the demo script below. Stop with Ctrl+C in both terminals.

## Quick start

**Prerequisites:** [Ollama](https://ollama.com) ≥ 0.12.7 and one vision model:

```powershell
ollama pull qwen3.5:4b
```

**Option A – Docker** (from a clean clone):

```powershell
ollama serve
```
```powershell
docker compose up --build
```

UI: http://localhost:8501 · API + interactive docs: http://localhost:8000/docs

**Option B – plain Python 3.11+:**

```powershell
pip install -r requirements.txt
```
```powershell
uvicorn app.main:app --port 8000
```
```powershell
streamlit run ui/streamlit_app.py
```

**Trained detectors.** Weights are git-ignored. Run the two Colab notebooks (below), download the
`*_export.zip` each produces, and install them:

```powershell
python scripts/install_models.py care_labels_export.zip fridge_export.zip
```

Without weights the app still works: the vision LLM suggests labels/ingredients and the user confirms every one
of them (slower, see *Performance*). The sidebar shows which path is active.

**Tests:**

```powershell
python -m pytest --cov=app
```

---

## Architecture

```
            Streamlit UI  (ui/streamlit_app.py)
                 │  image + form fields
                 ▼
            FastAPI backend  (app/main.py → app/services.py)
                 │
   ┌─────────────┼───────────────────────────┐
   ▼             ▼                           ▼
Care-label    Fridge-food            qwen3.5:4b vision LLM (Ollama)
YOLO26n       YOLO26n                fallback: detector missing / no symbol /
(app/vision)  (app/vision)           missing category / garment colour / oven photo
   └─────────────┼───────────────────────────┘
                 ▼
     Canonical facts — Detection (app/schemas.py): label, confidence, source, alternatives
                 ▼
   Confidence gate (app/gate.py) ── low confidence? ──► ASK THE USER (Confirm / Pick another / Remove)
                 │◄──────────── confirmed facts (source=user, confidence=1.0) ──┘
                 ▼
   Rules engine (app/rules/)  ← appliance profile JSON (data/appliances/)
                 ▼
   LLM: choose FROM the rule-approved list + explain (app/llm/, JSON-schema enum)
                 ▼
   Validator (app/validator.py): exists in profile? respects every rule?
        yes → return              no (twice) → rule-based answer + "why" note
                 ▼
            Settings card + "How it works" trace
```

### Design decisions (spec §3)

1. **Models perceive, they never decide.** YOLO and the VLM only output *facts* (`Detection`). Every fact
   carries `confidence` and `source` (`yolo` / `vlm` / `user` / `text`). Settings are never computed directly from a
   model output.

2. **The user confirms anything uncertain — enforced server-side.** `app/gate.py` decides `needs_confirmation`,
   not the model. Each `/recommend` endpoint receives the facts back and returns **HTTP 409** if any is still
   unconfirmed, so a buggy or malicious client can't skip the gate. The UI keeps *Get settings* disabled until the
   counter reaches 0. The gate fires on (all tested in `tests/test_gate_api.py`):

   | Event | Rule |
   |---|---|
   | YOLO below threshold | `conf < 0.70` (per module in `config.yaml`) → `below_threshold` |
   | Two classes compete for one box | top-2 within 0.15 → `ambiguous_top2` |
   | Anything from the VLM | always → `vlm_estimate` (VLM confidence is not calibrated) |
   | Garment colour / fabric | always → `color_estimate` / `fabric_estimate`, or asked directly if there is no garment photo |
   | Label with no symbols | `no_symbols` → retake or enter manually |
   | Required category missing | `missing_category` (e.g. no wash symbol); a VLM guess may pre-fill it but still needs confirmation |
   | Oven dish from a photo | always, with the estimated quantity |
   | Oven dish text unclear | fuzzy match < 0.85 → `dish_text_unsure` |
   | Fridge item below threshold | shown under "Not sure about these" |
   | LLM fails the validator twice | rule-based answer, and the card says so and why |

   *YOLO26 is NMS-free and reports a single class per box*, so "two classes competing" is recovered by predicting
   with a 0.10 floor and clustering overlapping boxes of different classes (IoU ≥ 0.55) into one ranked candidate
   list (`app/vision/detector.py`).

   Every answer is logged to `data/feedback/corrections.jsonl` (image SHA-1, box, model guess, confidence, user
   answer, action) — ready to be turned into extra training data.

3. **Safety bias.** If the user answers "not sure" for a wash temperature, the item gets the most cautious
   setting (30 °C, gentle, no bleach) and the card lists that assumption. Unknown colour → washed alone. Unknown dryer
   symbol → line dry.

4. **Rules constrain** (deterministic, see below). They also produce the *allowed options*: programs for each load,
   heating modes for a dish, candidate recipes.

5. **The LLM chooses and explains — only from the allowed list.** The JSON schema passed to Ollama's
   structured-output `format` turns the allowed options into an `enum`, so the model physically cannot emit
   another program/mode/recipe id. Free-text fields have a grammar-enforced `maxLength` (this also stops the
   repetition loops small models fall into on CPU). Temperatures, spin, doses and food-safety values are *not* chosen
   by the LLM — they come from the rules for whichever option it picks.

6. **The validator guarantees.** `validate_*_choice` checks the raw LLM answer (option exists on the appliance,
   is in the allowed set, every load covered once). `check_*_result` re-checks the final settings against hard limits
   (temperature ≤ care label and program max, spin ≤ program and care cap, bleach not looser than any label,
   excluded items absent, oven temperature in mode range, correct safe internal temperature, recipes use only
   confirmed ingredients + staples). It runs on LLM *and* rule answers. A rejected answer is retried once with the
   errors fed back; a second failure falls back to the rule choice and tells the user.

7. **Graceful degradation.** Ollama down → rule-based answers (card says so). Detector weights missing → VLM
   suggestions, all confirmed. Both missing → manual entry. The app never blocks the demo.

8. **One LLM at runtime.** `qwen3.5:4b` (vision-capable successor of `qwen3-vl:4b`, already installed here) does
   perception fallback *and* choosing/explaining. Override with `OLLAMA_MODEL=qwen3-vl:4b` to follow the spec
   literally. Thinking is disabled (`think: false`), temperature 0.

9. **Knowledge as JSON, not hallucination.** Appliance profiles, the care taxonomy, detergent rules, food-safety
   temperatures, dishes and recipes live in `data/`. Users can add a custom washer/oven from the sidebar
   (validated by Pydantic and saved under `data/appliances/custom/`).

### Rules engine (spec §6) — `app/rules/`, unit-tested

**Laundry** (`laundry.py`)
- Load temperature = **minimum** wash temperature of its items; program temperature = min(load, program max).
- Any `do_not_bleach` → no bleach for that load; any `non_chlorine` → oxygen bleach only; no bleach symbol → no bleach.
- `hand_wash` / `very_gentle` / wool → *hand* care: wool or delicates program, spin ≤ 600 rpm, mesh-bag warning.
  `gentle` / delicates → gentle care, spin ≤ 800 rpm.
- `do_not_wash`, or `dry_clean` with no wash symbol → excluded with the reason.
- Load splitting: group by colour (white / light / dark / bright), then by care class (normal / gentle / hand).
  A group with fewer than 3 items may merge into a compatible one only if **no constraint breaks**: compatible
  colours (same, or white+light), temperature gap ≤ 20 °C, care classes adjacent (hand never shares a drum with
  normal), and the merged load takes the strictest care, lowest temperature and strictest bleach.
- Detergent: `base × (kg / 4.5) × soil × water hardness × care`, clamped 35–150 ml, rounded to 5 ml, from
  `data/detergent.json`. The card always says "check your detergent's label".
- Rule fallback program choice: reaches the load temperature, everyday (not quick/bedding/allergy...), made for the
  fabric, closest max temperature.

**Oven** (`oven.py`)
- Candidate modes = the dish's preferred modes that **exist on the selected oven** and whose range contains the
  temperature; if none, any mode of the oven that fits.
- Dish temperatures are conventional; every fan mode runs **20 °C lower** (`fan_offset_c` in the profile).
- Food-safety minimum internal temperature always attached for poultry 74 °C, ground meat 71 °C, whole cuts
  63 °C + 3 min rest, fish 63 °C (plus egg dishes / leftovers), from `data/food_safety.json`.
- Time = base + per-unit × (quantity − base quantity), never below 60 % of base. Rack clamped to the oven's levels.

**Fridge** (`fridge.py`)
- Recipes may only use confirmed ingredients + pantry staples (`config.yaml`); everything else is listed as missing.
- Specific covers generic (chicken breast satisfies "chicken").
- Ranked by fewest missing, then most used; optional vegetarian/vegan filter; top 5 go to the LLM, which picks 3.

---

## Models

| Model | Where | Notes |
|---|---|---|
| Care-label detector | `notebooks/train_care_labels.ipynb` → `models/care_labels.pt`, `reports/care_labels/` | YOLO26n fine-tuned on Roboflow Universe laundry-symbol sets; class names mapped onto `data/care_taxonomy.json` (mapping report saved); 100 epochs, imgsz 640, patience 20, no horizontal flip |
| Fridge detector | `notebooks/train_fridge.ipynb` → `models/fridge.pt`, `reports/fridge/` | YOLO26n fine-tuned on aicook (30 ingredients) |
| Vision LLM | Ollama `qwen3.5:4b` | No training |

Each notebook writes `metrics.json` (mAP50, mAP50-95, precision, recall, per-class AP), the confusion matrix,
PR/F1 curves, training curves, sample predictions, an optional MLflow run, and the **gate check**
(`scripts/threshold_analysis.py`): on the validation set it applies the exact app gate and reports which share of
*wrong* predictions the 0.70 threshold sends to the user and which share of *correct* ones it asks about needlessly,
with a sweep plot `threshold_sweep.png` to justify (or retune) the threshold in `config.yaml`.

Regenerate the notebooks after changing the taxonomy: `python scripts/build_notebooks.py`.

### Shipped care-label model — results and known limitation

Trained 100 epochs on `decodelaundrysymbols/care_symbols-ks36q` + `laundrycoach/laundry-coach` (test split):

| mAP50 | mAP50-95 | Precision | Recall | Gate @ 0.70: wrong predictions caught | Gate: correct ones asked needlessly |
|---|---|---|---|---|---|
| 0.47 | 0.34 | 0.63 | 0.43 | 77 % | 29 % |

The first-run class map did not know these datasets' `DN_*` ("do not") naming, so the shipped model never saw
*do not wash / bleach / tumble / iron / dry clean* (see `reports/care_labels/class_mapping.json`). The map is fixed
in `data/care_taxonomy.json` (re-running the notebook trains them). To stay safe with the current weights:
- `bleach` and `dry` are **required categories** (`config.yaml`): if the detector finds none, the user is asked.
- A dryer answer of "not sure" becomes **line dry**; an unknown bleach answer becomes **no bleach**.
- Missing categories are asked directly instead of calling the slow VLM (`vlm_fill_missing: false`); the VLM still
  reads the label when the detector finds nothing at all.

---

## Performance (i5 CPU, 8 GB, measured)

| Step | Time |
|---|---|
| Rules + validator | < 50 ms |
| YOLO26n detection | well under 1 s per image (nano model) |
| LLM choose + explain (text only) | ~11–15 s per oven dish; ~20–35 s for 3 laundry loads or 3 recipes (output tokens dominate; ~7 tokens/s) |
| VLM perception fallback (no trained detector) | ~17–45 s per photo |

The ≤ 15 s target is met for detection + rules and for single-answer LLM calls; multi-load explanations and the
VLM fallback exceed it on this CPU. Knobs in `config.yaml`: `max_image_side`, `num_predict`, and the `maxLength` caps
in `app/llm/prompts.py`. A faster machine or GPU brings everything under 15 s; if the LLM is slower than
`timeout_s`, the app answers with rules instead of hanging.

---

## Demo script (≈ 5 min)

1. **Health** — sidebar shows LLM ready and which detectors are loaded.
2. **Laundry** — upload `tests/fixtures/label_cotton_tee.png`, `label_wool_jumper.png`, `label_white_shirt.png`,
   `label_dry_clean_blazer.png` and the three `garment_*.png` (same order). Boxes appear on the labels; amber items
   show the model's guess, alternatives and *Confirm / Pick another / Remove*. *Get settings* stays disabled while
   the counter is > 0. Fix one wrong guess (feedback is logged). Pick the Bosch washer → loads split by colour/care,
   the blazer is excluded as dry-clean only, wool gets the wool program at 30 °C / 600 rpm with a mesh-bag warning.
   Open *How it works*: detections → rules → LLM choice → validator.
3. **Gate proof** — open http://localhost:8000/docs, POST `/laundry/recommend` with a fact that has
   `needs_confirmation: true` → **409**.
4. **Oven** — type "pizza" (exact match, no question) on the Samsung oven → fan + bottom heat at 210 °C;
   then upload `pizza.png` → dish and quantity must be confirmed. Type "roast chicken" → safe internal 74 °C card.
5. **Fridge** — upload `fridge_shelf.png`; untick one item, add one by hand, choose vegetarian → 3 recipes with
   missing items.
6. **Robustness** — stop Ollama and repeat a recommendation → still answers, card says "rule-based" and why.

`tests/fixtures/` holds synthetic drawings generated by `scripts/make_fixtures.py`; add real photos there for a
more convincing demo.

---

## API

```
GET  /health
GET  /appliances?type=washer|oven
POST /appliances                          custom profile (validated)
GET  /meta                                option lists for the UI
POST /laundry/analyze    multipart: images[] (labels), garment_images[]?, garment_index?
POST /laundry/recommend  json: confirmed_items[{item_id, name, facts[]}], washer_id, load_kg, soil, water_hardness
POST /oven/analyze       multipart: image?, dish_text?
POST /oven/recommend     json: confirmed_dish, quantity, oven_id, pending[] (facts from analyze)
POST /fridge/analyze     multipart: images[]
POST /fridge/recipes     json: confirmed_ingredients[], diet?
POST /feedback           json: correction record
```

`/analyze` → `detections[]` (`id, image_index, category, label, box, confidence, alternatives[], source,
needs_confirmation, reason`), `pending_count`, annotated images (green = confident, amber = check).
`/recommend` → `result, explanation, warnings[], source (llm | rule_fallback), assumptions[], latency_ms, trace[]`,
or **409** with the pending ids.

## Repo layout

```
app/            FastAPI backend: main.py, services.py (pipeline), schemas.py, gate.py, validator.py,
                rules/ (laundry, oven, fridge), llm/ (Ollama client, prompts + JSON schemas), vision/ (YOLO, drawing)
ui/             streamlit_app.py
data/           appliance profiles, care taxonomy, detergent, food safety, dishes, recipes, feedback/
models/         care_labels.pt, fridge.pt (git-ignored; scripts/install_models.py)
notebooks/      Colab training notebooks (generated by scripts/build_notebooks.py)
reports/        metrics, confusion matrices, gate analysis (filled by the notebooks)
scripts/        build_knowledge.py, build_notebooks.py, make_fixtures.py, threshold_analysis.py, install_models.py
tests/          pytest suite + fixtures/
config.yaml     thresholds, model, paths
```

## Stretch goals (not implemented)
- LoRA fine-tune of Qwen3-VL-2B on care-label image→JSON pairs vs YOLO + rules.
- RAG over real washer/oven PDF manuals instead of hand-written profiles.
