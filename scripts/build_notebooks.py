"""Generates the two Colab training notebooks in notebooks/. Run: python scripts/build_notebooks.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THRESH_SRC = (ROOT / "scripts" / "threshold_analysis.py").read_text(encoding="utf-8")
CARE_MAP = json.loads((ROOT / "data" / "care_taxonomy.json").read_text(encoding="utf-8"))
CANON = [k for c in CARE_MAP["categories"].values() for k in c]


def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n").splitlines(True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


COMMON_SETUP = """
!pip -q install -U ultralytics roboflow mlflow
import json, os, shutil, glob, yaml
from pathlib import Path
from getpass import getpass
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - switch Runtime > T4 GPU')
"""

THRESH_CELL = "%%writefile threshold_analysis.py\n" + THRESH_SRC

REPORT_CELL = """
# ---- metrics -> reports/<name>/ ----
from ultralytics import YOLO
best = Path(results.save_dir) / 'weights' / 'best.pt'
model = YOLO(str(best))
split = 'test' if 'test' in yaml.safe_load(open(DATA_YAML)) else 'val'
m = model.val(data=DATA_YAML, split=split, imgsz=640, plots=True)
REP = Path(f'reports/{NAME}'); REP.mkdir(parents=True, exist_ok=True)
names = model.names
per_class = {names[int(c)]: {'AP50': round(float(m.box.ap50[i]), 4), 'AP50-95': round(float(m.box.ap[i]), 4)}
             for i, c in enumerate(m.box.ap_class_index)}
metrics = {'split': split, 'mAP50': round(float(m.box.map50), 4), 'mAP50-95': round(float(m.box.map), 4),
           'precision': round(float(m.box.mp), 4), 'recall': round(float(m.box.mr), 4),
           'per_class': per_class, 'epochs_trained': len(open(Path(results.save_dir) / 'results.csv').readlines()) - 1,
           'model': 'yolo26n', 'imgsz': 640}
json.dump(metrics, open(REP / 'metrics.json', 'w'), indent=2)
for f in ['confusion_matrix.png', 'confusion_matrix_normalized.png', 'BoxPR_curve.png', 'PR_curve.png', 'BoxF1_curve.png', 'F1_curve.png']:
    for src in [Path(m.save_dir) / f, Path(results.save_dir) / f]:
        if src.exists(): shutil.copy(src, REP / f); break
shutil.copy(Path(results.save_dir) / 'results.png', REP / 'training_curves.png')
shutil.copy(Path(results.save_dir) / 'results.csv', REP / 'results.csv')
# sample predictions
val_imgs = sorted(glob.glob(str(Path(DATA_YAML).parent / split / 'images' / '*')))[:8] or sorted(glob.glob(str(Path(DATA_YAML).parent / 'valid' / 'images' / '*')))[:8]
(REP / 'samples').mkdir(exist_ok=True)
for i, r in enumerate(model.predict(val_imgs, conf=0.25, verbose=False)):
    r.save(filename=str(REP / 'samples' / f'pred_{i}.jpg'))
print(json.dumps({k: v for k, v in metrics.items() if k != 'per_class'}, indent=2))
"""

GATE_CELL = """
# ---- does the 0.70 threshold catch wrong predictions? (spec milestone 2) ----
!python threshold_analysis.py --model {best} --data {data} --split val --out reports/{name} --threshold 0.70 --margin 0.15
from IPython.display import Image as I; I(filename='reports/{name}/threshold_sweep.png')
"""

MLFLOW_CELL = """
# ---- optional: log the run to a local MLflow dir (copied back with the reports) ----
import mlflow
mlflow.set_tracking_uri('file:./mlruns'); mlflow.set_experiment('appliance-copilot')
with mlflow.start_run(run_name=NAME):
    mlflow.log_params({'model': 'yolo26n', 'epochs': EPOCHS, 'imgsz': 640, 'datasets': str(DATASETS)})
    mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    mlflow.log_artifacts(str(REP))
"""

EXPORT_CELL = """
# ---- package weights + reports, then download ----
os.makedirs('export/models', exist_ok=True)
shutil.copy(best, f'export/models/{WEIGHTS}')
shutil.copytree(f'reports/{NAME}', f'export/reports/{NAME}', dirs_exist_ok=True)
if os.path.exists('mlruns'): shutil.copytree('mlruns', 'export/mlruns', dirs_exist_ok=True)
shutil.make_archive(f'{NAME}_export', 'zip', 'export')
from google.colab import files; files.download(f'{NAME}_export.zip')
print('Unzip into the project root: models/' + WEIGHTS + ' and reports/' + NAME + '/')
"""

care = nb([
    ("markdown", """
# Care-label detector — YOLO26n fine-tune
Runtime → Change runtime type → **T4 GPU**, then *Run all*. You need a free Roboflow API key (roboflow.com → Settings → API).

1. downloads the Roboflow Universe laundry-symbol datasets listed below,
2. maps every dataset's class names onto the app's canonical taxonomy (`data/care_taxonomy.json`) and merges them,
3. fine-tunes `yolo26n.pt` (~100 epochs, imgsz 640, early stopping),
4. writes mAP50 / mAP50-95 / per-class AP / confusion matrix / sample predictions to `reports/care_labels/`,
5. checks the 0.70 confidence gate on the validation set,
6. zips `models/care_labels.pt` + `reports/care_labels/` for download.
"""),
    ("code", COMMON_SETUP),
    ("code", f"""
RF_KEY = getpass('Roboflow API key: ')
# (workspace, project). Check licences on Universe; keep the ones that download. The largest permissive set wins.
DATASETS = [('decodelaundrysymbols', 'care_symbols-ks36q'),
            ('laundrymanager', 'laundry-symbols-wbu41'),
            ('laundrycoach', 'laundry-coach')]
NAME, WEIGHTS, EPOCHS = 'care_labels', 'care_labels.pt', 100
CANON = {json.dumps(CANON)}
CLASS_MAP = {json.dumps(CARE_MAP['dataset_class_maps']['common'])}
"""),
    ("code", """
from roboflow import Roboflow
import re
rf = Roboflow(api_key=RF_KEY)
raw = []
for ws, proj in DATASETS:
    try:
        p = rf.workspace(ws).project(proj)
        v = max(p.versions(), key=lambda v: int(str(v.version).split('/')[-1]))
        ds = v.download('yolov8', location=f'/content/raw/{proj}')
        raw.append(Path(ds.location)); print('OK', ws, proj, 'v', v.version)
    except Exception as e:
        print('SKIP', ws, proj, '->', e)
assert raw, 'no dataset downloaded - check the API key / slugs'

def canon(name):
    n = re.sub(r'[\\s\\-]+', '_', name.strip().lower())
    return name if name in CANON else CLASS_MAP.get(n)

OUT = Path('/content/care_merged'); shutil.rmtree(OUT, ignore_errors=True)
report = {}
for d in raw:
    names = yaml.safe_load(open(d / 'data.yaml'))['names']
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    remap = {i: CANON.index(canon(n)) for i, n in enumerate(names) if canon(n)}
    report[d.name] = {'mapped': {n: canon(n) for n in names if canon(n)}, 'dropped': [n for n in names if not canon(n)]}
    for split in ['train', 'valid', 'test']:
        for img in glob.glob(str(d / split / 'images' / '*')):
            lbl = Path(img.replace('/images/', '/labels/')).with_suffix('.txt')
            lines = []
            if lbl.exists():
                for ln in open(lbl).read().splitlines():
                    p = ln.split()
                    if p and int(p[0]) in remap: lines.append(' '.join([str(remap[int(p[0])])] + p[1:5]))
            if not lines: continue
            (OUT / split / 'images').mkdir(parents=True, exist_ok=True); (OUT / split / 'labels').mkdir(parents=True, exist_ok=True)
            stem = f'{d.name}_{Path(img).stem}'
            shutil.copy(img, OUT / split / 'images' / (stem + Path(img).suffix))
            open(OUT / split / 'labels' / (stem + '.txt'), 'w').write('\\n'.join(lines))
splits = {s: s for s in ['train', 'valid', 'test'] if (OUT / s).exists()}
DATA_YAML = str(OUT / 'data.yaml')
yaml.safe_dump({'path': str(OUT), 'train': 'train/images', 'val': ('valid' if 'valid' in splits else 'test') + '/images',
                **({'test': 'test/images'} if 'test' in splits else {}), 'names': {i: n for i, n in enumerate(CANON)}}, open(DATA_YAML, 'w'))
os.makedirs('reports/care_labels', exist_ok=True)
json.dump(report, open('reports/care_labels/class_mapping.json', 'w'), indent=2)
for s in splits: print(s, len(os.listdir(OUT / s / 'images')), 'images')
print(json.dumps(report, indent=1)[:3000])
"""),
    ("code", """
from ultralytics import YOLO
model = YOLO('yolo26n.pt')
results = model.train(data=DATA_YAML, epochs=EPOCHS, imgsz=640, patience=20, batch=32, cos_lr=True,
                      fliplr=0.0,  # symbols are not mirror-symmetric (e.g. iron)
                      project='runs', name=NAME, exist_ok=True, plots=True)
"""),
    ("code", REPORT_CELL),
    ("code", THRESH_CELL),
    ("code", GATE_CELL.format(best="{best}", data="{DATA_YAML}", name="care_labels")),
    ("code", MLFLOW_CELL),
    ("code", EXPORT_CELL),
])

fridge = nb([
    ("markdown", """
# Fridge-food detector — YOLO26n fine-tune on **aicook**
Runtime → **T4 GPU**, then *Run all*. Needs a free Roboflow API key.
aicook: 30 common ingredients, ~3,050 images, MIT licence (Roboflow Universe). If the slug below changed, search
"aicook" on universe.roboflow.com and paste the workspace/project from its URL.
Outputs `models/fridge.pt` and `reports/fridge/` (metrics, confusion matrix, samples, gate check).
"""),
    ("code", COMMON_SETUP),
    ("code", """
RF_KEY = getpass('Roboflow API key: ')
DATASETS = [('karel-cornelis-q2qqg', 'aicook-lcv4d')]
NAME, WEIGHTS, EPOCHS = 'fridge', 'fridge.pt', 100
"""),
    ("code", """
from roboflow import Roboflow
rf = Roboflow(api_key=RF_KEY)
ws, proj = DATASETS[0]
p = rf.workspace(ws).project(proj)
v = max(p.versions(), key=lambda v: int(str(v.version).split('/')[-1]))
ds = v.download('yolov8', location='/content/aicook')
DATA_YAML = str(Path(ds.location) / 'data.yaml')
cfg = yaml.safe_load(open(DATA_YAML))
# normalise class names to the app's snake_case ingredient names
names = cfg['names'] if isinstance(cfg['names'], list) else [cfg['names'][k] for k in sorted(cfg['names'])]
cfg['names'] = {i: n.strip().lower().replace(' ', '_').replace('-', '_') for i, n in enumerate(names)}
cfg['path'] = ds.location
for k in ('train', 'val', 'test'):
    if k in cfg: cfg[k] = cfg[k].replace('../', '')
if not (Path(ds.location) / cfg.get('val', 'valid/images')).exists() and (Path(ds.location) / 'valid/images').exists():
    cfg['val'] = 'valid/images'
yaml.safe_dump(cfg, open(DATA_YAML, 'w'))
os.makedirs('reports/fridge', exist_ok=True)
json.dump({'classes': list(cfg['names'].values())}, open('reports/fridge/classes.json', 'w'), indent=1)
print(cfg['names'])
"""),
    ("code", """
from ultralytics import YOLO
model = YOLO('yolo26n.pt')
results = model.train(data=DATA_YAML, epochs=EPOCHS, imgsz=640, patience=20, batch=32, cos_lr=True,
                      project='runs', name=NAME, exist_ok=True, plots=True)
"""),
    ("code", REPORT_CELL),
    ("code", THRESH_CELL),
    ("code", GATE_CELL.format(best="{best}", data="{DATA_YAML}", name="fridge")),
    ("code", MLFLOW_CELL),
    ("code", EXPORT_CELL),
])

if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    (out / "train_care_labels.ipynb").write_text(json.dumps(care, indent=1), encoding="utf-8")
    (out / "train_fridge.ipynb").write_text(json.dumps(fridge, indent=1), encoding="utf-8")
    print("notebooks written")
