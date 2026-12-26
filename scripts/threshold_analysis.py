"""Checks the confidence gate on a labelled validation set (spec milestone 2).

For every predicted object it applies exactly the gate the app uses (conf < threshold OR top-2 margin < margin)
and reports:
  * catch rate  = share of WRONG predictions that the gate sends to the user   (want high)
  * needless    = share of CORRECT predictions the gate asks about anyway      (want low)
  * missed GT   = ground-truth symbols with no prediction at all (handled by the missing-category rule)
for a sweep of thresholds, and writes threshold_analysis.json + threshold_sweep.png.

Usage (locally or in Colab):
  python scripts/threshold_analysis.py --model models/care_labels.pt --data /path/data.yaml --split val \
      --out reports/care_labels --margin 0.15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def group(preds, thr=0.55):
    groups = []
    for box, cls, conf in sorted(preds, key=lambda p: -p[2]):
        for g in groups:
            if iou(g["box"], box) >= thr:
                if cls not in [c for c, _ in g["cands"]]:
                    g["cands"].append((cls, conf))
                break
        else:
            groups.append({"box": box, "cands": [(cls, conf)]})
    return groups


def load_gt(label_file: Path, w: int, h: int):
    out = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h, c))
    return out


def collect(model_path: str, data_yaml: str, split: str, imgsz: int = 640):
    from ultralytics import YOLO
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(cfg.get("path") or Path(data_yaml).parent)
    rel = cfg[split] if split in cfg else cfg["val"]
    img_dir = (root / rel) if not Path(rel).is_absolute() else Path(rel)
    if not img_dir.exists():
        img_dir = (Path(data_yaml).parent / rel).resolve()
    model = YOLO(model_path)
    records = []  # (top_conf, margin, correct: bool)
    missed = n_gt = 0
    imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    for res in model.predict([str(p) for p in imgs], conf=0.10, imgsz=imgsz, stream=True, verbose=False):
        h, w = res.orig_shape
        lbl = Path(str(Path(res.path).parent).replace("images", "labels")) / (Path(res.path).stem + ".txt")
        gts = load_gt(lbl, w, h)
        n_gt += len(gts)
        preds = list(zip(res.boxes.xyxy.tolist(), res.boxes.cls.int().tolist(), res.boxes.conf.tolist()))
        used = set()
        for g in group(preds):
            top_c, top_s = g["cands"][0]
            margin = top_s - g["cands"][1][1] if len(g["cands"]) > 1 else 1.0
            best, bi = 0.0, None
            for i, gt in enumerate(gts):
                v = iou(g["box"], gt[:4])
                if v > best:
                    best, bi = v, i
            correct = best >= 0.5 and gts[bi][4] == top_c and bi not in used
            if correct:
                used.add(bi)
            records.append((top_s, margin, correct))
        missed += len(gts) - len(used)
    return records, missed, n_gt, model.names


def analyse(records, margin_thr, thresholds):
    wrong = [r for r in records if not r[2]]
    right = [r for r in records if r[2]]
    rows = []
    for t in thresholds:
        flag = lambda r: r[0] < t or r[1] < margin_thr
        rows.append({"threshold": round(t, 2),
                     "catch_rate_wrong": round(sum(map(flag, wrong)) / max(1, len(wrong)), 4),
                     "needless_ask_rate_correct": round(sum(map(flag, right)) / max(1, len(right)), 4),
                     "questions_per_100_predictions": round(100 * sum(map(flag, records)) / max(1, len(records)), 1)})
    return rows, len(wrong), len(right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--margin", type=float, default=0.15)
    a = ap.parse_args()
    records, missed, n_gt, _ = collect(a.model, a.data, a.split)
    sweep = [x / 100 for x in range(30, 96, 5)]
    rows, n_wrong, n_right = analyse(records, a.margin, sweep)
    chosen = analyse(records, a.margin, [a.threshold])[0][0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"split": a.split, "predictions": len(records), "correct": n_right, "wrong": n_wrong,
              "ground_truth": n_gt, "missed_ground_truth": missed, "top2_margin": a.margin,
              "chosen": chosen, "sweep": rows}
    (out / "threshold_analysis.json").write_text(json.dumps(report, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = [r["threshold"] for r in rows]
        plt.figure(figsize=(6, 4))
        plt.plot(t, [r["catch_rate_wrong"] for r in rows], "o-", label="wrong predictions caught")
        plt.plot(t, [r["needless_ask_rate_correct"] for r in rows], "s-", label="correct ones asked needlessly")
        plt.axvline(a.threshold, ls="--", c="grey")
        plt.xlabel("confidence threshold"); plt.ylabel("share"); plt.legend(); plt.grid(alpha=.3)
        plt.title("Confidence-gate trade-off"); plt.tight_layout()
        plt.savefig(out / "threshold_sweep.png", dpi=120)
    except ImportError:
        pass
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
