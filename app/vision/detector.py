"""YOLO wrappers. Returns raw candidate groups; the confidence gate turns them into Detections.

YOLO26 is NMS-free and reports one class per box, so "two classes competing for the same box" is recovered by
running with a low confidence floor and clustering overlapping boxes of different classes (IoU > group_iou).
"""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..config import model_path, settings
from ..knowledge import taxonomy

log = logging.getLogger(__name__)


@dataclass
class RawGroup:
    box: list[float]
    candidates: list[tuple[str, float]]  # (canonical label, score), best first


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def group_boxes(raw: list[tuple[list[float], str, float]], thr: float) -> list[RawGroup]:
    """Cluster (box, label, score) triples: overlapping boxes become one group with ranked candidates."""
    groups: list[RawGroup] = []
    for box, label, score in sorted(raw, key=lambda r: -r[2]):
        for g in groups:
            if iou(g.box, box) >= thr:
                if label not in {c[0] for c in g.candidates}:
                    g.candidates.append((label, score))
                break
        else:
            groups.append(RawGroup(list(map(float, box)), [(label, score)]))
    return groups


def canonical_care(name: str) -> str | None:
    n = re.sub(r"[\s\-]+", "_", name.strip().lower())
    cats = {k for c in taxonomy()["categories"].values() for k in c}
    if name in cats:
        return name
    return taxonomy()["dataset_class_maps"]["common"].get(n)


class YoloDetector:
    def __init__(self, weights: Path, kind: str):
        self.weights, self.kind = weights, kind
        self._model = None

    @property
    def available(self) -> bool:
        return self.weights.exists()

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights))
        return self._model

    def detect(self, data: bytes) -> list[RawGroup]:
        cfg = settings()["vision"]
        from .draw import open_image  # same orientation as the drawn boxes
        img = open_image(data)
        m = self._load()
        res = m.predict(img, conf=cfg["min_conf"], imgsz=cfg["imgsz"], verbose=False, device="cpu")[0]
        raw = []
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            name = m.names[int(cls)]
            label = canonical_care(name) if self.kind == "care" else name.strip().lower().replace(" ", "_")
            if label:
                raw.append((xyxy, label, float(conf)))
        return group_boxes(raw, cfg["group_iou"])


_detectors: dict[str, object] = {}


def get_detector(kind: str):
    """kind = 'care' or 'fridge'. Returns None when the trained weights are not in models/."""
    if kind not in _detectors:
        d = YoloDetector(model_path("care_model" if kind == "care" else "fridge_model"), kind)
        _detectors[kind] = d if d.available else None
        if not d.available:
            log.warning("%s model not found at %s — falling back to VLM suggestions", kind, d.weights)
    return _detectors[kind]


def set_detector(kind: str, det) -> None:
    _detectors[kind] = det
