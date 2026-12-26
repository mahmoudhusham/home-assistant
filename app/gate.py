"""Confidence gate (spec section 5a).

Every perceived fact passes through here. The gate — never the model — decides whether the user must confirm it.
"""
from __future__ import annotations

import itertools

from fastapi import HTTPException

from .config import settings
from .schemas import Alternative, Detection

_ids = itertools.count(1)


def new_id(prefix: str = "d") -> str:
    return f"{prefix}{next(_ids)}"


def thresholds(module: str) -> tuple[float, float]:
    c = settings()["confidence"][module]
    return float(c["threshold"]), float(c["top2_margin"])


def from_candidates(module: str, category: str, candidates: list[tuple[str, float]], box=None,
                    image_index: int = 0, source: str = "yolo") -> Detection:
    """Build a detection from a ranked list of (label, score) candidates competing for the same box."""
    thr, margin = thresholds(module)
    cands = sorted(candidates, key=lambda c: -c[1])
    top_label, top_conf = cands[0]
    alts = [Alternative(label=l, confidence=round(float(c), 3)) for l, c in cands[1:4]]
    d = Detection(id=new_id(), image_index=image_index, category=category, label=top_label, box=box,
                  confidence=round(float(top_conf), 3), alternatives=alts, source=source)
    if source == "vlm":
        d.needs_confirmation, d.reason = True, "vlm_estimate"
    elif top_conf < thr:
        d.needs_confirmation, d.reason = True, "below_threshold"
    elif len(cands) > 1 and (top_conf - cands[1][1]) < margin:
        d.needs_confirmation, d.reason = True, "ambiguous_top2"
    return d


def vlm_fact(category: str, label: str | None, alternatives: list[str] | None = None, image_index: int = 0,
             reason: str = "vlm_estimate", self_conf: float = 0.5) -> Detection:
    """VLM output is never trusted on its own: always needs confirmation."""
    return Detection(id=new_id(), image_index=image_index, category=category, label=label,
                     confidence=round(min(max(self_conf, 0.0), 0.99), 3),
                     alternatives=[Alternative(label=a, confidence=0.0) for a in (alternatives or []) if a != label][:4],
                     source="vlm", needs_confirmation=True, reason=reason)


def ask_user(category: str, reason: str, image_index: int = 0, alternatives: list[str] | None = None,
             label: str | None = None) -> Detection:
    """A question with no model guess (missing category, no symbols, unknown colour...)."""
    return Detection(id=new_id(), image_index=image_index, category=category, label=label, confidence=0.0,
                     alternatives=[Alternative(label=a, confidence=0.0) for a in (alternatives or [])][:8],
                     source="vlm" if label else "user", needs_confirmation=True, reason=reason)


def pending(dets: list[Detection]) -> list[Detection]:
    return [d for d in dets if d.needs_confirmation]


def confirm(d: Detection, label: str | None, skipped: bool = False) -> Detection:
    """What the UI does when the user answers: source becomes user, confidence 1.0."""
    return d.model_copy(update=dict(label=label, source="user", confidence=1.0, needs_confirmation=False,
                                    reason=None, skipped=skipped or label is None))


def enforce(dets: list[Detection]) -> None:
    """/recommend refuses (HTTP 409) while anything is unconfirmed."""
    left = pending(dets)
    if left:
        raise HTTPException(status_code=409, detail={
            "error": "unconfirmed_items",
            "message": f"{len(left)} item(s) still need your confirmation",
            "pending_ids": [d.id for d in left],
        })
