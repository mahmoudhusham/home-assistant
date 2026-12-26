"""Loads the JSON knowledge files and appliance profiles."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .config import path


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache
def taxonomy() -> dict:
    return _read(path("data") / "care_taxonomy.json")


def symbol_category(label: str) -> str | None:
    for cat, labels in taxonomy()["categories"].items():
        if label in labels:
            return cat
    return None


@lru_cache
def detergent() -> dict:
    return _read(path("data") / "detergent.json")


@lru_cache
def food_safety() -> dict:
    return _read(path("data") / "food_safety.json")


@lru_cache
def dishes() -> dict[str, dict]:
    return {d["id"]: d for d in _read(path("data") / "dishes.json")["dishes"]}


@lru_cache
def recipes() -> list[dict]:
    return _read(path("data") / "recipes.json")["recipes"]


@lru_cache
def fridge_classes() -> list[str]:
    return _read(path("data") / "fridge_classes.json")["classes"]


def _profile_dirs(kind: str) -> list[Path]:
    return [path("data") / "appliances" / f"{kind}s", path("custom_profiles") / f"{kind}s"]


def list_profiles(kind: str) -> list[dict]:
    out = []
    for d in _profile_dirs(kind):
        if d.exists():
            for f in sorted(d.glob("*.json")):
                prof = _read(f)
                prof["custom"] = "custom" in f.parts
                out.append(prof)
    out.sort(key=lambda p: (p["id"] != "generic", p.get("custom", False), p["id"]))
    return out


def get_profile(kind: str, pid: str) -> dict:
    for p in list_profiles(kind):
        if p["id"] == pid:
            return p
    raise KeyError(f"unknown {kind} profile '{pid}'")


def save_custom_profile(profile: dict) -> dict:
    kind = profile["type"]
    pid = re.sub(r"[^a-z0-9_]+", "_", profile["id"].lower()).strip("_") or "custom"
    profile["id"] = pid
    d = path("custom_profiles") / f"{kind}s"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return profile
