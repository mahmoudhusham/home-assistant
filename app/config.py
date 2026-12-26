"""Loads config.yaml once. A few keys can be overridden by environment variables (useful in Docker)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def settings() -> dict[str, Any]:
    path = Path(os.environ.get("APP_CONFIG", ROOT / "config.yaml"))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    llm = cfg["llm"]
    llm["host"] = os.environ.get("OLLAMA_HOST", llm["host"]).rstrip("/")
    if not llm["host"].startswith("http"):
        llm["host"] = "http://" + llm["host"]
    llm["model"] = os.environ.get("OLLAMA_MODEL", llm["model"])
    if os.environ.get("LLM_DISABLED") == "1":
        llm["disabled"] = True
    return cfg


def path(key: str) -> Path:
    p = Path(settings()["paths"][key])
    return p if p.is_absolute() else ROOT / p


def model_path(key: str) -> Path:
    p = Path(settings()["vision"][key])
    return p if p.is_absolute() else ROOT / p
