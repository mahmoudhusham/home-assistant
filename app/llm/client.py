"""Minimal Ollama client using structured outputs (`format` = JSON schema)."""
from __future__ import annotations

import base64
import io
import json
import logging

import httpx
from PIL import Image

from ..config import settings

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    pass


def _img_b64(data: bytes, max_side: int) -> str:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


class OllamaClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or settings()["llm"]

    @property
    def enabled(self) -> bool:
        return not self.cfg.get("disabled")

    def available(self) -> bool:
        if not self.enabled:
            return False
        try:
            r = httpx.get(f"{self.cfg['host']}/api/tags", timeout=3)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.cfg["model"] in names or f"{self.cfg['model']}:latest" in names
        except Exception:
            return False

    def chat_json(self, system: str, user: str, schema: dict, images: list[bytes] | None = None) -> dict:
        if not self.enabled:
            raise LLMUnavailable("LLM disabled by configuration")
        msg = {"role": "user", "content": user}
        if images:
            msg["images"] = [_img_b64(b, self.cfg["max_image_side"]) for b in images]
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "system", "content": system}, msg],
            "format": schema,
            "stream": False,
            "think": False,
            "keep_alive": self.cfg.get("keep_alive", "30m"),
            # num_predict bounds a runaway generation on CPU; free-text fields also carry maxLength in the schema
            "options": {"temperature": self.cfg["temperature"], "num_ctx": self.cfg["num_ctx"],
                        "num_predict": self.cfg.get("num_predict", 512)},
        }
        timeout = self.cfg["timeout_s"] * (2 if images else 1)
        try:
            r = httpx.post(f"{self.cfg['host']}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
        except (httpx.HTTPError, OSError) as e:
            raise LLMUnavailable(f"Ollama not reachable at {self.cfg['host']}: {e}") from e
        content = r.json().get("message", {}).get("content", "")
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            log.warning("LLM returned non-JSON: %s", content[:200])
            return {"_raw": content}


_client: OllamaClient | None = None


def client() -> OllamaClient:
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client


def set_client(c) -> None:
    """Tests inject a fake client here."""
    global _client
    _client = c
