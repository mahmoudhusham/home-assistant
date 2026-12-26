import io
import os

os.environ.setdefault("LLM_DISABLED", "0")

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import settings
from app.llm import client as llm_client
from app.llm.client import LLMUnavailable
from app.main import app
from app.schemas import Detection, LaundryItem
from app.vision import detector as det_mod
from app.vision.detector import RawGroup


class FakeLLM:
    """Scripted stand-in for Ollama. `replies` is a list of dicts / callables / exceptions, consumed in order."""

    def __init__(self, replies=None, default=None):
        self.replies = list(replies or [])
        self.default = default
        self.calls = []
        self.cfg = {"model": "fake", "host": "http://fake"}

    def available(self):
        return True

    def chat_json(self, system, user, schema, images=None):
        self.calls.append({"user": user, "schema": schema, "images": images})
        r = self.replies.pop(0) if self.replies else self.default
        if isinstance(r, Exception):
            raise r
        if callable(r):
            return r(user, schema)
        if r is None:
            raise LLMUnavailable("no scripted reply")
        return r


class FakeDetector:
    def __init__(self, groups_per_call):
        self.groups = list(groups_per_call)

    def detect(self, data):
        return self.groups.pop(0) if self.groups else []


@pytest.fixture
def fake_llm():
    old = llm_client._client
    f = FakeLLM()
    llm_client.set_client(f)
    yield f
    llm_client.set_client(old)


@pytest.fixture
def no_llm():
    old = llm_client._client
    f = FakeLLM()  # every call raises LLMUnavailable
    llm_client.set_client(f)
    yield f
    llm_client.set_client(old)


@pytest.fixture
def detectors():
    """Install fake detectors; restores the real lookup afterwards."""
    saved = dict(det_mod._detectors)

    def install(kind, groups_per_call):
        det_mod.set_detector(kind, FakeDetector(groups_per_call) if groups_per_call is not None else None)

    yield install
    det_mod._detectors.clear()
    det_mod._detectors.update(saved)


@pytest.fixture
def api():
    return TestClient(app)


@pytest.fixture
def tmp_paths(tmp_path):
    p = settings()["paths"]
    old = dict(p)
    p["feedback"] = str(tmp_path / "corrections.jsonl")
    p["custom_profiles"] = str(tmp_path / "custom")
    yield tmp_path
    p.clear()
    p.update(old)


def png(w=320, h=240, color=(200, 200, 200)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, format="PNG")
    return b.getvalue()


def G(box, *cands):
    return RawGroup(list(box), list(cands))


def fact(cat, label, src="user", conf=1.0, needs=False, **kw):
    return Detection(id=f"{cat}_{label}", category=cat, label=label, source=src, confidence=conf,
                     needs_confirmation=needs, **kw)


def item(name, *symbols, color="light", fabric="cotton"):
    facts = [fact("wash" if s.endswith("C") or s in ("hand_wash", "do_not_wash") else _cat(s), s) for s in symbols]
    if color:
        facts.append(fact("color", color))
    if fabric:
        facts.append(fact("fabric", fabric))
    return LaundryItem(item_id=name, name=name, facts=facts)


def _cat(s):
    from app.knowledge import symbol_category
    return symbol_category(s)
