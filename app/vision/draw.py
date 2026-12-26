"""Draws detection boxes: green = confident, amber = needs the user's check."""
from __future__ import annotations

import base64
import hashlib
import io

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..schemas import Detection

GREEN = (34, 160, 90)
AMBER = (245, 166, 35)


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def open_image(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(data: bytes, dets: list[Detection], max_side: int = 900) -> str:
    im = open_image(data)
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    d = ImageDraw.Draw(im)
    lw = max(2, int(max(im.size) / 250))
    font = _font(max(12, int(max(im.size) / 45)))
    for n, det in enumerate([x for x in dets if x.box], 1):
        x1, y1, x2, y2 = [v * scale for v in det.box]
        col = AMBER if det.needs_confirmation else GREEN
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw + (1 if det.needs_confirmation else 0))
        tag = f"{n}. {det.label or '?'} {det.confidence:.2f}"
        tb = d.textbbox((x1, y1), tag, font=font)
        ty = y1 - (tb[3] - tb[1]) - 4 if y1 > (tb[3] - tb[1]) + 4 else y1
        d.rectangle([x1, ty, x1 + (tb[2] - tb[0]) + 6, ty + (tb[3] - tb[1]) + 4], fill=col)
        d.text((x1 + 3, ty), tag, fill=(0, 0, 0) if det.needs_confirmation else (255, 255, 255), font=font)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
