"""Draws synthetic sample images into tests/fixtures/ so the demo works from a clean clone.

They are clean vector-style drawings (care label symbols, a garment, a pizza, a fridge shelf). Replace or extend
them with real photos for a more convincing demo — any .jpg/.png dropped into tests/fixtures/ works in the UI.
Run: python scripts/make_fixtures.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
INK = (20, 20, 20)


def font(sz):
    for n in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def tub(d, x, y, s, text=None, bars=0, hand=False, cross=False):
    w = 4
    d.line([(x, y + s * .25), (x + s * .12, y + s * .85), (x + s * .88, y + s * .85), (x + s, y + s * .25)], fill=INK, width=w)
    pts = [(x + s * i / 8, y + s * (.25 if i % 2 == 0 else .15)) for i in range(9)]
    d.line(pts, fill=INK, width=w)
    if text:
        f = font(int(s * .32))
        tb = d.textbbox((0, 0), text, font=f)
        d.text((x + s / 2 - (tb[2] - tb[0]) / 2, y + s * .33), text, fill=INK, font=f)
    if hand:
        d.ellipse([x + s * .38, y + s * .02, x + s * .62, y + s * .3], outline=INK, width=w)
        d.line([(x + s * .45, y + s * .3), (x + s * .5, y + s * .65)], fill=INK, width=w)
    for b in range(bars):
        yy = y + s * (.97 + .1 * b)
        d.line([(x + s * .1, yy), (x + s * .9, yy)], fill=INK, width=w)
    if cross:
        d.line([(x, y), (x + s, y + s)], fill=INK, width=w)
        d.line([(x + s, y), (x, y + s)], fill=INK, width=w)


def triangle(d, x, y, s, cross=False, lines=False):
    d.polygon([(x + s / 2, y + s * .1), (x + s * .95, y + s * .85), (x + s * .05, y + s * .85)], outline=INK, width=4)
    if lines:
        d.line([(x + s * .4, y + s * .45), (x + s * .3, y + s * .75)], fill=INK, width=4)
        d.line([(x + s * .6, y + s * .45), (x + s * .5, y + s * .75)], fill=INK, width=4)
    if cross:
        d.line([(x + s * .1, y + s * .1), (x + s * .9, y + s * .9)], fill=INK, width=4)
        d.line([(x + s * .9, y + s * .1), (x + s * .1, y + s * .9)], fill=INK, width=4)


def tumble(d, x, y, s, dots=1, cross=False):
    d.rectangle([x + s * .1, y + s * .1, x + s * .9, y + s * .9], outline=INK, width=4)
    d.ellipse([x + s * .2, y + s * .2, x + s * .8, y + s * .8], outline=INK, width=4)
    for i in range(dots):
        cx = x + s * (.5 + (i - (dots - 1) / 2) * .14)
        d.ellipse([cx - 5, y + s * .5 - 5, cx + 5, y + s * .5 + 5], fill=INK)
    if cross:
        d.line([(x + s * .05, y + s * .05), (x + s * .95, y + s * .95)], fill=INK, width=4)
        d.line([(x + s * .95, y + s * .05), (x + s * .05, y + s * .95)], fill=INK, width=4)


def iron(d, x, y, s, dots=1, cross=False):
    d.polygon([(x + s * .1, y + s * .8), (x + s * .9, y + s * .8), (x + s * .9, y + s * .4), (x + s * .35, y + s * .4)], outline=INK, width=4)
    d.line([(x + s * .5, y + s * .4), (x + s * .5, y + s * .25), (x + s * .95, y + s * .25)], fill=INK, width=4)
    for i in range(dots):
        cx = x + s * (.6 + (i - (dots - 1) / 2) * .14)
        d.ellipse([cx - 5, y + s * .6 - 5, cx + 5, y + s * .6 + 5], fill=INK)
    if cross:
        d.line([(x + s * .1, y + s * .15), (x + s * .9, y + s * .9)], fill=INK, width=4)
        d.line([(x + s * .9, y + s * .15), (x + s * .1, y + s * .9)], fill=INK, width=4)


def circle(d, x, y, s, letter=None, cross=False):
    d.ellipse([x + s * .1, y + s * .1, x + s * .9, y + s * .9], outline=INK, width=4)
    if letter:
        f = font(int(s * .45))
        tb = d.textbbox((0, 0), letter, font=f)
        d.text((x + s / 2 - (tb[2] - tb[0]) / 2, y + s * .25), letter, fill=INK, font=f)
    if cross:
        d.line([(x + s * .1, y + s * .1), (x + s * .9, y + s * .9)], fill=INK, width=4)
        d.line([(x + s * .9, y + s * .1), (x + s * .1, y + s * .9)], fill=INK, width=4)


def label(name, draws, title):
    s = 120
    im = Image.new("RGB", (s * len(draws) + 80, 300), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, im.width - 10, im.height - 10], outline=(180, 180, 180), width=3)
    d.text((40, 30), title, fill=INK, font=font(26))
    for i, fn in enumerate(draws):
        fn(d, 40 + i * s, 110, s - 20)
    im.save(OUT / name)


def garment(name, color):
    im = Image.new("RGB", (400, 400), (235, 235, 235))
    d = ImageDraw.Draw(im)
    d.polygon([(120, 60), (170, 50), (200, 80), (230, 50), (280, 60), (360, 130), (320, 170), (290, 145),
               (290, 360), (110, 360), (110, 145), (80, 170), (40, 130)], fill=color, outline=(60, 60, 60))
    im.save(OUT / name)


def pizza():
    im = Image.new("RGB", (480, 480), (120, 80, 50))
    d = ImageDraw.Draw(im)
    d.ellipse([40, 40, 440, 440], fill=(222, 170, 90))
    d.ellipse([70, 70, 410, 410], fill=(200, 50, 30))
    for x, y in [(150, 150), (300, 140), (220, 260), (320, 300), (140, 310), (250, 180)]:
        d.ellipse([x, y, x + 50, y + 50], fill=(250, 235, 180))
    for x, y in [(190, 200), (280, 240), (170, 360), (350, 210)]:
        d.ellipse([x, y, x + 28, y + 28], fill=(150, 30, 30))
    for x, y in [(240, 120), (330, 360), (120, 230)]:
        d.ellipse([x, y, x + 18, y + 10], fill=(40, 120, 40))
    im.save(OUT / "pizza.png")


def fridge():
    im = Image.new("RGB", (640, 480), (230, 238, 245))
    d = ImageDraw.Draw(im)
    for y in (160, 320):
        d.rectangle([0, y, 640, y + 8], fill=(190, 200, 210))
    for i in range(6):  # eggs in a carton
        d.ellipse([40 + i * 40, 90, 75 + i * 40, 140], fill=(245, 230, 205), outline=(150, 130, 110))
    d.rectangle([330, 40, 400, 155], fill=(250, 250, 250), outline=(90, 90, 160), width=3)  # milk carton
    d.text((340, 90), "MILK", fill=(40, 40, 140), font=font(18))
    for i in range(3):  # tomatoes
        d.ellipse([60 + i * 70, 230, 120 + i * 70, 290], fill=(210, 40, 30))
        d.line([(90 + i * 70, 230), (90 + i * 70, 220)], fill=(40, 120, 40), width=4)
    for i in range(3):  # carrots
        d.polygon([(300 + i * 40, 230), (330 + i * 40, 230), (315 + i * 40, 310)], fill=(240, 130, 30))
    d.polygon([(480, 210), (600, 210), (600, 300), (480, 300)], fill=(250, 210, 80))  # cheese block
    d.text((500, 245), "CHEESE", fill=(120, 80, 0), font=font(18))
    d.ellipse([60, 360, 160, 440], fill=(200, 170, 110))  # onion / potato
    d.ellipse([200, 360, 300, 440], fill=(160, 120, 80))
    im.save(OUT / "fridge_shelf.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    label("label_cotton_tee.png", [lambda d, x, y, s: tub(d, x, y, s, "40"), lambda d, x, y, s: triangle(d, x, y, s, cross=True),
                                   lambda d, x, y, s: tumble(d, x, y, s, 2), lambda d, x, y, s: iron(d, x, y, s, 2),
                                   lambda d, x, y, s: circle(d, x, y, s, "P")], "100% COTTON")
    label("label_wool_jumper.png", [lambda d, x, y, s: tub(d, x, y, s, hand=True), lambda d, x, y, s: triangle(d, x, y, s, cross=True),
                                    lambda d, x, y, s: tumble(d, x, y, s, cross=True), lambda d, x, y, s: iron(d, x, y, s, 1)],
          "100% WOOL")
    label("label_white_shirt.png", [lambda d, x, y, s: tub(d, x, y, s, "60"), lambda d, x, y, s: triangle(d, x, y, s),
                                    lambda d, x, y, s: tumble(d, x, y, s, 2), lambda d, x, y, s: iron(d, x, y, s, 3)], "COTTON")
    label("label_dry_clean_blazer.png", [lambda d, x, y, s: tub(d, x, y, s, cross=True), lambda d, x, y, s: triangle(d, x, y, s, cross=True),
                                         lambda d, x, y, s: circle(d, x, y, s, "P")], "VISCOSE / SILK")
    garment("garment_navy_tee.png", (25, 35, 80))
    garment("garment_grey_jumper.png", (150, 150, 155))
    garment("garment_white_shirt.png", (252, 252, 252))
    pizza()
    fridge()
    print("fixtures written to", OUT)
