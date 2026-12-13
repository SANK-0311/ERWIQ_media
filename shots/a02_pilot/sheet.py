"""Web copies, 4:3 checks and the review contact sheets for the A-02 pilot.

From the 16-bit PNG masters in pilot/a02/masters/ this writes:
    pilot/a02/web/<name>.webp                  the clean stills for the site (no caption: the site
                                               draws its own MediaCaption)
    pilot/a02/check/<name>-4x3.webp            the centre 4:3 crop, with the caption chip
    pilot/a02/home-a02-pilot-contact-sheet.jpg      the 16:11 stills with the caption chip
    pilot/a02/home-a02-pilot-contact-sheet-4x3.jpg  the same stills as 4:3 centre crops
    pilot/a02/home-a02-pilot-contact-sheet-r2.jpg   round 2: B1 cleaned and B2 v2, 16:11 above, 4:3 below
    pilot/a02/home-a02-pilot-contact-sheet-r3.jpg   round 3: Route C at the three seams, 16:11 above and
                                                    its own 4:3 framing below (c_view.py writes both)
    pilot/a02/home-a02-pilot-contact-sheet-r4.jpg   round 4: Route C refined at 55% (16:11 and 4:3) and
                                                    at 60% (16:11), from c_view_r4.py

    python shots/a02_pilot/sheet.py
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "pilot", "a02")
TILES = [
    ("a1-cinematic", "A1  Route A cinematic"),
    ("a2-panel-light", "A2  Route A panel, light floor"),
    ("a2-panel-dark", "A2  Route A panel, dark floor"),
    ("b1-cinematic", "B1  Route B cinematic"),
    ("b2-panel", "B2  Route B panel"),
    ("b2-panel-v2", "B2 v2  Route B panel"),
]
ROUND_2 = [("b1-cinematic", "B1  cleaned"), ("b2-panel-v2", "B2 v2")]
ROUND_3 = [("c-view-40", "C  seam at 40%"), ("c-view-55", "C  seam at 55%"), ("c-view-70", "C  seam at 70%")]
INK = (11, 18, 34)
TILE_W = 760
GAP = 28
LABEL = 40


def master(slug):
    return os.path.join(BASE, "masters", f"home-a02-pilot-{slug}-{post.SIZE[0]}x{post.SIZE[1]}.png")


def sheet(images, path, cols=3):
    h0 = int(round(TILE_W * images[0][0].shape[0] / images[0][0].shape[1]))
    rows = (len(images) + cols - 1) // cols
    w = cols * TILE_W + (cols + 1) * GAP
    h = rows * (h0 + LABEL) + (rows + 1) * GAP
    canvas = Image.new("RGB", (w, h), INK)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(post.FONT, 18)
    for i, (img8, label) in enumerate(images):
        r, c = divmod(i, cols)
        x = GAP + c * (TILE_W + GAP)
        y = GAP + r * (h0 + LABEL + GAP)
        canvas.paste(Image.fromarray(img8).resize((TILE_W, h0), Image.LANCZOS), (x, y))
        draw.text((x, y + h0 + 12), label, font=font, fill=(200, 205, 214))
    canvas.save(path, "JPEG", quality=90, subsampling=0)
    return path


def sheet_rows(rows, path, height=520):
    """Rows of tiles at one height each (so 16:11 and 4:3 tiles can share a sheet)."""
    font = ImageFont.truetype(post.FONT, 18)
    sizes = [[(int(round(height * im.shape[1] / im.shape[0])), height) for im, _ in row] for row in rows]
    w = max(sum(sw for sw, _ in row) + GAP * (len(row) + 1) for row in sizes)
    h = len(rows) * (height + LABEL) + (len(rows) + 1) * GAP
    canvas = Image.new("RGB", (w, h), INK)
    draw = ImageDraw.Draw(canvas)
    y = GAP
    for row, size in zip(rows, sizes):
        x = GAP
        for (img8, label), (sw, sh) in zip(row, size):
            canvas.paste(Image.fromarray(img8).resize((sw, sh), Image.LANCZOS), (x, y))
            draw.text((x, y + sh + 12), label, font=font, fill=(200, 205, 214))
            x += sw + GAP
        y += height + LABEL + GAP
    canvas.save(path, "JPEG", quality=90, subsampling=0)
    return path


def main():
    wide, square = [], []
    for slug, label in TILES:
        rgb = post.read(master(slug))[..., :3]
        name = os.path.splitext(os.path.basename(master(slug)))[0]
        post.write_webp(os.path.join(BASE, "web", name + ".webp"), rgb)
        crop = post.centre_4_3(rgb)
        crop8 = post.caption_chip(post.to8(crop))
        os.makedirs(os.path.join(BASE, "check"), exist_ok=True)
        Image.fromarray(crop8).save(os.path.join(BASE, "check", f"home-a02-pilot-{slug}-4x3.webp"), "WEBP",
                                    quality=88, method=6)
        wide.append((post.caption_chip(post.to8(rgb)), label))
        square.append((crop8, label))
    print(sheet(wide, os.path.join(BASE, "home-a02-pilot-contact-sheet.jpg")))
    print(sheet(square, os.path.join(BASE, "home-a02-pilot-contact-sheet-4x3.jpg")))
    pick = dict(zip([t[0] for t in TILES], zip(wide, square)))
    rows = [[(pick[slug][0][0], f"{label}, 16:11") for slug, label in ROUND_2],
            [(pick[slug][1][0], f"{label}, 4:3 centre crop") for slug, label in ROUND_2]]
    print(sheet_rows(rows, os.path.join(BASE, "home-a02-pilot-contact-sheet-r2.jpg")))
    print(round_3())
    print(round_4())
    print(round_5())


def round_3():
    """Route C: the 4:3 version is its own framing of the taller canvas (whole car), not a
    centre crop of the 16:11 still."""
    wide, four = [], []
    for slug, label in ROUND_3:
        files = [master(slug), os.path.join(BASE, "masters", f"home-a02-pilot-{slug}-4x3-1467x1100.png")]
        for path, row, tag in zip(files, (wide, four), ("16:11", "4:3")):
            rgb = post.read(path)[..., :3]
            name = os.path.splitext(os.path.basename(path))[0]
            post.write_webp(os.path.join(BASE, "web", name + ".webp"), rgb)
            chip = post.caption_chip(post.to8(rgb))
            if tag == "4:3":
                Image.fromarray(chip).save(os.path.join(BASE, "check", f"home-a02-pilot-{slug}-4x3.webp"),
                                           "WEBP", quality=88, method=6)
            row.append((chip, f"{label}, {tag}"))
    return sheet_rows([wide, four], os.path.join(BASE, "home-a02-pilot-contact-sheet-r3.jpg"), height=440)


def round_4():
    def load(name):
        rgb = post.read(os.path.join(BASE, "masters", name + ".png"))[..., :3]
        post.write_webp(os.path.join(BASE, "web", name + ".webp"), rgb)
        return post.caption_chip(post.to8(rgb))
    a = load("home-a02-pilot-c-view-r4-55-1600x1100")
    b = load("home-a02-pilot-c-view-r4-60-1600x1100")
    c = load("home-a02-pilot-c-view-r4-55-4x3-1467x1100")
    Image.fromarray(c).save(os.path.join(BASE, "check", "home-a02-pilot-c-view-r4-55-4x3.webp"),
                            "WEBP", quality=88, method=6)
    rows = [[(a, "C  seam at 55%, 16:11"), (b, "C  seam at 60%, 16:11 (to compare)")],
            [(c, "C  seam at 55%, 4:3")]]
    return sheet_rows(rows, os.path.join(BASE, "home-a02-pilot-contact-sheet-r4.jpg"), height=560)


def round_5():
    def load(name):
        rgb = post.read(os.path.join(BASE, "masters", name + ".png"))[..., :3]
        post.write_webp(os.path.join(BASE, "web", name + ".webp"), rgb)
        return post.caption_chip(post.to8(rgb))
    a = load("home-a02-pilot-c-view-r5-55-1600x1100")
    c = load("home-a02-pilot-c-view-r5-55-4x3-1467x1100")
    Image.fromarray(c).save(os.path.join(BASE, "check", "home-a02-pilot-c-view-r5-55-4x3.webp"),
                            "WEBP", quality=88, method=6)
    rows = [[(a, "C  round 5, seam at 55%, 16:11"), (c, "C  round 5, seam at 55%, 4:3")]]
    return sheet_rows(rows, os.path.join(BASE, "home-a02-pilot-contact-sheet-r5.jpg"), height=640)


if __name__ == "__main__":
    main()
