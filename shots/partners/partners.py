"""Partners page stills PA-M01 to PA-M04: clean-up, one matched grade, 16:9 crop, web exports.

    python shots/partners/partners.py            all four, plus the contact sheet
    python shots/partners/partners.py --check    graded previews only, in /tmp/pa/

Sources: partners/source/pa-m0N-*.png. Outputs: partners/web/pa-m0N-*.{png,avif,webp} and
partners/check/partners-contact-sheet.jpg.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "partners", "source")
WEB = os.path.join(ROOT, "partners", "web")
CHECK = os.path.join(ROOT, "partners", "check")
OUT_W, OUT_H = 1600, 900
WEB_LIMIT = 200_000          # bytes, AVIF and WebP each
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

STILLS = [
    # name, crop box (x0, y0, w) in source pixels, height follows 16:9
    ("pa-m01-research", (0, 0, 1671)),
    ("pa-m02-industry", (0, 0, 1671)),
    ("pa-m03-technology", (0, 0, 1671)),
    ("pa-m04-joint-rd", (0, 0, 1671)),
]
# source file when it differs from the output name
SOURCE = {"pa-m04-joint-rd": "pa-m04-joint-rd-v2"}    # laser bench, replaces the bracket still
# paint-outs (x0, y0, x1, y1) in source pixels
PAINT = {
    "pa-m02-industry": [(1607, 80, 1650, 97)],     # garbled label on the crane hoist block
}

# grade: one set of numbers for all four ------------------------------------------------------
# tone: each still's luma percentiles are mapped to the same targets (exposure and contrast)
TONE_PCT = [2, 10, 50, 90, 99]
TONE_TARGET = [0.006, 0.026, 0.125, 0.40, 0.78]
NAVY = np.array([0.055, 0.105, 0.200], np.float32)   # shadow ground
NAVY_TINT = 0.30            # how far shadows (luma < 0.30) take the navy hue
COOL_KEY = np.array([0.94, 1.00, 1.07], np.float32)  # white balance of the key light (mids and highlights)
CAST_MATCH = 0.6           # share of each still's mid-tone cast moved to the common cool cast
COMMON_CAST = (-4.0, -12.0)  # Lab a*, b* of the mid-tones (cool, slightly cyan-blue)
GOLD_BROAD = 0.45          # saturation kept in broad warm areas (gold stays full on edges)
GOLD_EDGE_SIGMA = 2.0      # px, edge detector scale for warm highlights


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def read(name):
    img = cv2.imread(os.path.join(SRC, name + ".png"), cv2.IMREAD_COLOR)
    return img                                                    # BGR uint8


def paint_out(img, boxes):
    if not boxes:
        return img
    mask = np.zeros(img.shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = 255
    out = cv2.inpaint(img, mask, 6, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    return (out * soft + img * (1 - soft)).astype(np.uint8)


def crop(img, box):
    x0, y0, w = box
    h = int(round(w * 9 / 16))
    y0 = min(y0, img.shape[0] - h) if y0 else (img.shape[0] - h) // 2
    return img[y0:y0 + h, x0:x0 + w]


def tone(x):
    """Same percentiles, same curve shape: luma remapped, colour ratios kept."""
    lum = x @ LUMA
    src = np.percentile(lum, TONE_PCT)
    xs = np.concatenate([[0.0], src, [1.0]])
    ys = np.concatenate([[0.0], TONE_TARGET, [1.0]])
    keep = np.concatenate([[True], np.diff(xs) > 1e-4])
    curve = PchipInterpolator(xs[keep], ys[keep])
    new = np.clip(curve(np.clip(lum, 0, 1)), 0, 1).astype(np.float32)
    out = x * (new / np.maximum(lum, 1e-5))[..., None]
    over = np.clip(out.max(-1, keepdims=True), 1, None)        # soft roll-off of clipped colour
    return out / over + (1 - 1 / over) * new[..., None], src


def warm_mask(x):
    hsv = cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat = hsv[..., 0], hsv[..., 1] / 255
    band = smooth((hue - 4) / 6) * (1 - smooth((hue - 30) / 8))
    return band * smooth((sat - 0.25) / 0.3)


def grade(rgb):
    x, src = tone(rgb)
    warm = warm_mask(x)
    # cool key and common cast: move mid-tone a*, b* toward the common cool cast (warm areas kept)
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2Lab)
    lum = x @ LUMA
    mids = (lum > 0.05) & (lum < 0.6) & (warm < 0.2)
    da = (COMMON_CAST[0] - float(np.mean(lab[..., 1][mids]))) * CAST_MATCH
    db = (COMMON_CAST[1] - float(np.mean(lab[..., 2][mids]))) * CAST_MATCH
    lab[..., 1] += da * (1 - warm)
    lab[..., 2] += db * (1 - warm)
    x = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    key = smooth((lum - 0.15) / 0.5)[..., None] * (1 - warm[..., None])
    x = x * (1 - key) + x * COOL_KEY * key
    # navy ground: shadows take the navy hue at their own luma
    lum = x @ LUMA
    shade = (1 - smooth(lum / 0.30)) * NAVY_TINT * (1 - warm)
    x = x * (1 - shade[..., None]) + (lum[..., None] * NAVY / (NAVY @ LUMA)) * shade[..., None]
    # gold only on edges: broad warm areas lose saturation, warm edges and rims keep it
    g = cv2.GaussianBlur(lum, (0, 0), GOLD_EDGE_SIGMA)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    edge = smooth(np.hypot(gx, gy) / 0.06)
    edge = cv2.GaussianBlur(edge, (0, 0), 2.0)
    keep = GOLD_BROAD + (1 - GOLD_BROAD) * np.clip(edge * 1.5, 0, 1)
    k = 1 - warm * (1 - keep)
    x = lum[..., None] + (x - lum[..., None]) * k[..., None]
    lum = x @ LUMA
    return np.clip(x, 0, 1).astype(np.float32), {"src_pct": [round(float(v), 4) for v in src],
                                                  "cast_shift_ab": [round(da, 2), round(db, 2)]}


def save_web(rgb8, base):
    im = Image.fromarray(rgb8)
    im.save(base + ".png", optimize=True)
    out = {}
    for ext, kw in (("avif", {}), ("webp", {"method": 6})):
        path = f"{base}.{ext}"
        for q in range(86, 30, -2):
            im.save(path, quality=q, **kw)
            if os.path.getsize(path) <= WEB_LIMIT:
                break
        out[ext] = {"quality": q, "bytes": os.path.getsize(path)}
    out["png"] = {"bytes": os.path.getsize(base + ".png")}
    return out


def contact_sheet(frames, path):
    """Top row: the four at 620 px wide (their size on the site). Below: each at full size."""
    pad, bg = 20, (10, 14, 24)
    small = [cv2.resize(f, (620, 349), interpolation=cv2.INTER_AREA) for f in frames]
    W = max(4 * 620 + 5 * pad, 2 * OUT_W + 3 * pad)
    H = pad + 349 + pad + 2 * (OUT_H + pad)
    sheet = np.zeros((H, W, 3), np.uint8)
    sheet[:] = bg
    x = (W - (4 * 620 + 3 * pad)) // 2
    for s in small:
        sheet[pad:pad + 349, x:x + 620] = s
        x += 620 + pad
    y0 = pad + 349 + pad
    for i, f in enumerate(frames):
        xx = pad + (i % 2) * (OUT_W + pad) + (W - (2 * OUT_W + 3 * pad)) // 2
        yy = y0 + (i // 2) * (OUT_H + pad)
        sheet[yy:yy + OUT_H, xx:xx + OUT_W] = f
    Image.fromarray(sheet).save(path, quality=90)


def main():
    check = "--check" in sys.argv
    os.makedirs(WEB, exist_ok=True)
    os.makedirs(CHECK, exist_ok=True)
    frames, report = [], {}
    for name, box in STILLS:
        bgr = paint_out(read(SOURCE.get(name, name)), PAINT.get(name))
        bgr = crop(bgr, box)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = cv2.resize(rgb, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        graded, info = grade(rgb)
        rgb8 = (graded * 255 + np.random.default_rng(1).uniform(-0.5, 0.5, graded.shape)).clip(0, 255).astype(np.uint8)
        frames.append(rgb8)
        if check:
            os.makedirs("/tmp/pa", exist_ok=True)
            Image.fromarray(rgb8).save(f"/tmp/pa/{name}.jpg", quality=92)
        else:
            info["files"] = save_web(rgb8, os.path.join(WEB, name))
        lum = (rgb8.astype(np.float32) / 255) @ LUMA
        info["out_pct"] = [round(float(v), 4) for v in np.percentile(lum, TONE_PCT)]
        report[name] = info
        print(name, info)
    contact_sheet(frames, "/tmp/pa/contact.jpg" if check else os.path.join(CHECK, "partners-contact-sheet.jpg"))


if __name__ == "__main__":
    main()
