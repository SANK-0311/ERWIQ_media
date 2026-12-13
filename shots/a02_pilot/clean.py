"""Take badge-like marks off the two generated frames in pilot/kling/ (MEDIA_PLAN: no logos,
nothing that looks like a real brand, no text).

Each mark is a small box in source pixels (5440x3072) and a method:
    paint   light mark on smooth paint or a cap: pixels that stand out from a wide median are
            filled from their surroundings (inpainting)
    clamp   light glyphs on a dark strip: each row is held to the strip's own dark level
    rubber  pseudo-lettering on a tyre: light strokes thinner than the kernel are opened away,
            leaving the rubber's own shading
    disc    a badge in a wheel's centre cap: the round cap face (centre x, y and radius) is filled
            from its rim and smoothed, leaving a plain cap
"""
import cv2
import numpy as np

MARKS = {
    "kling-b1-cinematic": [
        ("paint", (1560, 1798, 1642, 1856)),       # emblem on the nose
        ("paint", (2668, 2014, 2702, 2062)),       # front wheel cap logo and the print under it
        ("paint", (4426, 1996, 4460, 2038)),       # rear wheel cap logo
    ],
    "kling-b2-base": [
        ("paint", (926, 1462, 1010, 1528)),        # emblem on the bonnet
        ("clamp", (3330, 1115, 3407, 1135)),       # glyph-like lights on the mirror
        ("rubber", (2380, 1600, 2520, 2330)),      # front tyre, front sidewall
        ("rubber", (2500, 2270, 3300, 2445)),      # front tyre, lower sidewall
        ("rubber", (2915, 1760, 3075, 2290)),      # front tyre, rear sidewall
        ("rubber", (4590, 1640, 4680, 2200)),      # rear tyre, front sidewall
        ("rubber", (4640, 2090, 4920, 2190)),      # rear tyre, lower sidewall
    ],
    "kling-c2-closeup": [
        ("paint", (790, 1578, 898, 1650)),         # emblem on the bonnet
        ("disc", (2970, 2114, 31)),                # front wheel centre cap badge
        ("disc", (4930, 1988, 17)),                # rear wheel centre cap badge (under the smoke)
        ("paint", (4718, 1866, 4785, 1916)),       # faint glyph on the rear door
    ],
}


def _to8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def paint(img, box, threshold=0.035, grow=5):
    x0, y0, x1, y1 = box
    pad = 40
    X0, Y0 = max(x0 - pad, 0), max(y0 - pad, 0)
    part = img[Y0:y1 + pad, X0:x1 + pad].copy()
    lum = part.mean(-1).astype(np.float32)
    base = cv2.medianBlur(_to8(lum), 31).astype(np.float32) / 255.0
    mask = (np.abs(lum - base) > threshold).astype(np.uint8)
    box_mask = np.zeros_like(mask)
    box_mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1
    mask = cv2.dilate(mask * box_mask, np.ones((grow, grow), np.uint8))
    if not mask.any():
        return img
    out = np.empty_like(part)
    for c in range(3):                                  # 16-bit precision kept per channel
        ch = np.clip(part[..., c] * 65535.0, 0, 65535).astype(np.uint16)
        lo = ch.min()
        span = max(int(ch.max()) - int(lo), 1)
        ch8 = ((ch.astype(np.float32) - lo) / span * 255.0).astype(np.uint8)
        filled = cv2.inpaint(ch8, mask, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        out[..., c] = (filled * span + lo) / 65535.0
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]
    img[Y0:y1 + pad, X0:x1 + pad] = part * (1 - soft) + out * soft
    return img


def rubber(img, box, kernel=15, threshold=0.012, dark=0.11):
    x0, y0, x1, y1 = box
    part = img[y0:y1, x0:x1].copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    opened = np.stack([cv2.morphologyEx(part[..., c].astype(np.float32), cv2.MORPH_OPEN, k) for c in range(3)], -1)
    opened = cv2.GaussianBlur(opened, (0, 0), 1.2)
    lift = part.mean(-1) - opened.mean(-1)
    on_rubber = opened.mean(-1) < dark
    mask = ((lift > threshold) & on_rubber).astype(np.float32)
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)), (0, 0), 1.0)[..., None]
    img[y0:y1, x0:x1] = part * (1 - mask) + opened * mask
    return img


def clamp(img, box, keep=0.25):
    x0, y0, x1, y1 = box
    part = img[y0:y1, x0:x1]
    lum = part.mean(-1)
    level = np.quantile(lum, keep, axis=1)[:, None]
    scale = np.minimum(1.0, (level + 1e-4) / np.maximum(lum, 1e-4))[..., None]
    out = part * scale
    edge = np.ones(lum.shape, np.float32)
    edge = cv2.GaussianBlur(np.pad(edge[2:-2, 2:-2], 2), (0, 0), 1.2)[..., None]
    img[y0:y1, x0:x1] = part * (1 - edge) + out * edge
    return img


def disc(img, spec, soften=3.0):
    cx, cy, r = spec
    pad = r + 12
    x0, y0 = cx - pad, cy - pad
    part = img[y0:cy + pad, x0:cx + pad].copy()
    mask = np.zeros(part.shape[:2], np.uint8)
    cv2.circle(mask, (pad, pad), r, 1, -1)
    out = np.empty_like(part)
    for c in range(3):
        ch8 = _to8(part[..., c])
        out[..., c] = cv2.inpaint(ch8, mask, r, cv2.INPAINT_TELEA).astype(np.float64) / 255.0
    out = cv2.GaussianBlur(out, (0, 0), soften)            # a plain, evenly lit cap face
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]
    img[y0:cy + pad, x0:cx + pad] = part * (1 - soft) + out * soft
    return img


METHODS = {"paint": paint, "rubber": rubber, "clamp": clamp, "disc": disc}


def clean(img, name):
    img = img.copy()
    for method, box in MARKS.get(name, []):
        img = METHODS[method](img, box)
    return img
