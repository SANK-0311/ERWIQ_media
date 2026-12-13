"""Fixed clean-up masks for the c4 still and video (pilot/kling/kling-c4-*), MEDIA_PLAN: no
logos, nothing that looks like a real brand, no text.

The camera is locked and the still is the video's first frame, so one mask, drawn once, is used
on the still and on every frame:
    overlay   the generator's marks ("AI" top-left, "KlingAI" bottom-right): light strokes
              above the box's own background
    emblem    the bonnet emblem: pixels that stand out from a wide median
    cap       a wheel's centre cap: the whole round face, filled from its rim and smoothed
Boxes are in still pixels (5440x3072); scale maps them onto the video (1916x1080).
"""
import cv2
import numpy as np

STILL_W = 5440
MARKS = [
    ("overlay", (25, 25, 195, 195)),            # "AI" mark, top-left
    ("overlay", (4730, 2850, 5375, 3005)),      # "KlingAI" mark, bottom-right
    ("emblem", (792, 1588, 905, 1666)),         # bonnet emblem
    ("cap", (3011, 2132, 32)),                  # front wheel centre cap
    ("cap", (4990, 2025, 19)),                  # rear wheel centre cap (in the smoke)
]


def _lum(rgb8):
    return cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def build(rgb8, scale=1.0):
    """The fixed masks for one picture size: (hard mask for inpainting, cap mask for smoothing)."""
    h, w = rgb8.shape[:2]
    lum = _lum(rgb8)
    hard = np.zeros((h, w), np.uint8)
    caps = np.zeros((h, w), np.uint8)
    grow = max(3, int(round(9 * scale)) | 1)
    for kind, spec in MARKS:
        if kind == "cap":
            cx, cy, r = (int(round(v * scale)) for v in spec)
            cv2.circle(caps, (cx, cy), max(r, 3), 1, -1)
            continue
        x0, y0, x1, y1 = (int(round(v * scale)) for v in spec)
        part = lum[y0:y1, x0:x1]
        k = max(5, int(round(61 * scale)) | 1)
        base = cv2.medianBlur((part * 255).astype(np.uint8), min(k, 255)).astype(np.float32) / 255.0
        if kind == "overlay":
            m = (part - base) > 0.05
        else:
            m = np.abs(part - base) > 0.035
        m = cv2.dilate(m.astype(np.uint8), np.ones((grow, grow), np.uint8))
        hard[y0:y1, x0:x1] |= m
    return hard, caps


def for_size(hard, caps, size, grow=5):
    """The still's masks carried to another picture size (the video's): any covered pixel
    counts, then grown a little to take the compression halo around the strokes too."""
    k = np.ones((grow, grow), np.uint8)
    out = []
    for m in (hard, caps):
        small = cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.02
        out.append(cv2.dilate(small.astype(np.uint8), k))
    return out


def apply(rgb8, hard, caps, scale=1.0):
    """Inpaint the marks and plain the caps, only inside small boxes around them."""
    out = rgb8.copy()
    radius = max(3, int(round(9 * scale)))
    for mask, smooth in ((hard, 0.0), (caps, 3.0 * scale + 0.6)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((25, 25), np.uint8)))
        for i in range(1, n):
            x, y, bw, bh, _ = st[i]
            pad = 12
            X0, Y0 = max(x - pad, 0), max(y - pad, 0)
            X1, Y1 = min(x + bw + pad, out.shape[1]), min(y + bh + pad, out.shape[0])
            m = mask[Y0:Y1, X0:X1]
            if not m.any():
                continue
            part = out[Y0:Y1, X0:X1]
            filled = cv2.inpaint(part, m, radius, cv2.INPAINT_TELEA)
            if smooth:
                filled = cv2.GaussianBlur(filled, (0, 0), smooth)
            soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2 + scale)[..., None]
            soft = np.maximum(soft, m[..., None].astype(np.float32))
            out[Y0:Y1, X0:X1] = np.clip(part * (1 - soft) + filled * soft + 0.5, 0, 255).astype(np.uint8)
    return out
