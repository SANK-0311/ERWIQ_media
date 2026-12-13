"""A-04 chip in cooling liquid: 6 s loop from pilot/sectors/a04-still.png (5440x3072), worked on a
1948x1100 canvas.

    clean    the two small corner holes on the package filled with the package's own surface;
             the garbled print on the nearby parts (chip tops, a small part, the board's
             silkscreen letters) softened so nothing reads as text
    bubbles  the sharp bubbles in the liquid are lifted off the still (each one cut out as it is
             drawn) and rise straight up in their own columns: they leave the package surface,
             keep their size and look, and go out at the liquid surface. Each column keeps the
             spacing it has in the still and rises a whole number of column heights per loop,
             so frame 180 is frame 0. Bigger bubbles' columns rise faster. The bubbles sitting on
             the package (and the soft ones behind them) stay as they are.

    python shots/sectors/a04.py [--test]
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "04"
HEIGHT = 1100
CENTRES = {"16x11": 974, "4x3": 974}

HOLES = [((405, 801), (35, 15)), ((1556, 803), (43, 15))]       # centre, half axes (canvas px)
PRINT = [(8, 686, 165, 740), (55, 828, 135, 872), (1832, 716, 1940, 764), (1712, 872, 1768, 905),
         (1652, 770, 1722, 832)]                                    # boxes with garbled print

TOP = 150             # liquid surface (bubbles go out here)
NUCLEATE = 498        # far edge of the package surface, where the columns leave it
LIFT_BELOW = 470      # sharp bubbles above this line are lifted and animated
X_RANGE = (560, 1430)


def clean(img):
    holes = np.zeros(img.shape[:2], np.uint8)
    for (cx, cy), (ax, ay) in HOLES:
        cv2.ellipse(holes, (cx, cy), (ax, ay), 0, 0, 360, 1, -1, cv2.LINE_AA)
    img = c.fill(img, cv2.dilate(holes, np.ones((3, 3), np.uint8)), shift=(0, 34), radius=6)
    m = np.zeros(img.shape[:2], np.uint8)
    for x0, y0, x1, y1 in PRINT:
        m[y0:y1, x0:x1] = 1
    return c.blur_patch(img, m, 3.5)


def lift_bubbles(img):
    """Background without the sharp rising bubbles, and each bubble as (delta patch, x, y, r)."""
    lum = c.luma(img)
    med = cv2.medianBlur((lum * 255).astype(np.uint8), 41).astype(np.float32) / 255
    hp = np.abs(lum - med)
    zone = np.zeros(lum.shape, bool)
    zone[TOP - 25:LIFT_BELOW + 30, X_RANGE[0]:X_RANGE[1]] = True
    m = (hp > 0.035) & zone
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    objs = ndimage.find_objects(lab)
    keep = np.zeros(lum.shape, np.uint8)
    found = []
    for i, sl in enumerate(objs, 1):
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        cy = (ys.start + ys.stop) / 2
        if h < 4 or w < 4 or max(h, w) > 70 or max(h, w) > 1.8 * min(h, w) or cy > LIFT_BELOW:
            continue
        keep[sl][lab[sl] == i] = 1
        found.append((sl, i))
    hole = cv2.dilate(keep, np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(c.post.to8(img, dither=False), hole, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255
    smooth = cv2.GaussianBlur(bg, (0, 0), 6)
    bg = np.where(hole[..., None] > 0, smooth, bg)
    bubbles = []
    for sl, i in found:
        ys, xs = sl
        pad = 4
        y0, y1 = max(ys.start - pad, 0), ys.stop + pad
        x0, x1 = max(xs.start - pad, 0), xs.stop + pad
        own = cv2.dilate((lab[y0:y1, x0:x1] == i).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        own = cv2.GaussianBlur(own, (0, 0), 1.0)[..., None]
        delta = np.maximum(img[y0:y1, x0:x1] - bg[y0:y1, x0:x1], -0.02) * own
        r = (xs.stop - xs.start + ys.stop - ys.start) / 4
        bubbles.append({"delta": delta.astype(np.float32), "x": x0, "y": y0, "r": r,
                        "cx": (xs.start + xs.stop) / 2})
    base = np.where(hole[..., None] > 0, bg, img)
    return base.astype(np.float32), bubbles


def columns(bubbles):
    """Group bubbles into columns by where they sit across (kernel density peaks)."""
    xs = np.array([b["cx"] for b in bubbles])
    grid = np.arange(X_RANGE[0], X_RANGE[1])
    dens = np.exp(-((grid[:, None] - xs[None, :]) / 14.0) ** 2).sum(1)
    peaks = [g for i, g in enumerate(grid[1:-1], 1) if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1]
             and dens[i] > 1.2]
    peaks = np.array(peaks, np.float32)
    for b in bubbles:
        k = int(np.argmin(np.abs(peaks - b["cx"])))
        b["col"] = k
    return peaks


def make_frame(base, bubbles, peaks):
    span = NUCLEATE - TOP
    radii = np.array([b["r"] for b in bubbles])
    big = np.percentile(radii, 70)
    speed = {}
    rng = np.random.default_rng(4)
    for k in range(len(peaks)):
        rs = [b["r"] for b in bubbles if b["col"] == k]
        speed[k] = 2 if np.mean(rs) >= big * 0.75 else 1      # column heights per loop
        if rng.uniform() < 0.25:
            speed[k] += 1
    h, w = base.shape[:2]

    def frame(k):
        ph = c.phase(k)
        out = base.copy()
        for b in bubbles:
            ph_b = (NUCLEATE - (b["y"] + b["delta"].shape[0] / 2)) / span      # start position, 0..1 up
            pos = (ph_b + speed[b["col"]] * ph) % 1.0
            cy = NUCLEATE - pos * span
            alpha = c.smoothstep((NUCLEATE - cy) / 26.0) * c.smoothstep((cy - TOP) / 22.0)
            if alpha <= 0.002:
                continue
            ph_h, ph_w = b["delta"].shape[:2]
            ty = cy - ph_h / 2
            iy = int(np.floor(ty))
            fy = ty - iy
            m = np.float32([[1, 0, 0], [0, 1, fy]])
            patch = cv2.warpAffine(b["delta"], m, (ph_w, ph_h + 1), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
            y0, x0 = iy, b["x"]
            y1, x1 = y0 + patch.shape[0], x0 + ph_w
            if y0 < 0 or y1 > h:
                continue
            out[y0:y1, x0:x1] += patch * alpha
        return np.clip(out, 0, 1)
    return frame, speed


def main():
    img = clean(c.read_still(NN, HEIGHT))
    base, bubbles = lift_bubbles(img)
    peaks = columns(bubbles)
    frame, speed = make_frame(base, bubbles, peaks)
    print(f"{len(bubbles)} bubbles in {len(peaks)} columns")
    notes = {
        "motion": "sharp bubbles lifted from the still rise straight up in their columns from the package "
                  "surface to the liquid surface, sizes and looks as drawn; each column rises 1 to 3 column "
                  "heights per loop (bigger bubbles faster); bubbles on the package stay put",
        "bubbles": len(bubbles), "columns": [round(float(p)) for p in peaks],
        "column_speeds_heights_per_loop": [int(speed[k]) for k in range(len(peaks))],
        "clean": "two package corner holes filled; garbled print on nearby parts softened",
        "canvas": "1948x1100 from the 5440x3072 still",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, frame, base.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
