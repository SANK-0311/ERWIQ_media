"""A-05 DED printing: 6 s loop from pilot/sectors/a05-still.png (5440x3072), worked on a 1948x1100
canvas.

    fix      the deposited bead cools along its length: bright orange at the melt pool, dull red,
             then dark grey further back. Temperature follows the deposition path, measured back
             from the pool: the front row (laid last, ending in the pool), round the turn, then
             the row behind it (laid first). The far, out-of-focus row is old and grey. Only the
             bead's colour changes; its beads, shading and highlights stay as drawn. Where the
             bead sits in the pool's glow under the powder cone it keeps the warm light it gets.
    motion   the melt pool flickers gently; the powder cone shimmers as its particles stream
             down; the sparks frozen in the air are taken out and a few new ones arc out of the
             pool and fall under gravity, cooling from yellow to red as they fly
    python shots/sectors/a05.py [--test]
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "05"
HEIGHT = 1100
CENTRES = {"16x11": 1000, "4x3": 1030}

# deposition path, from the melt pool back (canvas px)
PATH = [(1165, 603), (1120, 598), (1060, 592), (1000, 585), (940, 577), (880, 568), (820, 558), (760, 546),
        (710, 533), (670, 520), (640, 505), (628, 490), (635, 482), (660, 479), (713, 481), (780, 487),
        (847, 497), (913, 507), (980, 520), (1047, 533), (1113, 547), (1180, 560), (1247, 570), (1313, 580),
        (1367, 583), (1412, 580)]
# colour along the path: (px back from the pool, linear RGB of the bead's glow / metal)
COOLING = [(0, (1.00, 0.66, 0.26)), (45, (0.98, 0.44, 0.12)), (120, (0.70, 0.16, 0.05)),
           (210, (0.42, 0.08, 0.04)), (320, (0.24, 0.11, 0.08)), (430, (0.19, 0.18, 0.18)),
           (10000, (0.19, 0.18, 0.18))]
FAR_ROW = [(625, 470), (647, 466), (700, 458), (780, 451), (880, 449), (980, 453)]
CONE = [(1075, 196), (1425, 196), (1300, 612), (1190, 612)]
POOL = (1252, 612)
SURFACE_Y = 600            # powder bed line the sparks fall back to (roughly, near the pool)
GRAVITY = 1250.0           # px/s^2 on this canvas
SPARKS = 15


def bead_mask(img):
    """Bead pixels: warm-coloured (pink to orange, highlights included) inside a band along the
    bead's rows, holes closed."""
    hsv = cv2.cvtColor(c.post.to8(img, dither=False), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    band = c.poly_mask(img.shape, [PATH, FAR_ROW], width=46) > 0
    m = ((h < 25) | (h > 160)) & (s > 25) & (v > 70) & band
    m = ndimage.binary_closing(m, iterations=4)
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, iterations=2) & band
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    cone = c.poly_mask(img.shape, [CONE]).astype(np.float32)
    cone = cv2.GaussianBlur(cv2.dilate(cone, np.ones((15, 15), np.uint8)), (0, 0), 12)
    zone = np.zeros(m.shape, np.float32)
    zone[560:640, 1100:1420] = 1
    pool = cv2.GaussianBlur((c.luma(img) > 0.8).astype(np.float32) * zone, (0, 0), 10)
    keep_light = np.clip(cone + pool * 2, 0, 1)
    return soft * (1 - keep_light)


def cooling_colour(img, weight):
    """Per-pixel bead colour from the distance back along the path from the pool."""
    pts = np.array(PATH, np.float32)
    seg = np.diff(pts, axis=0)
    dense = np.concatenate([pts[i] + seg[i] * np.linspace(0, 1, max(int(np.linalg.norm(seg[i])), 1),
                                                          endpoint=False)[:, None] for i in range(len(seg))]
                           + [pts[-1:]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    ys, xs = np.nonzero(weight > 0.01)
    dist, idx = cKDTree(dense).query(np.stack([xs, ys], 1).astype(np.float32))
    back = np.where(dist < 22, arc[idx], 10000.0)       # not on the path: an older row, cold
    knots = np.array([k for k, _ in COOLING], np.float32)
    cols = np.array([col for _, col in COOLING], np.float32)
    rgb = np.stack([np.interp(back, knots, cols[:, i]) for i in range(3)], 1)
    out = np.zeros(img.shape, np.float32)
    out[ys, xs] = rgb
    hot = np.zeros(img.shape[:2], np.float32)
    hot[ys, xs] = 1 - c.smoothstep((back - 60) / 160)
    return cv2.GaussianBlur(out, (0, 0), 2.0), cv2.GaussianBlur(hot, (0, 0), 2.0)


def recolour(img):
    w = bead_mask(img)
    lum = c.luma(img)
    local = cv2.GaussianBlur(lum * w, (0, 0), 9) / np.maximum(cv2.GaussianBlur(w, (0, 0), 9), 1e-3)
    rel = np.clip(lum / np.maximum(local, 1e-3), 0.3, 2.2)          # the bead's own shading
    spec = np.clip(lum - cv2.GaussianBlur(lum, (0, 0), 2.0), 0, 1)  # small glints stay
    colour, hot = cooling_colour(img, w)
    shade = rel ** np.where(hot > 0.5, 0.8, 1.25)                  # glowing metal shows less shading
    new = colour * shade[..., None] + spec[..., None] * (1.2 - 0.6 * hot[..., None])
    return img * (1 - w[..., None]) + np.clip(new, 0, 1) * w[..., None]


def remove_sparks(img):
    """The sparks frozen mid-air (small hot specks and their faint trails off the bead and outside
    the cone). Two passes: bright specks with their glow, then the faint warm trails left."""
    zone = np.zeros(img.shape[:2], bool)
    zone[90:575, 480:1800] = True
    cone = cv2.dilate(c.poly_mask(img.shape, [CONE]), np.ones((25, 25), np.uint8)) > 0
    bead = cv2.dilate(c.poly_mask(img.shape, [PATH, FAR_ROW], width=60), np.ones((9, 9), np.uint8)) > 0
    total = 0
    for thr, kind, grow in ((0.035, "hp", 9), (0.022, "warm", 5)):
        lum = c.luma(img)
        u8 = c.post.to8(img, dither=False)
        if kind == "hp":
            med = cv2.medianBlur(u8, 15).astype(np.float32) / 255
            hp = lum - c.luma(med)
            m = (hp > thr) & ((img[..., 0] - img[..., 2]) > 0.12)
        else:
            warm = img[..., 0] - img[..., 2]
            wmed = cv2.medianBlur(np.clip((warm + 1) * 127.5, 0, 255).astype(np.uint8), 31)
            m = (warm - (wmed.astype(np.float32) / 127.5 - 1)) > thr
        m &= zone & ~cone & ~bead
        lab, n = ndimage.label(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)))
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(sizes < 900)[0])
        hole = cv2.dilate(m.astype(np.uint8), np.ones((grow, grow), np.uint8))
        out = cv2.inpaint(u8, hole, 8, cv2.INPAINT_TELEA).astype(np.float32) / 255
        soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
        img = img * (1 - soft) + out * soft
        total += int(n)
    return img, total


def spark_plan():
    rng = np.random.default_rng(21)
    plan = []
    for i in range(SPARKS):
        side = -1 if rng.uniform() < 0.65 else 1                   # most fly off the open side
        ang = np.radians(rng.uniform(25, 72))
        speed = rng.uniform(380, 720)
        plan.append({
            "t0": (i + rng.uniform(0, 0.8)) / SPARKS * 6.0,
            "x0": POOL[0] + rng.uniform(-30, 30), "y0": POOL[1] - rng.uniform(4, 14),
            "vx": side * speed * np.cos(ang), "vy": -speed * np.sin(ang),
            "life": rng.uniform(0.55, 1.05), "size": rng.uniform(1.1, 1.9),
        })
    return plan


def draw_sparks(shape, t, plan):
    layer = np.zeros(shape, np.float32)
    for sp in plan:
        tau = (t - sp["t0"]) % 6.0
        if tau > sp["life"]:
            continue
        pts = []
        for dt in np.linspace(-0.045, 0.0, 6):                     # streak: the last 1.4 frames
            u = max(tau + dt, 0.0)
            x = sp["x0"] + sp["vx"] * u
            y = sp["y0"] + sp["vy"] * u + 0.5 * GRAVITY * u * u
            pts.append((x, y))
        x_end, y_end = pts[-1]
        if tau > 0.15 and y_end > SURFACE_Y + 10:                  # back on the bed: gone
            continue
        cool = tau / sp["life"]
        col = np.array([1.0, 0.85 - 0.55 * cool, 0.45 - 0.40 * cool], np.float32)
        fade = (1 - c.smoothstep((cool - 0.7) / 0.3)) * c.smoothstep(tau / 0.05)
        p = (np.array(pts) * 4).astype(np.int32)                   # 2-bit subpixel lines
        cv2.polylines(layer, [p], False, (col * fade).tolist(), max(1, int(round(sp["size"]))),
                      cv2.LINE_AA, shift=2)
    glow = cv2.GaussianBlur(layer, (0, 0), 3.0)
    return layer + glow * 0.9


def build():
    img = c.read_still(NN, HEIGHT)
    img, n_specks = remove_sparks(img)
    img = recolour(img)
    h, w = img.shape[:2]
    lum = c.luma(img)
    # melt pool glow: the hot core and the light round it
    core = (lum > 0.82).astype(np.float32)
    core[:560] = 0
    core[:, :1100] = 0
    core[:, 1420:] = 0
    halo = np.clip(cv2.GaussianBlur(core, (0, 0), 22) * 2.5, 0, 1)
    # powder cone: fine particle detail inside the cone
    cone = cv2.GaussianBlur(c.poly_mask(img.shape, [CONE]).astype(np.float32), (0, 0), 14)
    detail = (img - cv2.GaussianBlur(img, (0, 0), 1.6)) * cone[..., None]
    noise = c.periodic_noise(h, 256, 7.0, seed=8, octaves=2)        # repeats every 220 px down
    noise = cv2.resize(noise, (256, 220))
    return img, halo, detail, noise, spark_plan(), n_specks


def make_frame(data):
    img, halo, detail, noise, plan, _ = data
    h, w = img.shape[:2]
    rows = np.arange(h)
    cols = np.arange(w)

    def frame(k):
        ph = c.phase(k)
        t = ph * 6.0
        f = (1 + 0.045 * np.sin(2 * np.pi * (5 * ph + 0.13)) + 0.03 * np.sin(2 * np.pi * (11 * ph + 0.61))
             + 0.02 * np.sin(2 * np.pi * (19 * ph + 0.37)))
        out = img * (1 + (f - 1) * halo[..., None]) + halo[..., None] * (f - 1) * 0.15
        # shimmer: particle detail brightened and dimmed by noise streaming down the cone
        yy = (rows - ph * 220 * 2) % 220                            # two noise periods per loop
        nz = noise[yy.astype(int)][:, (cols % 256)]
        out = out + detail * (0.9 * nz)[..., None]
        out = out + draw_sparks(img.shape, t, plan)
        return np.clip(out, 0, 1)
    return frame


def main():
    data = build()
    notes = {
        "motion": "melt pool glow flickers (a few per cent, three slow beats); powder cone particle detail "
                  "shimmers as noise streams down it (73 px/s); frozen sparks removed and "
                  f"{SPARKS} new sparks per loop arc out of the pool and fall under gravity, cooling as they fly",
        "fix": "bead recoloured by its temperature along the deposition path: bright orange at the pool, dull "
               "red, then dark grey further back; shading and highlights kept",
        "specks_removed": data[5],
        "canvas": "1948x1100 from the 5440x3072 still",
    }
    test = [0, 30, 60, 90] if "--test" in sys.argv else None
    c.run(NN, make_frame(data), data[0].shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
