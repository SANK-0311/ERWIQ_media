"""Route C "The Model's View" for the A-02 pilot, from pilot/kling/kling-c2-closeup.png.

One car seen two ways. In front of a soft, slightly curved seam the photograph is left as it is.
Behind it the paint fades to near black and the car becomes the point cloud a physics-AI model
reads: small round points sampled evenly over the car's surface, lit by a smooth blue-to-gold
field. The tunnel, the floor and the smoke stay photographic across the seam; near the body the
smoke picks up a faint tint of the field.

Steps
    1. clean       bonnet emblem and wheel cap badges off (clean.py)
    2. canvas      the 16:9 frame is continued above and below so the whole car fits both 16:11
                   and 4:3: the outer rows are stretched outwards (as a floor nearer the lens would
                   be), softened and darkened a little
    3. depth       Depth Anything V2 Small on the CPU (models.py), refined to the picture's edges
    4. car         IS-Net mask, kept where the depth says car, wheels completed
    5. points      the car's pixels lifted to 3D from the depth, thinned to an even spacing on
                   the surface, so the cloud keeps the car's shape (more points per pixel where
                   the surface is farther or turns away); points a little larger near the lens
    6. field       an illustration, not a result: height on the body, upward-facing surfaces and
                   curvature (roofline and edges gold, flanks and lower body blue), smoothed
    7. seam        at 40, 55 and 70% of the car's length as seen in the frame (nose to tail),
                   points thin out into the photo over about 60 px of the final image

Outputs, for each seam (NN = 40, 55, 70):
    pilot/a02/masters/home-a02-pilot-c-view-NN-1600x1100.png (+ .json)   16-bit master
    pilot/a02/masters/home-a02-pilot-c-view-NN-4x3-1467x1100.png         16-bit, 4:3 framing
    the WebP copies, 4:3 checks and contact sheet come from sheet.py

    python shots/a02_pilot/c_view.py [--fresh]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean  # noqa: E402
import models  # noqa: E402
import post  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "pilot", "kling", "kling-c2-closeup.png")
OUT = os.path.join(ROOT, "pilot", "a02", "masters")
CACHE = os.path.join(ROOT, "pilot", "a02", "layers", "c-view.npz")

SCALE = 3200 / 5440                    # source -> work (work = twice the final 1600 px width)
EXTEND = (80, 513)                     # work rows added above and below: 3200x2400 canvas (4:3)
CROP_16_11 = 60                        # top row of the 3200x2200 (16:11) window in the canvas
SEAMS = (0.40, 0.55, 0.70)
SEAM_SOFT = 120                        # work px (60 px in the final image)
SEAM_LEAN = 0.18                       # the seam's top sits forward of its foot
SEAM_BOW = 0.05                        # and it bows a little towards the tail
FIELD_LOW = np.array([0x3D, 0x7F, 0xD9]) / 255.0
FIELD_MID = np.array([0x8E, 0xA6, 0xB8]) / 255.0
FIELD_HIGH = np.array([0xD9, 0xA4, 0x41]) / 255.0
# The two wheels in source pixels (centre x, y, half axes), to complete the mask where the
# smoke covers the tyres.
WHEELS = [((3028, 2088), (382, 512)), ((4955, 1995), (232, 400))]


# canvas ------------------------------------------------------------------------------------
def stretch_rows(band, rows, dark=0.35):
    """Continue a band of rows outwards by `rows` (row 0 of `band` touches the picture),
    stretching it smoothly (no kink at the join) and softening and darkening the new part."""
    b = band.shape[0]
    total = b + rows
    u = np.arange(total, dtype=np.float64)
    src_u = u - rows / total ** 2 * u ** 2                # 0..b, slope 1 at the join
    mapx = np.tile(np.arange(band.shape[1], dtype=np.float32), (total, 1))
    mapy = np.tile(src_u.astype(np.float32)[:, None], (1, band.shape[1]))
    out = cv2.remap(band.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    t = (u / total) ** 2
    soft = np.stack([out] + [cv2.GaussianBlur(out, (0, 0), s) for s in (4, 10, 22)])
    level = t * (len(soft) - 1)
    lo = np.floor(level).astype(int)
    hi = np.minimum(lo + 1, len(soft) - 1)
    f = (level - lo)[:, None, None]
    rr = np.arange(total)
    mixed = soft[lo, rr] * (1 - f) + soft[hi, rr] * f
    return mixed * (1.0 - dark * t)[:, None, None]


def canvas(src):
    work = cv2.resize(src.astype(np.float32), (3200, int(round(src.shape[0] * SCALE))),
                      interpolation=cv2.INTER_AREA)
    top, bottom = EXTEND
    above = stretch_rows(work[:300][::-1], top, dark=0.5)[::-1]
    below = stretch_rows(work[-560:], bottom, dark=0.45)
    return np.concatenate([above, work[300:-560], below], 0), top


# depth and car -----------------------------------------------------------------------------
def guided(guide, p, r, eps):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mi, mp = box(guide), box(p)
    a = (box(guide * p) - mi * mp) / (box(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return box(a) * guide + box(b)


def car_and_depth(work_src):
    """Car mask and relative inverse depth on the (un-extended) work picture."""
    disp = models.depth(work_src).astype(np.float32)
    soft = models.segment(work_src).astype(np.float32)
    q = cv2.resize(work_src, (1360, 768), interpolation=cv2.INTER_AREA)
    dq = cv2.resize(disp, (1360, 768), interpolation=cv2.INTER_AREA)
    sq = cv2.resize(soft, (1360, 768), interpolation=cv2.INTER_AREA)
    m = ((sq > 0.5) & (dq > 0.36)).astype(np.uint8)        # IS-Net keeps smoke; depth keeps the wall out
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    f = 1360 / 5440
    for (cx, cy), (ax, ay) in WHEELS:
        cv2.ellipse(m, (int(cx * f), int(cy * f)), (int(ax * f), int(ay * f)), 0, 0, 360, 1, -1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = ndimage.binary_fill_holes(m).astype(np.float32)
    m = cv2.resize(m, work_src.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    g = post.luma(work_src).astype(np.float32)
    m = np.clip(guided(g, m, 6, 1e-3), 0, 1)
    car = (m > 0.5).astype(np.float32)
    disp = guided(g, disp, 8, 1e-4)                        # depth edges follow the picture
    return car, disp


# geometry ----------------------------------------------------------------------------------
FOCAL = 3100.0                                             # work px (about a 35 mm lens)


def lift(car, disp):
    """Depth from relative inverse depth: the car's near end at 1, its far end at about 2.2."""
    d = disp[car > 0]
    lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
    dn = np.clip((disp - lo) / (hi - lo), 0, 1.2)
    z = 1.0 / (dn + 0.833)
    m = car.astype(np.float32)
    zs = cv2.GaussianBlur(z * m, (0, 0), 5) / np.maximum(cv2.GaussianBlur(m, (0, 0), 5), 1e-4)
    h, w = car.shape
    cx, cy = w / 2, h / 2
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    P = np.stack([(uu - cx) * zs / FOCAL, (vv - cy) * zs / FOCAL, zs], -1)
    du = np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n[n[..., 2] > 0] *= -1                                 # face the camera
    return zs, P, n


def column_span(car):
    """Smoothed top and bottom row of the car in every column."""
    h, w = car.shape
    has = car.any(0)
    top = np.where(has, car.argmax(0), np.nan)
    bot = np.where(has, h - 1 - car[::-1].argmax(0), np.nan)
    xs = np.arange(w)
    for a in (top, bot):
        good = ~np.isnan(a)
        a[~good] = np.interp(xs[~good], xs[good], a[good])
    top = ndimage.gaussian_filter1d(top, 30)
    bot = ndimage.gaussian_filter1d(bot, 30)
    x0, x1 = np.nonzero(has)[0][[0, -1]]
    return top, bot, int(x0), int(x1)


def field_map(car, n, top, bot):
    """0 (blue) .. 1 (gold). Height on the body, upward-facing and curved surfaces."""
    h, w = car.shape
    yy = np.arange(h)[:, None]
    height = np.clip((bot[None] - yy) / np.maximum(bot - top, 1)[None], 0, 1)
    up = np.clip(-n[..., 1], 0, 1)                        # camera y points down
    m = car.astype(np.float32)
    ns = np.stack([cv2.GaussianBlur(n[..., i] * m, (0, 0), 6) for i in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
    gx = np.gradient(ns, axis=1)
    gy = np.gradient(ns, axis=0)
    curv = np.sqrt((gx ** 2).sum(-1) + (gy ** 2).sum(-1))
    curv = np.clip(curv / (np.percentile(curv[car > 0], 97) + 1e-9), 0, 1)
    f = 0.62 * height ** 1.3 + 0.28 * up + 0.32 * curv
    f = cv2.GaussianBlur(f * m, (0, 0), 22) / np.maximum(cv2.GaussianBlur(m, (0, 0), 22), 1e-4)
    v = f[car > 0]
    lo, hi = np.percentile(v, 3), np.percentile(v, 98)
    f = np.clip((f - lo) / (hi - lo), 0, 1)
    return f * m


def shading(car, n, to_light=(-0.45, -0.5, -0.75)):
    """Soft key light from above and in front, on smoothed normals: only so the cloud reads as
    a solid shape."""
    m = car.astype(np.float32)
    ns = np.stack([cv2.GaussianBlur(n[..., i] * m, (0, 0), 4) for i in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
    L = np.array(to_light) / np.linalg.norm(to_light)
    return np.clip(ns @ L, 0, 1)


def ramp(t):
    t = np.clip(t, 0, 1)[..., None]
    a = np.clip(t * 2, 0, 1)
    b = np.clip(t * 2 - 1, 0, 1)
    low = FIELD_LOW * (1 - a) + FIELD_MID * a
    return low * (1 - b) + FIELD_HIGH * b


def extend_field(f, car, reach=160):
    """The field carried out past the body (nearest body value), for the smoke tint."""
    dist, idx = ndimage.distance_transform_edt(car == 0, return_indices=True)
    out = f[idx[0], idx[1]]
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 25)
    return out, dist


# points ------------------------------------------------------------------------------------
def sample_points(car, P, zs, spacing_px=12.0, seed=7):
    """Even points on the car's surface: one per 3D cell, then pairs closer than 0.75 of the
    spacing thinned. spacing_px is the gap at the car's nearest point, in work px."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(car > 0)
    pts = P[ys, xs]
    z = zs[ys, xs]
    cell = spacing_px * np.percentile(z, 1) / FOCAL
    keys = np.floor(pts / cell).astype(np.int64)
    keys -= keys.min(0)
    span = keys.max(0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    order = rng.permutation(len(flat))
    _, first = np.unique(flat[order], return_index=True)
    pick = order[first]
    tree = cKDTree(pts[pick])
    pairs = tree.query_pairs(0.75 * cell, output_type="ndarray")
    drop = np.zeros(len(pick), bool)
    for i, j in pairs[np.argsort(pairs[:, 0])]:
        if not drop[i]:
            drop[j] = True
    pick = pick[~drop]
    jitter = rng.uniform(-0.5, 0.5, (len(pick), 2))
    return xs[pick] + jitter[:, 0], ys[pick] + jitter[:, 1], z[pick]


def splat(shape, x, y, radius, colour, alpha):
    """Round anti-aliased points, added into a float RGB layer."""
    h, w = shape
    layer = np.zeros((h, w, 3), np.float64)
    R = int(np.ceil(radius.max() + 1))
    offs = np.arange(-R, R + 1)
    ox, oy = np.meshgrid(offs, offs)
    ox, oy = ox.ravel(), oy.ravel()
    cx, cy = np.round(x).astype(int), np.round(y).astype(int)
    px = cx[:, None] + ox[None]
    py = cy[:, None] + oy[None]
    dist = np.hypot(px - x[:, None], py - y[:, None])
    cover = np.clip(radius[:, None] + 0.5 - dist, 0, 1) * alpha[:, None]
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h) & (cover > 0)
    flat = (py * w + px)[ok]
    for c in range(3):
        acc = np.bincount(flat, weights=(cover * colour[:, c:c + 1])[ok], minlength=h * w)
        layer[..., c] = acc.reshape(h, w)
    return layer


# seam and composite ------------------------------------------------------------------------
def seam_mix(shape, t, top, bot, x0, x1):
    """0 in front of the seam (photo), 1 behind it (points), over SEAM_SOFT work px."""
    h, w = shape
    xc = x0 + t * (x1 - x0)
    ic = int(np.clip(round(xc), 0, w - 1))
    ymid = 0.5 * (top[ic] + bot[ic])
    half = 0.5 * (bot[ic] - top[ic])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    s = (yy - ymid) / half
    xs = xc + SEAM_LEAN * (yy - ymid) + SEAM_BOW * half * (1 - np.clip(s, -1.6, 1.6) ** 2)
    d = (xx - xs) * np.cos(np.arctan(SEAM_LEAN))
    u = np.clip((d + SEAM_SOFT / 2) / SEAM_SOFT, 0, 1)
    return u * u * (3 - 2 * u), xc


def smoke_alpha(img):
    """How much of a pixel is smoke: light and nearly grey (the blue paint stays out)."""
    lum = post.luma(img)
    mx, mn = img.max(-1), img.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    a = np.clip((lum - 0.12) / 0.45, 0, 1) * np.clip(1 - sat / 0.38, 0, 1)
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2)


def compose(base, car, field, shade, field_out, dist, pts, t, span):
    top, bot, x0, x1 = span
    h, w = car.shape
    mix, xc = seam_mix((h, w), t, top, bot, x0, x1)
    a = smoke_alpha(base)
    carf = cv2.GaussianBlur(car, (0, 0), 1.5)
    behind = mix * carf
    out = base * (1 - 0.9 * behind * (1 - a))[..., None]           # paint to near black, smoke kept

    x, y, z = pts
    xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
    m = mix[yi, xi]
    rng = np.random.default_rng(11)
    keep = rng.uniform(0, 1, len(x)) < np.clip(m, 0, 1) ** 1.2        # points thin out at the seam
    x, y, z, xi, yi, m = x[keep], y[keep], z[keep], xi[keep], yi[keep], m[keep]
    near = np.clip((z.max() - z) / (z.max() - z.min()), 0, 1)
    radius = 1.2 + 1.0 * near ** 1.2                                # work px: 0.6 to 1.1 px final
    lit = (0.62 + 0.68 * shade[yi, xi]) * (0.9 + 0.3 * near)       # soft light so the shape reads
    colour = ramp(field[yi, xi]) * lit[:, None] * 1.3
    layer = splat((h, w), x, y, radius, colour, np.sqrt(m))
    glow = cv2.GaussianBlur(layer, (0, 0), 3.0)
    layer = layer + 0.3 * glow
    out = out + layer * (1 - 0.55 * a)[..., None]                   # smoke drifts in front

    near_body = np.exp(-dist / 70.0) * mix                          # smoke near the body, behind the seam
    tint = ramp(field_out)
    tint = tint / np.maximum(post.luma(tint)[..., None], 1e-3)
    lum = post.luma(out)[..., None]
    wgt = (0.5 * a * near_body)[..., None]
    out = out * (1 - wgt) + np.clip(lum * tint, 0, 1) * wgt
    return np.clip(out, 0, 1), {"seam_x_work": float(xc), "points": int(keep.sum())}


# main --------------------------------------------------------------------------------------
def prepare(fresh=False):
    if os.path.exists(CACHE) and not fresh:
        z = np.load(CACHE)
        return z["img"], z["car"], z["disp"], int(z["top"])
    t0 = time.time()
    src = clean.clean(post.read(SRC)[..., :3], "kling-c2-closeup")
    img, top = canvas(src)
    work_src = img[top:top + int(round(src.shape[0] * SCALE))]
    car_w, disp_w = car_and_depth(work_src)
    car = np.zeros(img.shape[:2], np.float32)
    disp = np.zeros(img.shape[:2], np.float32)
    car[top:top + car_w.shape[0]] = car_w
    disp[top:top + disp_w.shape[0]] = disp_w
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, img=img.astype(np.float32), car=car, disp=disp, top=top)
    print(f"prepared in {time.time() - t0:.0f} s")
    return img, car, disp, top


def main():
    fresh = "--fresh" in sys.argv
    t0 = time.time()
    img, car, disp, top = prepare(fresh)
    img = img.astype(np.float64)
    zs, P, n = lift(car, disp)
    span = column_span(car)
    field = field_map(car, n, span[0], span[1])
    shade = shading(car, n)
    field_out, dist = extend_field(field, car)
    pts = sample_points(car, P, zs)
    print(f"{len(pts[0])} points on the car, {time.time() - t0:.0f} s")
    for t in SEAMS:
        t1 = time.time()
        out, info = compose(img, car, field, shade, field_out, dist, pts, t, span)
        slug = f"c-view-{int(t * 100)}"
        wide = cv2.resize(out[CROP_16_11:CROP_16_11 + 2200], post.SIZE, interpolation=cv2.INTER_AREA)
        four = cv2.resize(out, (1467, 1100), interpolation=cv2.INTER_AREA)
        p_wide = os.path.join(OUT, f"home-a02-pilot-{slug}-1600x1100.png")
        p_four = os.path.join(OUT, f"home-a02-pilot-{slug}-4x3-1467x1100.png")
        post.write_png16(p_wide, wide)
        post.write_png16(p_four, four)
        notes = {
            "source": "pilot/kling/kling-c2-closeup.png (paid Kling plan, commercial use)",
            "seam_at_car_length": t,
            "seam_measure": "share of the car's length as seen in the frame, nose to tail",
            "points_behind_seam": info["points"],
            "canvas_work_px": [3200, 2400], "rows_added_work_px": list(EXTEND),
            "crop_16_11_work_px": [0, CROP_16_11, 3200, 2200],
            "four_3": os.path.basename(p_four),
            "models": {"depth": "Depth Anything V2 Small (Apache-2.0)", "mask": "IS-Net general use (Apache-2.0)"},
            "note": "Points and field are an illustration drawn from estimated depth, not a model output",
            "seconds": round(time.time() - t1, 1),
        }
        with open(os.path.splitext(p_wide)[0] + ".json", "w") as fh:
            json.dump({"file": os.path.basename(p_wide), **notes}, fh, indent=2)
        print(slug, info, f"{time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
