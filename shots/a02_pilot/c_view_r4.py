"""Route C "The Model's View", round 4: the 55% still refined, plus a 60% one to compare.

Shares the canvas, clean-up, depth, car mask and depth-to-3D steps with c_view.py. What changes:
    seam    curved like the front door's shut-line (traced on the picture: down the A-pillar,
            then down the door's leading edge), moved along the car to 55 or 60% of its length
            as seen in the frame. Over about 80 px the points scatter out into the photo while
            the paint behind the seam fades to near black.
    points  about half as many, in even rows that run along the body like a scan: each row
            is a fixed 3D distance up the surface from the sill, and points sit at a fixed 3D
            spacing along it. A little larger and brighter near the lens. No random jitter.
    field   an illustration, not a result: bright where the air meets and turns (roof curve,
            A-pillar, wheel arches, rear edge, curved surfaces), cool on calm flanks; mostly
            blue and white points, gold only on the strongest few areas.
    smoke   beside the points the smoke takes a faint tint of the field, gone within ~40 px.

Outputs (pilot/a02/masters/):
    home-a02-pilot-c-view-r4-55-1600x1100.png (+ .json) and home-a02-pilot-c-view-r4-55-4x3-1467x1100.png
    home-a02-pilot-c-view-r4-60-1600x1100.png (+ .json)

    python shots/a02_pilot/c_view_r4.py [--fresh]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_view as cv  # noqa: E402
import post  # noqa: E402

VERSIONS = [(0.55, True), (0.60, False)]           # seam, also write the 4:3 framing
DISSOLVE = 160                                      # work px (80 px in the final image)
TINT_REACH = 80                                     # work px (40 px in the final image)
ROW_PX = 15.0                                       # row and point spacing at the car's nearest part, work px
# Front door shut-line on the work canvas (3200x2400), roof to sill: down the A-pillar to the
# belt line, then down the door's leading edge.
SHUT_LINE = [(2165, 560), (2075, 690), (1990, 812), (2035, 930), (2062, 1060), (2078, 1190),
             (2092, 1320), (2104, 1440), (2110, 1600)]
A_PILLAR = ((2165, 560), (1990, 812))
FIELD_STOPS = [(0.0, (0x3D, 0x7F, 0xD9)), (0.45, (0x6F, 0xA6, 0xE6)), (0.74, (0xE3, 0xEC, 0xF5)),
               (0.88, (0xE6, 0xE4, 0xD6)), (1.0, (0xD9, 0xA4, 0x41))]


def ramp(t):
    t = np.clip(t, 0, 1)
    xs = [s for s, _ in FIELD_STOPS]
    cols = np.array([c for _, c in FIELD_STOPS]) / 255.0
    return np.stack([np.interp(t, xs, cols[:, i]) for i in range(3)], -1)


# seam --------------------------------------------------------------------------------------
def seam_curve(h, shift):
    """x of the seam for every row, the shut-line moved `shift` px along the car."""
    ys = np.array([p[1] for p in SHUT_LINE], float)
    xs = np.array([p[0] for p in SHUT_LINE], float) + shift
    rows = np.arange(h, dtype=float)
    x = np.interp(rows, ys, xs)                      # constant above the roof and below the sill
    return ndimage.gaussian_filter1d(x, 25)


def seam_distance(shape, t, x0, x1):
    """Signed distance from the seam (work px), positive behind it, and the seam's own place."""
    h, w = shape
    ref = np.interp(1180, [p[1] for p in SHUT_LINE], [p[0] for p in SHUT_LINE])   # mid door height
    target = x0 + t * (x1 - x0)
    xs = seam_curve(h, target - ref)
    slope = np.gradient(xs)
    d = (np.arange(w)[None, :] - xs[:, None]) / np.sqrt(1 + slope[:, None] ** 2)
    return d, xs


# points ------------------------------------------------------------------------------------
def scan_rows(car, P, zs, bot):
    """Points in rows along the body, like a scan. g counts rows up the surface from a smooth
    sill line, column by column: one row per `cell` of 3D height, where the 3D length per pixel
    comes from the depth (a turning-away surface gets up to 1.6 times more rows, never more, so
    depth noise can't stack them). Along each row, points sit every `cell` of 3D length."""
    h, w = car.shape
    cell = ROW_PX * np.percentile(zs[car > 0], 1) / cv.FOCAL
    unit = np.maximum(zs, 1e-3) / cv.FOCAL                              # 3D size of one pixel, facing the lens
    m = car.astype(np.float32)
    step = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
    stretch = np.nan_to_num(np.clip(step / unit, 1.0, 1.6), nan=1.0)
    stretch = cv2.GaussianBlur(stretch * m, (0, 0), 15) / np.maximum(cv2.GaussianBlur(m, (0, 0), 15), 1e-4)
    rate = (unit * np.clip(stretch, 1.0, 1.6) / cell).astype(np.float32)   # rows per pixel
    sill = sill_line(car, bot)
    yy = np.arange(h)[:, None]
    above = yy < sill[None]
    up = np.cumsum((rate * above)[::-1], axis=0)[::-1]
    down = np.cumsum(rate * ~above, axis=0)
    g = np.where(above, up, -down)
    mask = cv2.erode(car.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    xs_all, ys_all = [], []
    levels = np.arange(np.floor(g[mask].min()) + 0.5, g[mask].max(), 1.0)
    for k, lev in enumerate(levels):
        for c in measure.find_contours(g, lev, mask=mask):
            if len(c) < 3:
                continue
            seg = np.diff(c, axis=0)
            mid = 0.5 * (c[1:] + c[:-1])
            u = ndimage.map_coordinates(unit, mid.T, order=1)
            st = ndimage.map_coordinates(stretch, mid.T, order=1)
            s = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]) * u * st)]) / cell
            if s[-1] < 1:
                continue
            at = np.arange(0.5 * (k % 2), s[-1], 1.0)
            ys_all.append(np.interp(at, s, c[:, 0]))
            xs_all.append(np.interp(at, s, c[:, 1]))
    x, y = np.concatenate(xs_all), np.concatenate(ys_all)
    xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
    return x, y, zs[yi, xi], len(levels)


def sill_line(car, bot):
    """A smooth line along the sill: the car's lower edge between and beside the wheels,
    fitted with a parabola so the wheels don't bend it."""
    h, w = car.shape
    xs = np.arange(w)
    good = car.any(0)
    for (cx, cy), (ax, ay) in cv.WHEELS:
        cx, ax = cx * cv.SCALE, ax * cv.SCALE * 1.25
        good &= np.abs(xs - cx) > ax
    c = np.polyfit(xs[good], bot[good], 2)
    return np.polyval(c, xs) - 6


# field -------------------------------------------------------------------------------------
def flow_field(car, n, span):
    top, bot, x0, x1 = span
    h, w = car.shape
    m = car.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ns = np.stack([cv2.GaussianBlur(n[..., i] * m, (0, 0), 10) for i in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
    curv = np.sqrt((np.gradient(ns, axis=1) ** 2).sum(-1) + (np.gradient(ns, axis=0) ** 2).sum(-1))
    curv = np.clip(curv / (np.percentile(curv[car > 0], 95) + 1e-9), 0, 1)
    height = np.clip((bot[None] - yy) / np.maximum(bot - top, 1)[None], 0, 1)
    roof = height ** 4                                                   # the roof's curve
    arch = np.zeros((h, w), np.float32)
    for (cx, cy), (ax, ay) in cv.WHEELS:                                 # wheel arch lips
        cx, cy = cx * cv.SCALE, cy * cv.SCALE + cv.EXTEND[0]
        ax, ay = ax * cv.SCALE * 1.1, ay * cv.SCALE * 1.1
        r = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
        upper = np.clip((cy + 0.3 * ay - yy) / (0.3 * ay), 0, 1)
        arch = np.maximum(arch, np.exp(-((r - 1.0) / 0.10) ** 2) * upper)
    (ax0, ay0), (ax1, ay1) = A_PILLAR                                     # A-pillar
    vx, vy = ax1 - ax0, ay1 - ay0
    u = np.clip(((xx - ax0) * vx + (yy - ay0) * vy) / (vx * vx + vy * vy), 0, 1)
    dp = np.hypot(xx - (ax0 + u * vx), yy - (ay0 + u * vy))
    pillar = np.exp(-(dp / 35.0) ** 2)
    right = np.where(car.any(1), w - 1 - car[:, ::-1].argmax(1), 0).astype(np.float32)
    right = ndimage.gaussian_filter1d(right, 20)
    rear = np.exp(-np.clip(right[:, None] - xx, 0, None) / 70.0)        # the tail's edge
    f = 0.30 * curv + 0.55 * roof + 0.55 * arch + 0.6 * pillar + 0.45 * rear
    f = cv2.GaussianBlur(f * m, (0, 0), 28) / np.maximum(cv2.GaussianBlur(m, (0, 0), 28), 1e-4)
    v = f[car > 0]
    lo, hi = np.percentile(v, 5), np.percentile(v, 99.6)
    return np.clip((f - lo) / (hi - lo), 0, 1) * m


# composite ---------------------------------------------------------------------------------
def detail_map(base, car):
    """Point brightness from the picture's own light and dark, so the wheels keep their spokes
    and the body its few hard lines: strong inside the wheels, faint elsewhere."""
    h, w = car.shape
    lum = post.luma(base).astype(np.float32)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 12)
    body = np.clip(0.9 + 2.5 * hp, 0.7, 1.25)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = body.copy()
    for (cx, cy), (ax, ay) in cv.WHEELS:
        cx, cy = cx * cv.SCALE, cy * cv.SCALE + cv.EXTEND[0]
        ax, ay = ax * cv.SCALE, ay * cv.SCALE
        inside = (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2) < 1
        v = lum[inside]
        lo, hi = np.percentile(v, 25), np.percentile(v, 97)
        wheel = 0.3 + 1.2 * np.clip((lum - lo) / (hi - lo), 0, 1)
        soft = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 8)
        out = out * (1 - soft) + wheel * soft
    return out


def compose(base, car, field, pts, t, span):
    top, bot, x0, x1 = span
    h, w = car.shape
    d, seam_x = seam_distance((h, w), t, x0, x1)
    a = cv.smoke_alpha(base)
    carf = cv2.GaussianBlur(car, (0, 0), 1.5)
    u = np.clip(d / DISSOLVE, 0, 1)
    fade = u * u * (3 - 2 * u)                                          # paint darkens behind the seam
    out = base * (1 - 0.94 * fade * carf * (1 - a))[..., None]
    detail = detail_map(base, car)

    x, y, z = pts
    xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
    rng = np.random.default_rng(21)
    dd = d[yi, xi] + rng.normal(0, 22, len(x))                           # ragged, scattering edge
    p = np.clip((dd + DISSOLVE / 2) / DISSOLVE, 0, 1)
    keep = rng.uniform(0, 1, len(x)) < p ** 1.6
    x, y, z, xi, yi, p = x[keep], y[keep], z[keep], xi[keep], yi[keep], p[keep]
    near = np.clip((z.max() - z) / (z.max() - z.min()), 0, 1)
    radius = 1.4 + 1.3 * near ** 1.3                                     # 0.7 to 1.35 px final
    f = field[yi, xi]
    lit = (0.62 + 0.55 * f) * (0.82 + 0.38 * near) * detail[yi, xi]
    colour = ramp(f) * lit[:, None] * 1.25
    layer = cv.splat((h, w), x, y, radius, colour, 0.35 + 0.65 * p)
    layer = layer + 0.1 * cv2.GaussianBlur(layer, (0, 0), 2.5)
    out = out + layer * (1 - 0.5 * a)[..., None]

    behind = (car > 0) & (d > -DISSOLVE / 2)                            # where points are
    dist = ndimage.distance_transform_edt(~behind)
    near_pts = np.clip(1 - dist / TINT_REACH, 0, 1) ** 2 * (dist > 0)
    f_out, _ = cv.extend_field(field, behind.astype(np.float32))
    tint = ramp(f_out)
    tint = tint / np.maximum(post.luma(tint)[..., None], 1e-3)
    lum = post.luma(out)[..., None]
    wgt = (0.55 * a * near_pts)[..., None]
    out = out * (1 - wgt) + np.clip(lum * tint, 0, 1) * wgt
    return np.clip(out, 0, 1), {"seam_x_mid_work": float(np.interp(1180, np.arange(h), seam_x)),
                                "points": int(keep.sum())}


def main():
    t0 = time.time()
    img, car, disp, top = cv.prepare("--fresh" in sys.argv)
    img = img.astype(np.float64)
    zs, P, n = cv.lift(car, disp)
    span = cv.column_span(car)
    field = flow_field(car, n, span)
    x, y, z, rows = scan_rows(car, P, zs, span[1])
    print(f"{len(x)} points in {rows} rows, {time.time() - t0:.0f} s")
    for t, four in VERSIONS:
        t1 = time.time()
        out, info = compose(img, car, field, (x, y, z), t, span)
        slug = f"c-view-r4-{int(round(t * 100))}"
        p_wide = os.path.join(cv.OUT, f"home-a02-pilot-{slug}-1600x1100.png")
        post.write_png16(p_wide, cv2.resize(out[cv.CROP_16_11:cv.CROP_16_11 + 2200], post.SIZE,
                                            interpolation=cv2.INTER_AREA))
        notes = {
            "source": "pilot/kling/kling-c2-closeup.png (paid Kling plan, commercial use)",
            "seam_at_car_length": t,
            "seam_measure": "share of the car's length as seen in the frame, nose to tail, at mid-door height",
            "seam_shape": "front door shut-line traced on the picture, moved along the car",
            "points_drawn": info["points"], "rows": rows,
            "crop_16_11_work_px": [0, cv.CROP_16_11, 3200, 2200],
            "models": {"depth": "Depth Anything V2 Small (Apache-2.0)", "mask": "IS-Net general use (Apache-2.0)"},
            "note": "Points and field are an illustration drawn from estimated depth, not a model output",
        }
        if four:
            p_four = os.path.join(cv.OUT, f"home-a02-pilot-{slug}-4x3-1467x1100.png")
            post.write_png16(p_four, cv2.resize(out, (1467, 1100), interpolation=cv2.INTER_AREA))
            notes["four_3"] = os.path.basename(p_four)
        notes["seconds"] = round(time.time() - t1, 1)
        with open(os.path.splitext(p_wide)[0] + ".json", "w") as fh:
            json.dump({"file": os.path.basename(p_wide), **notes}, fh, indent=2)
        print(slug, info, f"{time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
