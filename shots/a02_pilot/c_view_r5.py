"""Route C "The Model's View", round 5: the 55% still, with the car fully a point cloud behind the seam.

Builds on c_view.py (canvas, clean-up, depth, car mask, depth to 3D) and c_view_r4.py (the
curved seam along the door shut-line, the flow field, the wheel detail). What changes:
    car     behind the seam the paint and the glass go near black; only the smoke crossing the
            car is kept (light, grey, and not the paint's blue), so the points are the car on
            that side. Tunnel, floor and smoke around the car are untouched.
    points  a curved grid on the body, not a screen grid: "ribs" are cuts across the car's
            length axis (from the 3D points), so they bend over the roof and down the tail;
            along each rib, points sit at fixed 3D steps up the surface from the sill, so the
            points also line up along the body. The wheel and its arch get rings instead.
            Round 4's spacing; brighter, white-blue; a few larger points.
    seam    no glow: the seam is only the points thinning into the photo along the shut-line
            while the paint fades over the same ~80 px.
    field   as round 4 (gold only on the strongest areas), without the A-pillar term, a little
            more contrast, and quieter right at the seam.

Outputs (pilot/a02/masters/):
    home-a02-pilot-c-view-r5-55-1600x1100.png (+ .json), home-a02-pilot-c-view-r5-55-4x3-1467x1100.png

    python shots/a02_pilot/c_view_r5.py [--fresh]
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
import c_view_r4 as r4  # noqa: E402
import post  # noqa: E402

SEAM = 0.55
DISSOLVE = 160                                      # work px (80 px in the final image)
TINT_REACH = 80                                     # work px (40 px in the final image)
ROW_PX = 15.0                                       # grid step at the car's nearest part, work px (as round 4)
MIN_GAP = 5.0                                       # work px: no two points closer on screen
RIB_STEP = 1.4                                      # ribs this many grid steps apart: the flank is seen
                                                    # at an angle, so this keeps screen cells near square
ARCH_BAND = (1.0, 1.24)                             # arch rings, in wheel radii
BIG_SHARE = 0.03                                    # share of points drawn larger
FIELD_STOPS = [(0.0, (0x78, 0xB0, 0xF2)), (0.42, (0xAE, 0xD0, 0xF7)), (0.72, (0xEE, 0xF5, 0xFD)),
               (0.88, (0xF2, 0xEC, 0xD9)), (1.0, (0xE2, 0xAE, 0x4A))]


def ramp(t):
    t = np.clip(t, 0, 1)
    xs = [s for s, _ in FIELD_STOPS]
    cols = np.array([c for _, c in FIELD_STOPS]) / 255.0
    return np.stack([np.interp(t, xs, cols[:, i]) for i in range(3)], -1)


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def norm_blur(a, m, sigma):
    return cv2.GaussianBlur((a * m).astype(np.float32), (0, 0), sigma) / np.maximum(
        cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma), 1e-4)


def wheels():
    """Wheel ellipses on the work canvas: centre, axes."""
    out = []
    for (cx, cy), (ax, ay) in cv.WHEELS:
        out.append((cx * cv.SCALE, cy * cv.SCALE + cv.EXTEND[0], ax * cv.SCALE, ay * cv.SCALE))
    return out


def wheel_radius(shape, wheel):
    h, w = shape
    cx, cy, ax, ay = wheel
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2), yy


# the car behind the seam -------------------------------------------------------------------
def smoke_only(img):
    """How much of a car pixel is smoke: light, and not the paint's blue. Paint, glass and the
    dim reflections in them stay below the threshold and go dark."""
    lum = post.luma(img)
    blue = img[..., 2] / np.maximum(img[..., 0], 1e-3)
    a = np.clip((lum - 0.22) / 0.30, 0, 1) * np.clip((1.75 - blue) / 0.35, 0, 1)
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)


# points ------------------------------------------------------------------------------------
def length_coord(car, P):
    """3D distance along the car's length axis (first principal axis of its points), nose to
    tail, smoothed so depth noise doesn't wrinkle the ribs."""
    m = car > 0.5
    pts = P[m][::40]
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    s = (P - c) @ axis
    ys, xs = np.nonzero(m)
    if np.corrcoef(xs[::40], s[m][::40])[0, 1] < 0:
        s, axis = -s, -axis
    return norm_blur(s, m, 14), axis


def surface_height(car, P, zs, bot, cell):
    """3D distance up the surface from a smooth sill line, in grid steps, column by column.
    A surface turning away gets up to 2.5 times more steps per pixel, never more."""
    h, w = car.shape
    m = car.astype(np.float32)
    unit = np.maximum(zs, 1e-3) / cv.FOCAL
    step = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
    stretch = np.nan_to_num(np.clip(step / unit, 1.0, 2.5), nan=1.0)
    stretch = norm_blur(stretch, m, 25)
    rate = (unit * stretch / cell).astype(np.float32)
    sill = r4.sill_line(car, bot)
    above = np.arange(h)[:, None] < sill[None]
    up = np.cumsum((rate * above)[::-1], axis=0)[::-1]
    down = np.cumsum(rate * ~above, axis=0)
    return np.where(above, up, -down)


def rib_points(s, v, mask, cell):
    """Grid points: ribs are levels of s every RIB_STEP cells, points where v crosses whole steps."""
    xs_all, ys_all = [], []
    vals = s[mask]
    step = RIB_STEP * cell
    levels = np.arange(np.floor(vals.min() / step) + 0.5, vals.max() / step, 1.0) * step
    for lev in levels:
        for c in measure.find_contours(s, lev, mask=mask):
            if len(c) < 3:
                continue
            vc = ndimage.map_coordinates(v, c.T, order=1)
            k0, k1 = np.floor(vc[:-1]), np.floor(vc[1:])
            i = np.nonzero(k0 != k1)[0]
            if not len(i):
                continue
            lv = np.maximum(k0[i], k1[i])
            t = (lv - vc[i]) / (vc[i + 1] - vc[i])
            pos = c[i] + t[:, None] * (c[i + 1] - c[i])
            ys_all.append(pos[:, 0])
            xs_all.append(pos[:, 1])
    return np.concatenate(xs_all), np.concatenate(ys_all), len(levels)


def ring_points(car, zs, wheel, r_lo, r_hi, cell, keep):
    """Rings concentric with a wheel: one every cell of 3D radius, points every cell along them."""
    cx, cy, ax, ay = wheel
    h, w = car.shape
    z = zs[int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))]
    R = ay * z / cv.FOCAL                                 # 3D wheel radius (upright, so no foreshortening)
    dr = cell / R
    xs, ys = [], []
    for k, r in enumerate(np.arange(r_lo + 0.5 * dr, r_hi, dr)):
        n = int(round(2 * np.pi * r * R / cell))
        if n < 4:
            continue
        th = (np.arange(n) + 0.5 * (k % 2)) * 2 * np.pi / n
        x, y = cx + r * ax * np.cos(th), cy + r * ay * np.sin(th)
        xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
        ok = keep[yi, xi]
        xs.append(x[ok])
        ys.append(y[ok])
    return np.concatenate(xs), np.concatenate(ys)


def body_points(car, P, zs, bot):
    h, w = car.shape
    cell = ROW_PX * np.percentile(zs[car > 0], 1) / cv.FOCAL
    s, axis = length_coord(car, P)
    v = surface_height(car, P, zs, bot, cell)
    mask = cv2.erode((car > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    body = mask.copy()
    ring_x, ring_y = [], []
    for wh in wheels():
        r, yy = wheel_radius((h, w), wh)
        body &= r > ARCH_BAND[1]
        x, y = ring_points(car, zs, wh, 0.12, 1.0, cell, mask & (r < 1.0))
        ring_x.append(x)
        ring_y.append(y)
        arch = mask & (r >= ARCH_BAND[0]) & (yy < wh[1] + 0.35 * wh[3])
        x, y = ring_points(car, zs, wh, ARCH_BAND[0], ARCH_BAND[1], cell, arch)
        ring_x.append(x)
        ring_y.append(y)
        body |= mask & (r > 1.0) & ~arch                    # below the arch: body grid again
    bx, by, ribs = rib_points(s, v, body, cell)
    x = np.concatenate([bx] + ring_x)
    y = np.concatenate([by] + ring_y)
    # no two points too close on screen (where the surface turns away the grid crowds)
    tree = cKDTree(np.stack([x, y], -1))
    pairs = tree.query_pairs(MIN_GAP, output_type="ndarray")
    drop = np.zeros(len(x), bool)
    for i, j in pairs[np.argsort(pairs[:, 0])]:
        if not drop[i]:
            drop[j] = True
    x, y = x[~drop], y[~drop]
    xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
    return x, y, zs[yi, xi], {"ribs": ribs, "axis": [round(float(a), 3) for a in axis],
                               "grid_points": int(len(x))}


# field -------------------------------------------------------------------------------------
def flow_field(car, n, span):
    """Round 4's field without the A-pillar term, with a little more contrast."""
    top, bot, x0, x1 = span
    h, w = car.shape
    m = car.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ns = np.stack([cv2.GaussianBlur(n[..., i] * m, (0, 0), 10) for i in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
    curv = np.sqrt((np.gradient(ns, axis=1) ** 2).sum(-1) + (np.gradient(ns, axis=0) ** 2).sum(-1))
    curv = np.clip(curv / (np.percentile(curv[car > 0], 95) + 1e-9), 0, 1)
    height = np.clip((bot[None] - yy) / np.maximum(bot - top, 1)[None], 0, 1)
    roof = height ** 4
    arch = np.zeros((h, w), np.float32)
    for cx, cy, ax, ay in wheels():
        r = np.sqrt(((xx - cx) / (1.1 * ax)) ** 2 + ((yy - cy) / (1.1 * ay)) ** 2)
        upper = np.clip((cy + 0.33 * ay - yy) / (0.33 * ay), 0, 1)
        arch = np.maximum(arch, np.exp(-((r - 1.0) / 0.10) ** 2) * upper)
    right = np.where(car.any(1), w - 1 - car[:, ::-1].argmax(1), 0).astype(np.float32)
    right = ndimage.gaussian_filter1d(right, 20)
    rear = np.exp(-np.clip(right[:, None] - xx, 0, None) / 70.0)
    f = 0.30 * curv + 0.55 * roof + 0.35 * arch + 0.45 * rear
    f = norm_blur(f, m, 28)
    v = f[car > 0]
    lo, hi = np.percentile(v, 10), np.percentile(v, 99.4)
    return np.clip((f - lo) / (hi - lo), 0, 1) ** 1.3 * m


# composite ---------------------------------------------------------------------------------
def detail_map(base, car):
    """Round 4's wheel detail (spokes stay visible), but nearly even on the body, so the
    paint's reflections don't speckle the grid."""
    lum = post.luma(base).astype(np.float32)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 12)
    out = np.clip(0.97 + 1.0 * hp, 0.9, 1.08)
    h, w = car.shape
    for wh in wheels():
        r, _ = wheel_radius((h, w), wh)
        inside = r < 1
        v = lum[inside]
        lo, hi = np.percentile(v, 25), np.percentile(v, 97)
        wheel = 0.3 + 1.2 * np.clip((lum - lo) / (hi - lo), 0, 1)
        soft = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 8)
        out = out * (1 - soft) + wheel * soft
    return out


def compose(base, car, field, pts, t, span):
    top, bot, x0, x1 = span
    h, w = car.shape
    d, seam_x = r4.seam_distance((h, w), t, x0, x1)
    a = cv.smoke_alpha(base)
    carf = cv2.GaussianBlur(car, (0, 0), 3)
    fade = smoothstep((d + DISSOLVE / 2) / DISSOLVE) * carf             # same band the points thin over
    keep_smoke = smoke_only(base)
    dark = base * (keep_smoke + 0.05 * (1 - keep_smoke))[..., None]
    out = base * (1 - fade[..., None]) + dark * fade[..., None]
    detail = detail_map(base, car)
    quiet = 0.4 + 0.6 * smoothstep(d / 220.0)                          # no bright band at the seam
    f_map = field * quiet

    x, y, z = pts
    xi, yi = np.clip(np.round(x).astype(int), 0, w - 1), np.clip(np.round(y).astype(int), 0, h - 1)
    rng = np.random.default_rng(23)
    dd = d[yi, xi] + rng.normal(0, 22, len(x))                           # ragged, scattering edge
    p = np.clip((dd + DISSOLVE / 2) / DISSOLVE, 0, 1)
    keep = rng.uniform(0, 1, len(x)) < p ** 1.6
    x, y, z, xi, yi, p = x[keep], y[keep], z[keep], xi[keep], yi[keep], p[keep]
    near = np.clip((z.max() - z) / (z.max() - z.min()), 0, 1)
    radius = 1.6 + 1.3 * near ** 1.3                                     # 0.8 to 1.45 px final
    big = rng.uniform(0, 1, len(x)) < BIG_SHARE
    radius[big] *= 1.6
    f = f_map[yi, xi]
    lit = (0.74 + 0.5 * f) * (0.84 + 0.36 * near) * detail[yi, xi]
    colour = ramp(f) * lit[:, None] * 1.5
    colour[big] *= 1.12
    layer = cv.splat((h, w), x, y, radius, colour, 0.4 + 0.6 * p)
    out = out + layer * (1 - 0.5 * a)[..., None]

    behind = (car > 0) & (d > -DISSOLVE / 2)
    dist = ndimage.distance_transform_edt(~behind)
    near_pts = np.clip(1 - dist / TINT_REACH, 0, 1) ** 2 * (dist > 0)
    f_out, _ = cv.extend_field(f_map, behind.astype(np.float32))
    tint = ramp(f_out)
    tint = tint / np.maximum(post.luma(tint)[..., None], 1e-3)
    lum = post.luma(out)[..., None]
    wgt = (0.55 * a * near_pts)[..., None]
    out = out * (1 - wgt) + np.clip(lum * tint, 0, 1) * wgt
    return np.clip(out, 0, 1), {"seam_x_mid_work": float(np.interp(1180, np.arange(h), seam_x)),
                                "points": int(keep.sum()), "larger": int(big.sum())}


def main():
    t0 = time.time()
    img, car, disp, top = cv.prepare("--fresh" in sys.argv)
    img = img.astype(np.float64)
    zs, P, n = cv.lift(car, disp)
    span = cv.column_span(car)
    field = flow_field(car, n, span)
    x, y, z, grid = body_points(car, P, zs, span[1])
    print(f"grid {grid}, {time.time() - t0:.0f} s")
    t1 = time.time()
    out, info = compose(img, car, field, (x, y, z), SEAM, span)
    slug = f"c-view-r5-{int(round(SEAM * 100))}"
    p_wide = os.path.join(cv.OUT, f"home-a02-pilot-{slug}-1600x1100.png")
    post.write_png16(p_wide, cv2.resize(out[cv.CROP_16_11:cv.CROP_16_11 + 2200], post.SIZE,
                                        interpolation=cv2.INTER_AREA))
    p_four = os.path.join(cv.OUT, f"home-a02-pilot-{slug}-4x3-1467x1100.png")
    post.write_png16(p_four, cv2.resize(out, (1467, 1100), interpolation=cv2.INTER_AREA))
    notes = {
        "file": os.path.basename(p_wide),
        "four_3": os.path.basename(p_four),
        "source": "pilot/kling/kling-c2-closeup.png (paid Kling plan, commercial use)",
        "seam_at_car_length": SEAM,
        "seam_measure": "share of the car's length as seen in the frame, nose to tail, at mid-door height",
        "seam_shape": "front door shut-line traced on the picture, moved along the car",
        "points_grid": "ribs across the car's length axis, steps up the surface from the sill; rings on wheels and arches",
        "points_drawn": info["points"], "points_larger": info["larger"], **grid,
        "crop_16_11_work_px": [0, cv.CROP_16_11, 3200, 2200],
        "models": {"depth": "Depth Anything V2 Small (Apache-2.0)", "mask": "IS-Net general use (Apache-2.0)"},
        "note": "Points and field are an illustration drawn from estimated depth, not a model output",
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.splitext(p_wide)[0] + ".json", "w") as fh:
        json.dump(notes, fh, indent=2)
    print(slug, info, f"{time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
