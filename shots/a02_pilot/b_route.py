"""Route B stills for the A-02 pilot, from the two generated frames in pilot/kling/.

B1 cinematic: kling-b1-cinematic.png graded to the brand dark look and cropped to 16:11.
    Nothing else is added; the crop also leaves out the generator's corner marks.
B2 physics panel: kling-b2-base.png with our framed panel over the rear half of the car. The
    car's outline is segmented in that region, a 2D distance field is built round it, and
    lines that follow the body plus a soft blue-to-gold tint are drawn inside the frame only.
    The field and the lines are ours (computed here), never drawn by a generator.

    python shots/a02_pilot/b_route.py            # both, 1600x1100 masters
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KLING = os.path.join(ROOT, "pilot", "kling")
OUT = os.path.join(ROOT, "pilot", "a02", "masters")
W, H = post.SIZE
WORK = 2                                    # draw at twice the size, then reduce: smooth 1 px lines

# Where the generator's corner marks sit in both 5440x3072 frames (left out by the crops).
MARK_TOP_LEFT = (0, 0, 200, 200)           # x0, y0, x1, y1
MARK_BOTTOM_RIGHT = (4700, 2830, 5440, 3072)


def name(slug):
    return os.path.join(OUT, f"home-a02-pilot-{slug}-{W}x{H}.png")


def record(path, notes):
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump({"file": os.path.basename(path), **notes}, fh, indent=2)


# B1 ----------------------------------------------------------------------------------------
def b1():
    src = post.read(os.path.join(KLING, "kling-b1-cinematic.png"))
    # 16:11 crop that ends above the bottom-right mark and starts right of the top-left one,
    # centred on the car so it also sits inside the 4:3 centre crop
    ch = MARK_BOTTOM_RIGHT[1] - 10
    cw = int(round(ch * 16 / 11))
    car_centre = 3075
    x0 = int(np.clip(car_centre - cw / 2, MARK_TOP_LEFT[2] + 1, src.shape[1] - cw))
    part = src[0:ch, x0:x0 + cw]
    img = cv2.resize(part, (W, H), interpolation=cv2.INTER_AREA)
    img = post.brand_grade(img)
    path = name("b1-cinematic")
    post.write_png16(path, img)
    record(path, {"source": "pilot/kling/kling-b1-cinematic.png", "crop_px": [x0, 0, cw, ch],
                  "steps": ["16:11 crop", "brand grade (post.brand_grade)"], "added": "nothing"})
    return path


# B2 ----------------------------------------------------------------------------------------
def extend_wall(src, rows, blend=(190, 270)):
    """Add `rows` of plain studio wall above the frame by continuing each column's gentle
    gradient (fitted on the empty wall), with matching grain. The first rows of the original
    (where its top-left mark sits) fade into the continued wall."""
    fit_rows = np.arange(260, 640)
    wall = src[fit_rows]
    y = fit_rows.astype(float)
    ym = y.mean()
    slope = ((y - ym)[:, None, None] * (wall - wall.mean(0))).sum(0) / ((y - ym) ** 2).sum()
    level = wall.mean(0)
    k = (301, 1)
    slope = cv2.GaussianBlur(slope.astype(np.float32), k, 0).astype(float)
    level = cv2.GaussianBlur(level.astype(np.float32), k, 0).astype(float)
    resid = wall - (level + slope * (y - ym)[:, None, None])
    grain = float(resid.std())
    new_y = np.arange(-rows, blend[1]).astype(float)
    fade_slope = np.clip(slope, -2e-5, 2e-5)
    synth = level[None] + fade_slope[None] * (new_y - ym)[:, None, None]
    rng = np.random.default_rng(4)
    noise = rng.normal(0.0, 1.0, synth.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.8) * (grain / max(float(np.std(cv2.GaussianBlur(
        rng.normal(0, 1, (256, 256)).astype(np.float32), (0, 0), 0.8))), 1e-6))
    synth = synth + noise[..., None] * 0.6
    out = np.concatenate([synth[:rows], src], axis=0)
    a = np.clip((np.arange(blend[1]) - blend[0]) / (blend[1] - blend[0]), 0.0, 1.0)[:, None, None]
    out[rows:rows + blend[1]] = synth[rows:] * (1.0 - a) + src[:blend[1]] * a
    return out


def segment_car(img, rect):
    """Car mask from GrabCut seeded with a box round the car, cleaned up (largest part, holes
    filled, edges smoothed)."""
    small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    bgr = (np.clip(small[..., ::-1], 0, 1) * 255).astype(np.uint8)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    r = tuple(int(v / 2) for v in rect)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, r, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    car = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    car = cv2.morphologyEx(car, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(car)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    car = np.where(labels == keep, 255, 0).astype(np.uint8)
    flood = car.copy()
    cv2.floodFill(flood, np.zeros((car.shape[0] + 2, car.shape[1] + 2), np.uint8), (0, 0), 255)
    car = car | cv2.bitwise_not(flood)
    car = cv2.resize(car, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    car = cv2.GaussianBlur(car, (0, 0), 1.5)
    return car > 127


def streamlines(dist, seeds, step=2.0, reach=160.0, skin=6.0, cling=0.6, x_end=None, turn=0.25):
    """Lines that follow the body's outline: the free stream runs left to right; near the body
    the part of the motion that points into it is removed, and a little pull keeps lines
    following the curve down the rear. A visual effect on a 2D distance field."""
    gy, gx = np.gradient(cv2.GaussianBlur(dist.astype(np.float32), (0, 0), 4.0))
    h, w = dist.shape
    x_end = x_end or w - 1
    lines = []
    for sx, sy in seeds:
        p = np.array([sx, sy], float)
        heading = np.array([1.0, 0.0])
        pts = [p.copy()]
        for _ in range(int(3 * w / step)):
            ix, iy = int(np.clip(p[0], 0, w - 1)), int(np.clip(p[1], 0, h - 1))
            d = dist[iy, ix]
            n = np.array([gx[iy, ix], gy[iy, ix]])
            nl = np.linalg.norm(n)
            v = np.array([1.0, 0.0])
            if nl > 1e-6 and d < reach:
                n = n / nl
                wgt = 1.0 - min(max(d / reach, 0.0), 1.0)
                wgt = wgt * wgt * (3 - 2 * wgt)
                inward = v @ n
                if inward < 0:
                    v = v - n * inward * wgt
                if d < skin:
                    v = v + n * (skin - d) / skin
                else:
                    v = v - n * cling * wgt * min((d - skin) / reach, 1.0)
            q = np.linalg.norm(v)
            if q > 1e-6:
                heading = heading * (1 - turn) + (v / q) * turn
                heading /= np.linalg.norm(heading)
            p = p + heading * step
            pts.append(p.copy())
            if p[0] >= x_end or p[1] < 0 or p[1] >= h:
                break
        lines.append(np.array(pts))
    return lines


def offset_lines(car, rect, count=18, near=5.0, far=None, wake=0.55):
    """Lines that keep an even gap to the car's top edge: level sets of the distance field of
    the region under that edge. Returns (points as (row, col), tone 1 near the body to 0 far)."""
    from skimage import measure
    h, w = car.shape
    cols = np.nonzero(car.any(0))[0]
    x0, x1 = cols.min(), cols.max()
    top = np.full(w, float(h))
    top[x0:x1 + 1] = np.argmax(car[:, x0:x1 + 1], axis=0)
    floor = float(np.nonzero(car.any(1))[0].max())
    # the wake leaves from the rear lip: the first column behind the roof where the edge turns steep
    smooth = cv2.GaussianBlur(top.reshape(1, -1).astype(np.float32), (0, 0), 3.0).ravel()
    crest = x0 + int(np.argmin(smooth[x0:x1 + 1]))
    slope = np.gradient(smooth)
    steep = np.nonzero(slope[crest:x1 + 1] > 1.2)[0]
    lip = crest + int(steep[0]) if len(steep) else x1
    run = wake * (x1 - x0)
    xs = np.arange(lip, w)
    u = np.clip((xs - lip) / run, 0.0, 1.0)
    wake_top = top[lip] + (floor - top[lip]) * (u * u * (3 - 2 * u))
    top[lip:] = np.minimum(top[lip:], wake_top)
    top = cv2.GaussianBlur(top.reshape(1, -1).astype(np.float32), (0, 0), 6.0).ravel()
    under = (np.arange(h)[:, None] >= top[None, :])
    dist = cv2.distanceTransform((~under).astype(np.uint8), cv2.DIST_L2, 5)
    far = far or float(top[rect[0]] - rect[1]) * 0.98
    lines = []
    for i in range(count):
        f = i / (count - 1)
        d = near * WORK + (far - near * WORK) * f ** 1.6
        for c in measure.find_contours(dist, d):
            keep = ((c[:, 1] >= rect[0]) & (c[:, 1] <= rect[2]) & (c[:, 0] >= rect[1])
                    & (c[:, 0] <= min(rect[3], floor)))
            if keep.sum() < 20:
                continue
            idx = np.nonzero(keep)[0]
            runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
            for r in runs:
                if len(r) > 20:
                    lines.append((c[r], float(np.exp(-3.0 * f))))
    return lines


def ramp(tone, low=(0x3D, 0x7F, 0xD9), high=(0xD9, 0xA4, 0x41)):
    t = np.clip(tone, 0.0, 1.0)[..., None]
    t = t * t * (3 - 2 * t)
    return (np.array(low) * (1 - t) + np.array(high) * t) / 255.0


def b2():
    src = post.read(os.path.join(KLING, "kling-b2-base.png"))
    car_x = (354, 5086)                       # the car's extent in the source, measured on it
    rows = 860                                # wall added above, so the whole car fits the 4:3 centre
    canvas = extend_wall(src, rows)
    ch = rows + MARK_BOTTOM_RIGHT[1] - 10     # ends above the bottom-right mark
    cw = int(round(ch * 16 / 11))
    x0 = int(np.clip(0.5 * sum(car_x) - cw / 2, 0, canvas.shape[1] - cw))
    part = canvas[0:ch, x0:x0 + cw]
    big = cv2.resize(part, (W * WORK, H * WORK), interpolation=cv2.INTER_AREA)
    s = (W * WORK) / cw

    # the car's outline (whole car, so the field sees the full body) and the panel rect
    box = (int((car_x[0] - x0) * s) - 20, int((rows + 640) * s), int((car_x[1] - car_x[0]) * s) + 40,
           int((2470 - 640) * s))
    car = segment_car(big, box)
    ys, xs = np.nonzero(car)
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    mid = int(0.5 * (left + right))
    pad = int(0.035 * (right - mid))
    rect = (mid, max(top - 3 * pad, 0), min(right + 5 * pad, W * WORK - 2), min(bottom + pad, H * WORK - 2))

    outside = (~car).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    inside = post.frame_mask(big.shape, rect)

    # soft tint: gold close to the body, blue further out, faint everywhere in the frame
    tone = np.exp(-dist / (60.0 * WORK))
    tint = ramp(tone)
    alpha = (0.10 + 0.14 * tone) * np.where(car, 0.45, 1.0)
    alpha = cv2.GaussianBlur((alpha * inside).astype(np.float32), (0, 0), 2.0)
    out = post.over(big, tint, alpha)

    # lines: level lines of a distance field round the car's top edge, so each one keeps an even
    # gap to the roof and the rear; behind the tail the edge eases down to the floor (a soft wake)
    lines = offset_lines(car, rect)
    layer = np.zeros_like(out)
    cover = np.zeros(out.shape[:2], np.float32)
    for pts, t in lines:
        c = tuple(float(v) for v in ramp(np.array(t)))
        p = np.round(pts[:, ::-1] * 8).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(layer, [p], False, c, WORK, cv2.LINE_AA, shift=3)
        cv2.polylines(cover, [p], False, 0.4 + 0.5 * t, WORK, cv2.LINE_AA, shift=3)
    cover = cover * inside * (~car)                # lines run in the air round the body only
    out = post.over(out, layer, cover)

    img = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)
    frame = tuple(int(round(v / WORK)) for v in rect)
    img = post.draw_frame(img, frame)
    path = name("b2-panel")
    post.write_png16(path, img)
    cv2.imwrite(os.path.join(ROOT, "pilot", "a02", "layers", "b2-car-mask.png"),
                cv2.resize(car.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA))
    record(path, {"source": "pilot/kling/kling-b2-base.png", "wall_rows_added": rows,
                  "crop_px_on_extended": [x0, 0, cw, ch], "panel_px": frame, "lines": len(lines),
                  "steps": ["plain wall continued above the car (the whole car fits the 4:3 centre)",
                            "16:11 crop", "car outline by GrabCut", "2D distance field",
                            "lines and soft tint inside the frame", "1 px white frame"],
                  "note": "Field and lines computed here: an effect, not a flow solution"})
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "pilot", "a02", "layers"), exist_ok=True)
    for job in (b1, b2):
        start = time.time()
        print(f"[b] {job()}  {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
