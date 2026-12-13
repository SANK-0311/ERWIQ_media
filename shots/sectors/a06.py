"""A-06 stent in a flow tube: 6 s loop from pilot/sectors/a06-still.png (5440x3072), worked on a
1948x1100 canvas.

    clean    nothing to remove (no marks or text found)
    motion   the tracer particles drawn in the still are lifted off and flow along the tube's axis,
             fastest on the axis and slower towards the wall (parabolic, u = umax (1 - r^2/R^2));
             the axis and the lumen radius are measured from the particle stream itself, and speed
             shrinks with the tube's perspective. Each particle lives one loop, centred on where the
             still has it, and fades in and out over 0.4 s, so the loop joins. The stent wires are
             laid back over the particles; the stent and tube stay still.
    python shots/sectors/a06.py [--test] [--debug]
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "06"
HEIGHT = 1100
CENTRES = {"16x11": 960, "4x3": 960}
# tube outline (canvas px): top edge and bottom edge, as drawn
TUBE = [(0, 560), (1948, 120), (1948, 570), (450, 1100), (0, 1100)]
# the lumen, inside the tube walls (particles flow only here; specks on the glass stay)
LUMEN = [(0, 645), (1948, 255), (1948, 480), (0, 1010)]
STENT = [(585, 525), (800, 470), (1100, 380), (1340, 320), (1610, 330), (1610, 480), (1400, 600),
         (1100, 690), (870, 760), (640, 825), (600, 700)]
UMAX = 42.0                # px/s on the axis, at the mean lumen radius
FADE = 0.4                 # s, fade in and out


def wire_mask(img):
    """The stent's wires (warm-grey thin lines inside the stent's outline)."""
    lum = c.luma(img)
    u8 = (np.clip(lum, 0, 1) * 255).astype(np.uint8)
    th = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32) / 255
    warm = (img[..., 2] - img[..., 0]) < 0.06
    wire = ((th > 0.05) & warm & (c.poly_mask(img.shape, [STENT]) > 0)).astype(np.uint8)
    wire = cv2.morphologyEx(wire, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lab, n = ndimage.label(wire)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sizes >= 40)[0]).astype(np.uint8)


def along_fill(img, hole, d, avoid, lengths=(61, 181, 401)):
    """Fill `hole` by averaging the known pixels along the flow direction (the tube's streaks run
    that way), with longer kernels where a short one finds nothing."""
    out = img.copy()
    todo = hole.astype(bool)
    known = (~todo & ~avoid.astype(bool)).astype(np.float32)
    ang = np.degrees(np.arctan2(d[1], d[0]))
    for L in lengths:
        k = np.zeros((L, L), np.float32)
        k[L // 2 - 1:L // 2 + 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), -ang, 1.0)
        k = cv2.warpAffine(k, rot, (L, L))
        num = cv2.filter2D(img * known[..., None], -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(known, -1, k, borderType=cv2.BORDER_REFLECT)
        ok = todo & (den > 1.5)
        out[ok] = num[ok] / den[ok][:, None]
        todo &= ~ok
        if not todo.any():
            break
    if todo.any():
        out = np.where(todo[..., None], cv2.GaussianBlur(out, (0, 0), 20), out)
    return out


def lift(img, wire):
    """Background with the tracer particles taken out, and each particle as a sprite."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    lum = c.luma(img)
    u8 = (np.clip(lum, 0, 1) * 255).astype(np.uint8)
    th = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(np.float32) / 255
    blue = (img[..., 2] - img[..., 0]) > 0.0
    tube = c.poly_mask(img.shape, [LUMEN]) > 0
    nowire = cv2.dilate(wire, np.ones((5, 5), np.uint8)) == 0
    m = (th > 0.035) & blue & tube & nowire
    m = ndimage.binary_opening(m, iterations=1)
    lab0, n0 = ndimage.label(m)
    sizes = ndimage.sum(np.ones_like(lab0), lab0, range(1, n0 + 1))
    objs = ndimage.find_objects(lab0)
    for i, sl in enumerate(objs, 1):                           # drop long thin streak bits
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if sizes[i - 1] / max(hh, ww) < 3.0 and max(hh, ww) > 12:
            m[sl][lab0[sl] == i] = False
    sm = cv2.GaussianBlur(lum, (0, 0), 1.2)
    peaks = peak_local_max(sm, min_distance=3, labels=ndimage.label(m)[0], exclude_border=False)
    markers = np.zeros(m.shape, np.int32)
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)
    lab = watershed(-sm, markers, mask=m)
    # keep only round, particle-sized pieces; streaks and glints along the tube are long and thin
    keepm = np.zeros(m.shape, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        piece = lab[sl] == i
        area = int(piece.sum())
        hh, ww = piece.shape
        if 4 <= area <= 260 and max(hh, ww) <= 2.0 * min(hh, ww) + 1 and area >= 0.45 * hh * ww:
            keepm[sl] |= piece
        else:
            lab[sl][piece] = 0
    m = keepm
    peaks = np.array([[int((s_[0].start + s_[0].stop) / 2), int((s_[1].start + s_[1].stop) / 2)]
                      for s_ in ndimage.find_objects(lab) if s_ is not None])
    # the flow direction for the fill, from the particles' spread
    p = peaks[:, ::-1].astype(np.float64)
    _, _, vt = np.linalg.svd(p - p.mean(0), full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]
    hole = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) & nowire.astype(np.uint8)
    bg = along_fill(img, hole, d, cv2.dilate(wire, np.ones((7, 7), np.uint8)))
    alpha = np.clip(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2.0) * 1.6, 0, 1)[..., None]
    base = (img * (1 - alpha) + bg * alpha).astype(np.float32)
    parts = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        ys, xs = sl
        area = int((lab[sl] == i).sum())
        if area < 3:
            continue
        pad = 3
        y0, y1 = max(ys.start - pad, 0), min(ys.stop + pad, img.shape[0])
        x0, x1 = max(xs.start - pad, 0), min(xs.stop + pad, img.shape[1])
        own = cv2.dilate((lab[y0:y1, x0:x1] == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        own = cv2.GaussianBlur(own, (0, 0), 0.8)[..., None]
        delta = np.maximum(img[y0:y1, x0:x1] - base[y0:y1, x0:x1], 0.0) * own
        parts.append({"delta": delta.astype(np.float32), "x": x0, "y": y0,
                      "cx": (xs.start + xs.stop - 1) / 2, "cy": (ys.start + ys.stop - 1) / 2})
    return base, parts


def flow_geometry(parts):
    """Axis line fitted to the stream; lumen radius against position along it."""
    p = np.array([[q["cx"], q["cy"]] for q in parts], np.float64)
    mean = p.mean(0)
    _, _, vt = np.linalg.svd(p - mean, full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]                   # flow towards +x (up the tube to the right)
    nrm = np.array([-d[1], d[0]])
    s = (p - mean) @ d
    r = (p - mean) @ nrm
    bins = np.linspace(s.min(), s.max(), 9)
    centres, offs, radii = [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (s >= a) & (s < b)
        if sel.sum() < 12:
            continue
        centres.append((a + b) / 2)
        offs.append(np.median(r[sel]))
        radii.append(np.percentile(np.abs(r[sel] - np.median(r[sel])), 97) * 1.1)
    oc = np.polyfit(centres, offs, 1)
    rc = np.polyfit(centres, radii, 1)
    return mean, d, nrm, oc, rc


def make_frame(img):
    wire = wire_mask(img)
    base, parts = lift(img, wire)
    mean, d, nrm, oc, rc = flow_geometry(parts)
    rmean = float(np.mean([np.polyval(rc, (np.array([q["cx"], q["cy"]]) - mean) @ d) for q in parts]))
    rng = np.random.default_rng(6)
    for q in parts:
        pt = np.array([q["cx"], q["cy"]]) - mean
        s = pt @ d
        R = max(np.polyval(rc, s), 10.0)
        rho = pt @ nrm - np.polyval(oc, s)
        u = UMAX * (R / rmean) * max(1 - (rho / R) ** 2, 0.06)
        q["v"] = u * d                                        # px/s on screen
        q["t0"] = rng.uniform(0, 6.0)                         # when in the loop it is where the still has it
    # stent wires, laid back over the particles
    wire = cv2.GaussianBlur(cv2.dilate(wire, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
    wire = np.clip(wire * 1.3, 0, 1)[..., None]
    h, w = img.shape[:2]

    def frame(k):
        t = (k % c.FRAMES) / c.FPS
        out = base.copy()
        for q in parts:
            tau = (t - q["t0"] + 3.0) % 6.0                   # 0..6, the still's position at tau = 3
            alpha = c.smoothstep(tau / FADE) * c.smoothstep((6.0 - tau) / FADE)
            if alpha <= 0.002:
                continue
            off = q["v"] * (tau - 3.0)
            tx, ty = q["x"] + off[0], q["y"] + off[1]
            ix, iy = int(np.floor(tx)), int(np.floor(ty))
            fx, fy = tx - ix, ty - iy
            ph_h, ph_w = q["delta"].shape[:2]
            m = np.float32([[1, 0, fx], [0, 1, fy]])
            patch = cv2.warpAffine(q["delta"], m, (ph_w + 1, ph_h + 1), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
            if iy < 0 or ix < 0 or iy + ph_h + 1 > h or ix + ph_w + 1 > w:
                continue
            out[iy:iy + ph_h + 1, ix:ix + ph_w + 1] += patch * alpha
        out = out * (1 - wire) + img * wire
        return np.clip(out, 0, 1)

    info = {"particles": len(parts), "axis_dir": [round(float(x), 3) for x in d],
            "radius_px": [round(float(np.polyval(rc, s)), 1) for s in (-600, 0, 600)]}
    return frame, base, info


def main():
    img = c.read_still(NN, HEIGHT)
    frame, base, info = make_frame(img)
    print(info)
    if "--debug" in sys.argv:
        cv2.imwrite("/tmp/sec/a06-base.jpg", cv2.cvtColor(c.to8(c.grade(base)), cv2.COLOR_RGB2BGR))
        return
    notes = {
        "motion": "tracer particles lifted from the still flow along the tube axis with a parabolic profile "
                  "(fastest on the axis, slow near the wall); each lives one loop and fades over 0.4 s at its "
                  "ends; stent wires laid back on top; stent and tube still",
        **info,
        "clean": "none needed",
        "canvas": "1948x1100 from the 5440x3072 still",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, frame, img.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
