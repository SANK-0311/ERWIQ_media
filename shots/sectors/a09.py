"""A-09 wind farm: 6 s loop from pilot/sectors/a09-still.png (1672x941), worked at native size.

    rotors   each rotor's blades are cut out (the spinner stays) and the sky, nacelle and tower
             behind them filled (sky inpainted, the tower continued from below). The rotor disc is
             seen at an angle, so its tips lie on an ellipse around the hub: that ellipse (fitted
             through the three tips) gives the rotor plane. Each blade is mapped into that plane,
             turned about the hub there and projected back, so it foreshortens as it turns and the
             rotor keeps facing the way its nacelle points. One full revolution per loop (10 rpm),
             all rotors clockwise as seen, with a light half-frame shutter blur. Frame 0 is the
             still, and a full turn brings every blade back to its place, so the loop is seamless.
    mist     the mist drifts slowly left to right over the ridge: its texture is advected inside the
             mist (two staggered layers, restarting in turn), the terrain and the sky never move.
    Nothing else moves.
    python shots/sectors/a09.py [--test] [--debug]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "09"
CENTRES = {"16x11": 920, "4x3": 960}
# per rotor (native px): hub (spinner centre), three tips, spinner radius, tower and nacelle outlines
ROTORS = [
    {"hub": (1281.0, 332.0), "tips": [(1398.6, 24.5), (1024.6, 417.0), (1488.7, 616.7)], "spin": 17,
     "tower": [(1287, 345), (1321, 345), (1327, 941), (1283, 941)],
     "nacelle": [(1310, 318), (1364, 318), (1364, 369), (1331, 369), (1311, 343)]},
    {"hub": (860.5, 493.8), "tips": [(903.3, 370.3), (766.2, 525.2), (921.9, 603.8)], "spin": 6.5,
     "tower": [(863, 503), (878, 503), (881, 760), (860, 760)],
     "nacelle": [(866, 486), (898, 486), (898, 510), (866, 510)]},
    {"hub": (719.1, 555.2), "tips": [(742.4, 487.9), (667.6, 572.5), (751.3, 617.9)], "spin": 3.5,
     "tower": [(719, 559), (730, 559), (732, 760), (717, 760)],
     "nacelle": [(720, 550), (740, 550), (740, 561), (720, 561)]},
    {"hub": (606.9, 576.8), "tips": [(626.7, 523.5), (563.5, 590.2), (631.5, 625.5)], "spin": 3.0,
     "tower": [(606, 580), (614, 580), (616, 760), (604, 760)],
     "nacelle": [(608, 573), (623, 573), (623, 581), (608, 581)]},
    {"hub": (512.2, 611.6), "tips": [(527.4, 571.7), (478.7, 621.2), (529.2, 644.8)], "spin": 2.5,
     "tower": [(510, 614), (517, 614), (519, 760), (508, 760)],
     "nacelle": [(513, 608), (524, 608), (524, 615), (513, 615)]},
]
MIST_Y = 640              # mist lies below this line
MIST_DRIFT = 9.0           # px/s, left to right
MIST_SWIRL = 3.0           # px/s
MIST_CYCLES = 3            # layer restarts per loop
TURN = 360.0               # degrees per loop: one revolution in 6 s (10 rpm)
SHUTTER = 0.5              # fraction of a frame the shutter is open (motion blur)
BLUR_STEPS = 4             # sub-frame samples across the open shutter


def ramp(x, a, b):
    return c.smoothstep((x - a) / (b - a))


def rotor_plane(hub, tips):
    """The rotor disc seen at an angle is an ellipse centred on the hub through the three tips.
    Fit it (x' M x = 1, exact through three points) and return A = M^(-1/2): A maps the round
    rotor plane (unit circle) onto the screen ellipse, so rotating in that plane and mapping back
    foreshortens the blades as they turn. The ellipse is fixed, so the rotor keeps facing the way
    its nacelle points."""
    v = np.array(tips, np.float64) - np.array(hub, np.float64)
    g = np.stack([v[:, 0] ** 2, 2 * v[:, 0] * v[:, 1], v[:, 1] ** 2], 1)
    a, b, cc = np.linalg.solve(g, np.ones(3))
    w, u = np.linalg.eigh(np.array([[a, b], [b, cc]]))
    if (w <= 0).any():
        raise ValueError("tips do not lie on an ellipse around the hub")
    return u @ np.diag(1 / np.sqrt(w)) @ u.T


def blade_polys(hub, tips, length_scale):
    polys = []
    h = np.array(hub)
    for t in tips:
        t = np.array(t)
        d = t - h
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        left, right = [], []
        for f in np.linspace(0, 1.04, 14):
            hw = L * (0.075 * (1 - min(f, 1)) + 0.012) + 0.035 * L + 2.0
            p = h + d * f
            left.append(p + n * hw)
            right.append(p - n * hw)
        polys.append([tuple(map(float, q)) for q in left + right[::-1]])
    return polys


def column_fill(img, hole, tower):
    """Continue the tower down from below through `hole` (each column from its first clear pixel
    below)."""
    out = img.copy()
    ys, xs = np.nonzero(hole & tower)
    for x in np.unique(xs):
        col_hole = hole[:, x]
        for y in sorted(ys[xs == x], reverse=True):
            yy = y + 1
            while yy < img.shape[0] - 1 and col_hole[yy]:
                yy += 1
            out[y, x] = out[yy, x] if yy > y + 1 or not col_hole[yy] else img[yy, x]
    return out


class Rotor:
    def __init__(self, img, spec):
        h, w = img.shape[:2]
        self.hub = np.array(spec["hub"], np.float64)
        tips = spec["tips"]
        self.A = rotor_plane(self.hub, tips)
        self.Ai = np.linalg.inv(self.A)
        self.dir = 1.0                                     # +angle with y down: clockwise on screen
        q = (np.array(tips) - self.hub) @ self.Ai.T
        self.phi = np.arctan2(q[:, 1], q[:, 0])
        self.r = np.hypot(q[:, 0], q[:, 1])
        L = max(np.linalg.norm(np.array(t) - self.hub) for t in tips)
        pad = int(L * 1.12) + 8
        x0, y0 = max(int(self.hub[0]) - pad, 0), max(int(self.hub[1]) - pad, 0)
        x1, y1 = min(int(self.hub[0]) + pad, w), min(int(self.hub[1]) + pad, h)
        self.box = (x0, y0, x1, y1)
        sub = img[y0:y1, x0:x1]
        shp = sub.shape
        off = np.array([x0, y0])
        polys = [[(px - x0, py - y0) for px, py in p] for p in blade_polys(self.hub, tips, L)]
        tower = c.poly_mask(shp, [[(px - x0, py - y0) for px, py in spec["tower"]]]) > 0
        nacelle = c.poly_mask(shp, [[(px - x0, py - y0) for px, py in spec["nacelle"]]]) > 0
        yy, xx = np.mgrid[0:shp[0], 0:shp[1]].astype(np.float32)
        hx, hy = self.hub - off
        rad = np.hypot(xx - hx, yy - hy)
        spinner = rad < spec["spin"] + 0.5
        hole_any = c.poly_mask(shp, polys) > 0
        hole_any &= ~spinner
        # what is behind the blades: the tower continued from below, the sky inpainted
        bg = column_fill(sub, hole_any, tower)
        sky_hole = (hole_any & ~tower & ~nacelle).astype(np.uint8)
        # sky behind each blade: across the blade, a straight blend between the sky found on its two
        # sides (past the glow), so gradients, cloud bands and hill lines carry straight through
        wide = cv2.dilate(sky_hole, np.ones((17, 17), np.uint8)).astype(bool)
        known = ~wide & ~tower & ~nacelle & (rad >= spec["spin"] + 4)
        sky_hole = (wide & ~tower & ~nacelle & ~spinner).astype(np.uint8)
        qq0 = np.stack([xx - (self.hub[0] - x0), yy - (self.hub[1] - y0)], -1) @ self.Ai.T.astype(np.float32)
        ang0 = np.arctan2(qq0[..., 1], qq0[..., 0])
        q_t = (np.array(tips) - self.hub) @ self.Ai.T
        phi_t = np.arctan2(q_t[:, 1], q_t[:, 0])
        own0 = np.argmin(np.abs(np.angle(np.exp(1j * (ang0[..., None] - phi_t[None, None, :])))), -1)
        inp = sub.copy()
        for i, t in enumerate(tips):
            dvec = np.array(t) - self.hub
            nvec = np.array([-dvec[1], dvec[0]]) / np.linalg.norm(dvec)
            ys_, xs_ = np.nonzero(sky_hole.astype(bool) & (own0 == i))
            if len(xs_) == 0:
                continue
            vals, dists = [], []
            for sgn in (1.0, -1.0):
                found = np.zeros(len(xs_), bool)
                val = np.zeros((len(xs_), 3), np.float32)
                dist_ = np.full(len(xs_), 1e9, np.float32)
                for step in range(1, 121):
                    qx = np.round(xs_ + sgn * nvec[0] * step).astype(int)
                    qy = np.round(ys_ + sgn * nvec[1] * step).astype(int)
                    inb = (qx >= 0) & (qx < shp[1]) & (qy >= 0) & (qy < shp[0])
                    ok = np.zeros(len(xs_), bool)
                    ok[inb] = known[qy[inb], qx[inb]]
                    new = ok & ~found
                    val[new] = sub[qy[new], qx[new]]
                    dist_[new] = step
                    found |= new
                    if found.all():
                        break
                vals.append(val)
                dists.append(dist_)
            wa = 1.0 / dists[0]
            wb = 1.0 / dists[1]
            inp[ys_, xs_] = (vals[0] * wa[:, None] + vals[1] * wb[:, None]) / (wa + wb)[:, None]
        sm = cv2.GaussianBlur(inp, (0, 0), 2.0)
        inp = np.where(sky_hole[..., None] > 0, sm, inp)
        bg = np.where(sky_hole[..., None] > 0, inp, bg)
        bg = np.where(nacelle[..., None], sub, bg)
        dist = np.abs(sub - bg).max(-1)
        alpha = c.smoothstep((dist - 0.025) / 0.07) * hole_any * ~nacelle
        alpha = np.maximum(alpha, (hole_any & ~tower & ~nacelle & (dist > 0.05)).astype(np.float32))
        alpha *= c.smoothstep((rad - spec["spin"] + 0.5) / 1.5)
        alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.6)
        # which blade each pixel belongs to: nearest canonical angle
        qq = np.stack([xx - hx, yy - hy], -1) @ self.Ai.T.astype(np.float32)
        ang = np.arctan2(qq[..., 1], qq[..., 0])
        dif = np.abs(np.angle(np.exp(1j * (ang[..., None] - self.phi[None, None, :]))))
        owner = np.argmin(dif, -1)
        self.layers = []
        for i in range(3):
            a = alpha * (owner == i)
            self.layers.append((sub * a[..., None]).astype(np.float32))
            self.layers[-1] = np.concatenate([self.layers[-1], a[..., None]], -1)
        lift = cv2.dilate((alpha > 0.04).astype(np.float32), np.ones((5, 5), np.uint8))
        lift = np.clip(cv2.GaussianBlur(lift, (0, 0), 1.2) * 1.5, 0, 1)
        glow = cv2.GaussianBlur(cv2.erode(sky_hole, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.5)
        lift = np.maximum(lift, glow) * (1 - spinner)          # the blades' soft glow in the sky goes too
        lift = lift[..., None]
        self.lift, self.bg = lift, bg
        keep = cv2.GaussianBlur(spinner.astype(np.float32), (0, 0), 0.7)[..., None]
        self.spinner = (sub, keep)
        self.template = int(spec.get("template", 0))   # the cleanest cut-out blade (clear sky behind it)
        self.trim_root(spec, xx, yy, hx, hy)
        self.hubl = np.array([hx, hy])
        self.alpha = alpha

    def trim_root(self, spec, xx, yy, hx, hy):
        """The template blade's cut-out takes in bits of the spinner rim and nacelle edge beside its
        root; turned, they would show as tabs. Keep only the blade itself near the hub: pixels
        within the blade's own width around its centre line (measured further out)."""
        i = self.template
        tip = np.array(spec["tips"][i], np.float64)
        u = (tip - self.hub) / np.linalg.norm(tip - self.hub)
        n = np.array([-u[1], u[0]])
        ax = (xx - hx) * u[0] + (yy - hy) * u[1]
        pe = (xx - hx) * n[0] + (yy - hy) * n[1]
        a = self.layers[i][..., 3]
        sp = float(spec["spin"])
        band = (a > 0.5) & (ax > 2.5 * sp) & (ax < 6 * sp)
        if band.sum() < 20:
            return
        c0 = float(np.median(pe[band]))
        hw = float(np.percentile(np.abs(pe[band] - c0), 95)) * 1.1 + 1.0
        side = 1 - ramp(np.abs(pe - c0), hw, hw + 1.5)
        near = 1 - ramp(ax, 2.5 * sp, 3.0 * sp)         # only near the root
        keep = (1 - near) + near * side
        keep *= ramp(ax, 0.5 * sp, 0.8 * sp)              # under the spinner
        self.layers[i] = self.layers[i] * keep[..., None].astype(np.float32)

    def T(self, ang, scale):
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * scale
        m = self.A @ rot @ self.Ai
        t = self.hubl - m @ self.hubl
        return np.hstack([m, t[:, None]]).astype(np.float32)

    def render(self, ph, under):
        """Lay the turned blades and the spinner over `under` (this rotor's box) at phase ph.
        All three blades are the cleanest cut-out blade (the others cross the tower and the mist),
        placed at the still's three blade angles in the rotor plane and turned there; one full
        revolution per loop, so every blade is back in its place at the loop point."""
        x0, y0, x1, y1 = self.box
        size = (x1 - x0, y1 - y0)
        acc = np.zeros(self.layers[0].shape, np.float32)
        for s in range(BLUR_STEPS):
            t = ph + SHUTTER / c.FRAMES * (s / (BLUR_STEPS - 1) - 0.5)
            for k in range(3):
                m = self.T(self.phi[k] - self.phi[self.template] + self.dir * np.radians(TURN * t), 1.0)
                acc += cv2.warpAffine(self.layers[self.template], m, size, flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT)
        acc /= BLUR_STEPS
        alpha = np.clip(acc[..., 3:], 0, 1)
        out = under * (1 - alpha) + acc[..., :3]
        sub, keep = self.spinner
        return out * (1 - keep) + sub * keep


def mist_setup(img):
    """Soft mask of the mist (bright, smooth, below the far hills; turbine towers kept out) and the
    drift field, which fades to nothing at the towers so nothing of them is carried along."""
    h, w = img.shape[:2]
    lum = c.luma(img)
    m1 = cv2.GaussianBlur(lum, (0, 0), 4)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(lum * lum, (0, 0), 4) - m1 ** 2, 0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mist = ((sd < 0.04) & (lum > 0.45) & (yy > MIST_Y)).astype(np.uint8)
    mist = cv2.morphologyEx(mist, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    towers = c.poly_mask(img.shape, [r["tower"] for r in ROTORS]).astype(np.uint8)
    towers = cv2.dilate(towers, np.ones((9, 9), np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(mist.astype(np.float32), (0, 0), 5) * (1 - cv2.GaussianBlur(towers, (0, 0), 3))
    soft *= c.smoothstep((yy - MIST_Y) / 12.0)
    psi = c.periodic_noise(h, w, 90, seed=23, octaves=2)
    vy_c = -cv2.Sobel(psi, cv2.CV_32F, 1, 0, ksize=5) / 32.0
    vx_c = cv2.Sobel(psi, cv2.CV_32F, 0, 1, ksize=5) / 32.0
    sc = MIST_SWIRL / (np.percentile(np.hypot(vx_c, vy_c), 95) + 1e-6)
    away = 1 - np.clip(cv2.GaussianBlur(towers, (0, 0), 14) * 2.5, 0, 1)
    vx = (MIST_DRIFT + vx_c * sc) * away
    vy = vy_c * sc * away
    return soft, vx, vy, xx, yy


def make_frame(img):
    rotors = [Rotor(img, s) for s in ROTORS]
    plate = img.copy()
    for r in rotors:
        x0, y0, x1, y1 = r.box
        plate[y0:y1, x0:x1] = plate[y0:y1, x0:x1] * (1 - r.lift) + r.bg * r.lift

    soft, vx, vy, xx, yy = mist_setup(img)
    period = 6.0 / MIST_CYCLES

    def frame(k):
        ph = (k % c.FRAMES) / c.FRAMES
        layers, wts = [], []
        for j in range(2):
            f = (MIST_CYCLES * ph + j / 2) % 1.0
            tau = f * period
            layers.append(cv2.remap(plate, (xx - vx * tau).astype(np.float32), (yy - vy * tau).astype(np.float32),
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
            wts.append(1 - abs(2 * f - 1))
        low = [cv2.GaussianBlur(a, (0, 0), 8) for a in layers]
        norm = max(np.hypot(wts[0], wts[1]), 1e-6)
        mixed = sum(wt * lo for wt, lo in zip(wts, low)) + sum(wt * (a - lo) for wt, a, lo in zip(wts, layers, low)) / norm
        out = plate * (1 - soft[..., None]) + mixed * soft[..., None]
        for r in rotors[::-1]:                      # far rotors first, the big one last
            x0, y0, x1, y1 = r.box
            out[y0:y1, x0:x1] = r.render(ph, out[y0:y1, x0:x1])
        return np.clip(out, 0, 1)

    return frame, rotors


def main():
    img = c.read_still(NN)
    frame, rotors = make_frame(img)
    if "--debug" in sys.argv:
        for i, r in enumerate(rotors):
            x0, y0, x1, y1 = r.box
            dbg = np.concatenate([r.bg * r.lift + (1 - r.lift) * img[y0:y1, x0:x1],
                                  np.repeat(r.alpha[..., None], 3, -1)], 1)
            cv2.imwrite(f"/tmp/sec/a09-r{i}.jpg", cv2.cvtColor(c.post.to8(dbg, dither=False), cv2.COLOR_RGB2BGR))
            ax = np.linalg.svd(r.A, compute_uv=False)
            print(i, "dir", r.dir, "blade angles in plane", np.round(np.degrees(r.phi), 1),
                  "axis ratio", round(float(ax[1] / ax[0]), 3))
        return
    notes = {
        "motion": "each rotor turns clockwise about its own hub in its own rotor plane (ellipse fitted "
                  "through hub and tips), one full revolution per loop (10 rpm); the mist drifts left to right over the ridge; nothing else moves",
        "clean": "blades cut out per rotor, sky inpainted and towers continued behind them",
        "canvas": "native 1672x941",
    }
    test = [0, 15, 30, 45, 179] if "--test" in sys.argv else None
    c.run(NN, frame, img.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
