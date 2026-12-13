"""A-01 aircraft in the wind tunnel: 6 s loop from pilot/sectors/a01-still.png (1672x941, used at
its own size).

    clean    the garbled glyph row along the fuselage (behind the door) and the marks above the
             door, filled with the fuselage's own weave
    pulses   soft smoke pulses run along the streamlines already in the still, from nose to tail:
             only the brightness of the lines changes, every line keeps its exact path
    vortices the two wingtip corkscrews turn slowly as they trail back: each helix pattern slides
             one of its own wavelengths along its own axis per loop (the filament leaving the
             tip stays put); path and width stay as drawn

    python shots/sectors/a01.py [--test]
"""
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "01"
CENTRES = {"16x11": 840, "4x3": 790}          # canvas columns the crops centre on

GLYPH_ROW = [(812, 482), (860, 468), (900, 456), (940, 444), (980, 431), (1020, 418), (1066, 404)]
GLYPH_PATCH = [(814, 462), (847, 452), (851, 475), (818, 487)]

FLOW_ANGLE = np.radians(-11.0)                # the streamlines' general direction, nose to tail
PULSE_WAVE = 300.0                            # px between pulses along a line
PULSE_TRAVEL = 3                              # wavelengths per loop (150 px/s)
HELIX_START = 18.0                            # px along each trail before the corkscrew forms

# plane outline (preview coords x 1400 wide, scaled below): no pulses on the model's own seams
PLANE = [
    [(218, 585), (240, 528), (300, 494), (520, 400), (800, 300), (930, 262), (975, 255), (970, 282),
     (900, 330), (700, 420), (520, 500), (420, 555), (330, 590), (260, 603)],
    [(455, 382), (350, 238), (383, 190), (392, 226), (482, 322), (545, 358)],
    [(878, 272), (962, 108), (992, 106), (978, 258)],
    [(845, 226), (905, 246), (900, 262), (850, 245)],
    [(925, 262), (1092, 270), (1085, 284), (960, 292)],
    [(588, 448), (700, 438), (1145, 476), (1162, 452), (1150, 498), (980, 484), (760, 507), (630, 498)],
    [(680, 478), (760, 470), (822, 505), (815, 570), (740, 580), (685, 545)],
    [(348, 345), (430, 335), (472, 370), (460, 425), (380, 425), (345, 390)],
]

# vortex axes (canvas px), from the wingtip outwards
VORTICES = [
    {"axis": [(452, 262), (520, 250), (600, 239), (700, 225), (800, 208), (900, 194), (1000, 182),
              (1100, 170), (1250, 152)], "half_width": 16},
    {"axis": [(1385, 527), (1420, 507), (1460, 486), (1500, 464), (1540, 441), (1580, 418),
              (1620, 396), (1672, 366)], "half_width": 28},
]


def clean(img):
    m = c.poly_mask(img.shape, [GLYPH_ROW], width=13) | c.poly_mask(img.shape, [GLYPH_PATCH])
    return c.fill(img, m, shift=(5, -15), radius=6)


def plane_mask(shape):
    s = shape[1] / 1400
    m = c.poly_mask(shape, [[(x * s, y * s) for x, y in p] for p in PLANE])
    return cv2.dilate(m, np.ones((7, 7), np.uint8))


class Vortex:
    """Coordinates along and across one trail, and its smoke layer over the background."""

    def __init__(self, img, axis, half_width, keep_out=None):
        pts = np.array(axis, np.float32)
        seg = np.diff(pts, axis=0)
        n = np.maximum((np.linalg.norm(seg, axis=1) / 1.0).astype(int), 1)
        dense = np.concatenate([pts[i] + seg[i] * np.linspace(0, 1, n[i], endpoint=False)[:, None]
                                for i in range(len(seg))] + [pts[-1:]])
        tang = np.gradient(dense, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        self.p, self.t = dense, tang
        self.nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        h, w = img.shape[:2]
        self.half = half_width
        reach = half_width * 1.6
        band = c.poly_mask(img.shape, [dense], width=int(2 * reach))
        ys, xs = np.nonzero(band)
        q = np.stack([xs, ys], 1).astype(np.float32)
        _, idx = cKDTree(dense).query(q)
        d = q - dense[idx]
        across = (d * self.nrm[idx]).sum(1)
        along = self.s[idx] + (d * tang[idx]).sum(1)
        keep = (np.abs(across) < reach) & (along > -4) & (along < self.s[-1] - 2)
        self.ys, self.xs = ys[keep], xs[keep]
        self.along, self.across = along[keep], across[keep]
        # soft band weight, and the smoke over a background with the trail inpainted away
        wgt = np.zeros((h, w), np.float32)
        wgt[self.ys, self.xs] = 1 - c.smoothstep((np.abs(self.across) - half_width) / (reach - half_width))
        self.weight = cv2.GaussianBlur(wgt, (0, 0), 1.0)
        if keep_out is not None:                     # the model itself never changes
            self.weight *= 1 - cv2.GaussianBlur(keep_out.astype(np.float32), (0, 0), 1.5)
        hole = (wgt > 0.05).astype(np.uint8)
        bg = cv2.inpaint(c.post.to8(img, dither=False), cv2.dilate(hole, np.ones((5, 5), np.uint8)), 7,
                         cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        bg = np.where(hole[..., None] > 0, cv2.GaussianBlur(bg, (0, 0), 3), bg)
        self.smoke = np.clip(img - bg, 0, 1) * self.weight[..., None]
        self.wave = self.wavelength()

    def wavelength(self):
        """The helix's repeat length along the axis: the shift that best matches the trail's
        smoke (unrolled along its axis) with itself."""
        hw = int(self.half)
        s_ = np.arange(0, self.s[-1] * 0.8, 1.0)
        a_ = np.arange(-hw, hw + 1, 1.0)
        ss, aa = np.meshgrid(s_, a_)
        i = np.clip(np.searchsorted(self.s, ss.ravel()), 1, len(self.s) - 1)
        strip = c.luma(sample(self.smoke, self.p[i] + self.nrm[i] * aa.ravel()[:, None])).reshape(ss.shape)
        strip = strip - cv2.blur(strip, (81, 1))
        score = []
        for lag in range(25, 130):
            a, b = strip[:, :-lag], strip[:, lag:]
            score.append(((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()), lag))
        return float(max(score)[1])

    def source(self, shift):
        """Pixel positions to sample for a slide of `shift` (array over the band) along the axis."""
        s = np.clip(self.along - shift, 0, self.s[-1])
        i = np.clip(np.searchsorted(self.s, s), 1, len(self.s) - 1)
        f = ((s - self.s[i - 1]) / np.maximum(self.s[i] - self.s[i - 1], 1e-6))[:, None]
        p = self.p[i - 1] * (1 - f) + self.p[i] * f
        nrm = self.nrm[i - 1] * (1 - f) + self.nrm[i] * f
        return p + nrm * self.across[:, None]

    def delta(self, ph):
        """Change to add to the canvas at loop phase ph: the helix slid along its axis, as two
        copies a wavelength apart cross-fading over the loop, so phase 1 lands on phase 0. Behind
        the start of the helix (the filament off the tip) nothing moves; a copy that would reach
        back past that start gives way to the other."""
        lam, s0 = self.wave, HELIX_START
        acc = np.zeros((len(self.ys), 3), np.float32)
        wsum = np.zeros(len(self.ys), np.float32)
        for shift, w in ((lam * ph, 1 - ph), (lam * (ph - 1), ph)):
            valid = c.smoothstep((self.along - shift - s0) / 10.0) * w
            if not valid.any():
                continue
            acc += valid[:, None] * sample(self.smoke, self.source(np.full_like(self.along, shift)))
            wsum += valid
        still = self.smoke[self.ys, self.xs]
        gap = np.clip(1 - wsum, 0, 1)[:, None]          # where neither copy may reach: as drawn
        moved = (acc + still * gap) / (wsum[:, None] + gap)
        blend = c.smoothstep((self.along - s0 + 6) / 12.0)[:, None]
        out = np.zeros_like(self.smoke)
        out[self.ys, self.xs] = still * (1 - blend) + moved * blend
        return (out - self.smoke) * self.weight[..., None]


def sample(img, pts):
    """Bilinear samples of img at (x, y) points (any count)."""
    n = len(pts)
    cols = 1024
    rows = -(-n // cols)
    pad = np.zeros((rows * cols, 2), np.float32) - 10
    pad[:n] = pts
    mx = pad[:, 0].reshape(rows, cols)
    my = pad[:, 1].reshape(rows, cols)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out.reshape(rows * cols, -1)[:n]


def build():
    img = clean(c.read_still(NN))
    h, w = img.shape[:2]
    lum = c.luma(img)
    opened = cv2.GaussianBlur(cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (15, 15))), (0, 0), 3)
    hp = np.clip(lum - opened, 0, 1)
    # line direction from the structure tensor; keep thin bright things running with the flow
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    j11, j22, j12 = (cv2.GaussianBlur(v, (0, 0), 6) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / (j11 + j22 + 1e-6)
    line_dir = np.degrees(0.5 * np.arctan2(2 * j12, j11 - j22)) + 90
    line_dir = (line_dir + 90) % 180 - 90
    along_flow = np.clip(1 - np.abs(line_dir - np.degrees(FLOW_ANGLE)) / 40, 0, 1)
    plane = plane_mask(img.shape).astype(np.float32)
    on_plane = c.smoothstep((hp - 0.08) / 0.08)            # only bright smoke over the model
    weight = c.smoothstep((coh - 0.5) / 0.3) * along_flow * (1 - plane + plane * on_plane)
    weight[:70] *= np.linspace(0, 1, 70)[:, None] ** 2     # ceiling lights stay steady
    vortices = [Vortex(img, v["axis"], v["half_width"], plane > 0) for v in VORTICES]
    for v in vortices:
        weight *= 1 - np.clip(v.weight * 1.5, 0, 1)
    weight = cv2.GaussianBlur(weight, (0, 0), 1.5)
    lines = (img - opened[..., None] * (img / np.maximum(lum, 1e-4)[..., None]))
    lines = np.clip(lines, 0, 1) * weight[..., None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = xx * np.cos(FLOW_ANGLE) + yy * np.sin(FLOW_ANGLE)
    n = -xx * np.sin(FLOW_ANGLE) + yy * np.cos(FLOW_ANGLE)
    rng = np.random.default_rng(11)
    knots = rng.uniform(0, 1, int((n.max() - n.min()) / 12) + 3)
    offset = np.interp((n - n.min()) / 12, np.arange(len(knots)), knots).astype(np.float32)
    return img, lines, s, offset, vortices


def make_frame(data):
    img, lines, s, offset, vortices = data

    def frame(k):
        ph = c.phase(k)
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (s / PULSE_WAVE - PULSE_TRAVEL * ph + offset))
        pulse = wave ** 2.5
        gain = (-0.18 + 0.80 * pulse)[..., None]           # dim between pulses, bright in them
        out = img + lines * gain
        for v in vortices:
            out = out + v.delta(ph)
        return np.clip(out, 0, 1)
    return frame


def main():
    data = build()
    print("vortex wavelengths (px):", [round(v.wave, 1) for v in data[4]])
    notes = {
        "motion": "smoke pulses along the existing streamlines, nose to tail (brightness only, "
                  f"{PULSE_WAVE:.0f} px apart, {PULSE_TRAVEL * PULSE_WAVE / 6:.0f} px/s); both wingtip "
                  "vortices turn by one helix wavelength per loop",
        "vortex_wavelengths_px": [round(v.wave, 1) for v in data[4]],
        "clean": "garbled glyph row and marks on the fuselage filled with the surrounding weave",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, make_frame(data), data[0].shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
