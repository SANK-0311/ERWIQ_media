"""A-07 city model in a wind tunnel: 6 s loop from pilot/sectors/a07-still.png (1754x896), worked at
native size.

    clean    nothing to remove (no marks or text found)
    motion   soft smoke pulses travel along the incoming streamlines from left to right, rising with
             them over the roofs; the lines themselves never move, only light travels along them.
             The wake behind the tall towers keeps swirling and drifting downstream to the right: its
             smoke is advected through a steady field (a drift to the right that grows from zero at
             the tower's lee side, plus slow swirls), by two staggered layers that restart in turn
             three times a loop, with their texture blended so its contrast holds. Buildings never
             change.
    python shots/sectors/a07.py [--test]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "07"
CENTRES = {"16x11": 880, "4x3": 900}
PULSE_WAVE = 280.0          # px between pulses along a line
PULSE_TRAVEL = 3            # wavelengths per loop (140 px/s)
# buildings and the turntable (native px boxes), never touched
BUILDINGS = [(486, 524, 570, 690), (445, 600, 594, 690), (611, 404, 702, 690), (700, 516, 742, 690),
             (721, 552, 809, 690), (882, 494, 1021, 690), (1028, 300, 1160, 690), (1182, 485, 1291, 690),
             (1287, 549, 1325, 690), (1199, 617, 1412, 690), (1428, 633, 1588, 690)]
FLOOR_Y = 660               # the turntable and floor below this line stay still
WAKE = [(1160, 300), (1300, 262), (1754, 240), (1754, 645), (1600, 640), (1420, 615), (1330, 548),
        (1292, 485), (1170, 480)]
LEE_X = 1158                # the tall tower's lee face; wake speed grows from zero here
DRIFT = 20.0                # px/s downstream, fully developed
SWIRL = 11.0                # px/s, swirl strength
CYCLES = 3                  # layer restarts per loop


def building_mask(shape):
    m = np.zeros(shape[:2], np.uint8)
    for x0, y0, x1, y1 in BUILDINGS:
        m[y0:y1, x0:x1] = 1
    m[FLOOR_Y:] = 1
    return cv2.dilate(m, np.ones((7, 7), np.uint8))


def pulse_layer(img, keep_out):
    lum = c.luma(img)
    opened = cv2.GaussianBlur(cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (15, 15))), (0, 0), 3)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    j11, j22, j12 = (cv2.GaussianBlur(v, (0, 0), 6) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / (j11 + j22 + 1e-6)
    line_dir = np.degrees(0.5 * np.arctan2(2 * j12, j11 - j22)) + 90
    line_dir = (line_dir + 90) % 180 - 90
    along_flow = np.clip(1 - np.abs(line_dir) / 40, 0, 1)
    weight = c.smoothstep((coh - 0.45) / 0.3) * along_flow * (1 - keep_out)
    weight[:150] *= np.linspace(0, 1, 150)[:, None] ** 2     # ceiling lights stay steady
    weight = cv2.GaussianBlur(weight, (0, 0), 1.5)
    lines = img - opened[..., None] * (img / np.maximum(lum, 1e-4)[..., None])
    return np.clip(lines, 0, 1) * weight[..., None]


def wake_field(shape, bmask):
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = c.smoothstep((xx - LEE_X) / 160.0)
    psi = c.periodic_noise(h, w, 120, seed=17, octaves=2)
    vy_c = -cv2.Sobel(psi, cv2.CV_32F, 1, 0, ksize=5) / 32.0       # curl of a stream function
    vx_c = cv2.Sobel(psi, cv2.CV_32F, 0, 1, ksize=5) / 32.0
    sc = SWIRL / (np.percentile(np.hypot(vx_c, vy_c), 95) + 1e-6)
    vx = DRIFT * ramp + vx_c * sc * ramp
    vy = vy_c * sc * ramp
    away = 1 - cv2.GaussianBlur(bmask.astype(np.float32), (0, 0), 6)       # slows to nothing at walls
    return vx * away, vy * away, xx, yy


def make_frame(img):
    h, w = img.shape[:2]
    bmask = building_mask(img.shape)
    wake = c.poly_mask(img.shape, [WAKE]).astype(np.float32)
    wake = cv2.GaussianBlur(wake, (0, 0), 18) * (1 - cv2.GaussianBlur(bmask.astype(np.float32), (0, 0), 2))
    keep_out = np.clip(bmask.astype(np.float32) + cv2.GaussianBlur(wake, (0, 0), 6) * 1.5, 0, 1)
    lines = pulse_layer(img, keep_out)
    vx, vy, xx, yy = wake_field(img.shape, bmask)
    yy2, xx2 = np.mgrid[0:h, 0:w].astype(np.float32)
    n = -xx2 * 0.0 + yy2                                     # across the flow: rows
    rng = np.random.default_rng(12)
    knots = rng.uniform(0, 1, int(h / 12) + 3)
    offset = np.interp(n / 12, np.arange(len(knots)), knots).astype(np.float32)
    period = 6.0 / CYCLES
    src = img.copy()

    def advect(tau):
        mx = (xx - vx * tau).astype(np.float32)
        my = (yy - vy * tau).astype(np.float32)
        return cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def frame(k):
        ph = c.phase(k)
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (xx2 / PULSE_WAVE - PULSE_TRAVEL * ph + offset))
        out = img + lines * (-0.18 + 0.80 * wave ** 2.5)[..., None]
        layers, wts = [], []
        for j in range(2):
            f = (CYCLES * ph + j / 2) % 1.0
            layers.append(advect(f * period))
            wts.append(1 - abs(2 * f - 1))
        low = [cv2.GaussianBlur(a, (0, 0), 10) for a in layers]
        norm = np.sqrt(wts[0] ** 2 + wts[1] ** 2)
        mixed = sum(wt * lo for wt, lo in zip(wts, low)) + \
            sum(wt * (a - lo) for wt, a, lo in zip(wts, layers, low)) / max(norm, 1e-6)
        out = out * (1 - wake[..., None]) + mixed * wake[..., None]
        return np.clip(out, 0, 1)

    return frame


def main():
    img = c.read_still(NN)
    frame = make_frame(img)
    notes = {
        "motion": "light pulses travel left to right along the incoming streamlines (lines fixed); the wake "
                  "behind the tall towers is advected downstream to the right with slow swirls, two staggered "
                  "layers restarting three times a loop; buildings unchanged",
        "clean": "none needed",
        "canvas": "native 1754x896",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, frame, img.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
