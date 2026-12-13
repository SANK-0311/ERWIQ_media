"""A-03 turbine rotor: 6 s loop from pilot/sectors/a03-still.png (5440x3072), worked on a 1948x1100
canvas.

    clean    nothing to remove (no marks or text found)
    motion   a slow specular light sweep travels along the rotor's blades from left to right, once
             per loop, entering and leaving off the rotor so the loop is seamless; faint haze drifts
             slowly through the hall behind. The rotor does not turn; no heat, no smoke.
    python shots/sectors/a03.py [--test]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "03"
HEIGHT = 1100
CENTRES = {"16x11": 1020, "4x3": 1050}
PREVIEW = 1948 / 1400
# rotor outline on the 1400-wide preview
ROTOR = [(0, 95), (300, 150), (600, 185), (900, 230), (1240, 240), (1300, 330), (1310, 560), (1260, 650),
         (700, 700), (0, 780)]
LEAN = 0.22            # the sweep band leans with the discs: u = x + LEAN * y
BAND = 70.0            # band half-width (px, gaussian sigma)
GAIN = 0.55            # extra light on the highlights at the band's centre
HAZE = 0.022           # haze strength (linear)
HAZE_DRIFT = 70.0      # px per loop, left to right


def masks(img):
    h, w = img.shape[:2]
    poly = [(int(x * PREVIEW), int(y * PREVIEW)) for x, y in ROTOR]
    rotor = c.poly_mask(img.shape, [poly]).astype(np.float32)
    rotor = cv2.GaussianBlur(rotor, (0, 0), 4)
    lum = c.luma(img)
    spec = c.smoothstep(np.clip((lum - 0.06) / 0.45, 0, 1)) * rotor
    hall = (1 - cv2.GaussianBlur(rotor, (0, 0), 25))
    hall *= np.clip(cv2.GaussianBlur(lum, (0, 0), 30) / 0.12, 0.25, 1.0)
    return spec, hall


def make_frame(img):
    h, w = img.shape[:2]
    spec, hall = masks(img)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx + LEAN * yy
    u0, u1 = -3 * BAND, w * 0.95 + LEAN * h + 3 * BAND
    noise = c.periodic_noise(h, w, 160, seed=3)
    noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    tint = np.array([0.80, 0.90, 1.0], np.float32)

    def frame(k):
        ph = (k % c.FRAMES) / c.FRAMES
        centre = u0 + (u1 - u0) * ph
        band = np.exp(-0.5 * ((u - centre) / BAND) ** 2)
        out = img * (1 + GAIN * band * spec)[..., None]
        d = HAZE_DRIFT
        n1 = np.roll(noise, int(round(d * ph)), axis=1)
        n2 = np.roll(noise, int(round(d * (ph - 1))), axis=1)
        a = np.pi / 2 * ph
        hz = n1 * np.cos(a) + n2 * np.sin(a)
        out = out + (HAZE * hz * hall)[..., None] * tint
        return np.clip(out, 0, None)

    return frame


def main():
    img = c.read_still(NN, HEIGHT)
    frame = make_frame(img)
    notes = {
        "motion": "a soft specular band sweeps along the rotor blades left to right once per loop, off the "
                  "rotor at the loop point; faint haze drifts through the hall. Rotor does not turn.",
        "clean": "none needed",
        "canvas": "1948x1100 from the 5440x3072 still",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, frame, img.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
