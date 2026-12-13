"""A-08 robot arm: 6 s loop from pilot/sectors/a08-still.png (5440x3072), worked on a 1948x1100
canvas.

    clean    nothing to remove (the cabinet panels in the background are out of focus; nothing
             readable)
    motion   a slow specular light sweep travels along the arm, from the base out to the gripper
             and the part, once per loop, entering and leaving off the robot so the loop is
             seamless. Nothing moves.
    python shots/sectors/a08.py [--test]
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

NN = "08"
HEIGHT = 1100
CENTRES = {"16x11": 960, "4x3": 930}
PREVIEW = 1948 / 1400
# generous outline around the robot (1400-wide preview); the mask inside is found from the pixels
AROUND = [(190, 50), (545, 50), (1000, 325), (1165, 355), (1175, 575), (975, 575), (700, 470), (625, 520),
          (690, 700), (740, 790), (140, 790), (225, 650), (295, 470), (185, 250)]
ARM_FROM, ARM_TO = (450, 200), (1140, 460)          # the upper arm's axis (preview), the sweep runs this way
BAND = 75.0
GAIN = 0.6


def robot_mask(img):
    poly = [(int(x * PREVIEW), int(y * PREVIEW)) for x, y in AROUND]
    around = c.poly_mask(img.shape, [poly]) > 0
    hsv = cv2.cvtColor(c.post.to8(img, dither=False), cv2.COLOR_RGB2HSV).astype(np.float32)
    lum = c.luma(img)
    m = around & (hsv[..., 1] < 70) & (lum > 0.035)
    m = ndimage.binary_closing(m, iterations=5)
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)


def make_frame(img):
    h, w = img.shape[:2]
    robot = robot_mask(img)
    lum = c.luma(img)
    spec = c.smoothstep(np.clip((lum - 0.05) / 0.45, 0, 1)) * robot
    d = np.array(ARM_TO, np.float32) - np.array(ARM_FROM, np.float32)
    d /= np.linalg.norm(d)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx * d[0] + yy * d[1]
    us = u[robot > 0.5]
    u0, u1 = us.min() - 3 * BAND, us.max() + 3 * BAND

    def frame(k):
        ph = (k % c.FRAMES) / c.FRAMES
        centre = u0 + (u1 - u0) * ph
        band = np.exp(-0.5 * ((u - centre) / BAND) ** 2)
        return np.clip(img * (1 + GAIN * band * spec)[..., None], 0, 1)

    return frame, robot


def main():
    img = c.read_still(NN, HEIGHT)
    frame, robot = make_frame(img)
    if "--debug" in sys.argv:
        cv2.imwrite("/tmp/sec/a08-mask.jpg", (robot * 255).astype(np.uint8))
        return
    notes = {
        "motion": "a soft specular band sweeps along the robot from the base out to the gripper and part once "
                  "per loop, off the robot at the loop point; nothing moves",
        "clean": "none needed",
        "canvas": "1948x1100 from the 5440x3072 still",
    }
    test = [0, 45, 90, 135] if "--test" in sys.argv else None
    c.run(NN, frame, img.shape, CENTRES, notes, test=test)


if __name__ == "__main__":
    main()
