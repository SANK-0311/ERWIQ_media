"""A-09 Earth Systems, the deeper grade used on the site: the shared sector grade, then more dusk.

Settings: luminance gamma 1.30, exposure 0.86, blue parts 25 % towards navy (the warm sunrise keeps its colour).

Renders the whole loop again from pilot/sectors/a09-still.png (shots/sectors/a09.py) into pilot/a09/:
masters, web files, and posters without the review caption chip (the site draws its own caption).

    pip install numpy opencv-python-headless pillow        # and ffmpeg
    python scripts/a09_dusk_grade.py                       # about 3 minutes
    python scripts/a09_dusk_grade.py --preview out.png     # first frame: shared grade | this grade
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shots", "sectors"))
import a09  # noqa: E402
import common as c  # noqa: E402

GAMMA, EXPOSURE, COOL = 1.30, 0.86, 0.25
shared_grade = c.grade


def dusk(rgb):
    x = shared_grade(rgb)
    lum = x @ c.LUMA
    new = (lum ** GAMMA) * EXPOSURE
    y = x * (new / np.maximum(lum, 1e-6))[..., None]
    # a wide, soft split between warm and cool, so no edge shows in the sky
    warm = np.clip((x[..., 0] - x[..., 2] + 0.45) / 0.9, 0, 1)
    w = (COOL * (1 - warm))[..., None]
    navy = c.NAVY / (c.NAVY @ c.LUMA)
    y = y * (1 - w) + np.minimum(new[..., None] * navy, 1) * w
    return np.clip(y, 0, 1).astype(np.float32)


def main():
    if "--preview" in sys.argv:
        img = c.read_still(a09.NN)
        x0, x1 = c.crop_box(img.shape, "16x11", a09.CENTRES["16x11"])
        pair = np.hstack([c.to8(g(img))[:, x0:x1] for g in (shared_grade, dusk)])
        cv2.imwrite(sys.argv[sys.argv.index("--preview") + 1], cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        return
    c.grade = dusk
    c.post.caption_chip = lambda rgb8, **_: rgb8
    a09.main()
    path = os.path.join(ROOT, "pilot", "a09", "web", "home-a09-loop-clean.json")
    with open(path) as fh:
        info = json.load(fh)
    info["grade"]["then"] = {"script": "scripts/a09_dusk_grade.py", "gamma": GAMMA, "exposure": EXPOSURE, "cool_to_navy": COOL}
    info["poster"] = "no caption chip"
    with open(path, "w") as fh:
        json.dump(info, fh, indent=2)


if __name__ == "__main__":
    main()
