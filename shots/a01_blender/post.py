"""A-01 post: web copy (clean), the centre 4:3 crop, review copies with the "Illustration" chip,
and a close-up crop of the left wingtip at full resolution.

    python shots/a01_blender/post.py [--tip X Y]    # X Y: wingtip centre in the master, pixels
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "shots", "a02_pilot"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import post as kit_post  # noqa: E402  (the A-02 post helpers)

OUT = os.path.join(ROOT, "pilot", "a01")
NAME = "home-a01-aerospace"
TIP = (1210, 640)           # left wingtip in the 1600x1100 master
TIP_SIZE = (800, 550)       # crop at full resolution, 16:11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", nargs=2, type=int, default=TIP)
    opts = ap.parse_args()
    master = kit_post.read(os.path.join(OUT, "masters", f"{NAME}-1600x1100.png"))[..., :3]
    four = kit_post.centre_4_3(master)
    web, check = os.path.join(OUT, "web"), os.path.join(OUT, "check")
    kit_post.write_webp(os.path.join(web, f"{NAME}-1600x1100.webp"), master)
    kit_post.write_webp(os.path.join(web, f"{NAME}-4x3-{four.shape[1]}x{four.shape[0]}.webp"), four)
    for tag, img in (("16x11", master), ("4x3", four)):
        chip = kit_post.caption_chip(kit_post.to8(img), scale=1.4)
        Image.fromarray(chip).save(os.path.join(check, f"{NAME}-{tag}.webp"), "WEBP", quality=90, method=6)
    # wingtip close-up: native pixels, no resampling
    w, h = TIP_SIZE
    x0 = int(np.clip(opts.tip[0] - w // 2, 0, master.shape[1] - w))
    y0 = int(np.clip(opts.tip[1] - h // 2, 0, master.shape[0] - h))
    tip = master[y0:y0 + h, x0:x0 + w]
    chip = kit_post.caption_chip(kit_post.to8(tip), scale=1.0)
    Image.fromarray(chip).save(os.path.join(check, f"{NAME}-wingtip-closeup.webp"), "WEBP", quality=92, method=6)
    Image.fromarray(chip).save(os.path.join(check, f"{NAME}-wingtip-closeup.png"))
    Image.fromarray(kit_post.caption_chip(kit_post.to8(master), scale=1.4)).save(
        os.path.join(check, f"{NAME}-16x11.png"))
    print("[post] wingtip crop at", (x0, y0, w, h))


if __name__ == "__main__":
    main()
