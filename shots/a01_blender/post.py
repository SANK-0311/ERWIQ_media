"""A-01 post: web copy (clean), the centre 4:3 crop, and review copies with the "Illustration"
chip of the still and of the nose and wingtip close-ups (rendered by still.py --closeups).

    python shots/a01_blender/post.py
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "shots", "a02_pilot"))

from PIL import Image  # noqa: E402

import post as kit_post  # noqa: E402  (the A-02 post helpers)

OUT = os.path.join(ROOT, "pilot", "a01")
NAME = "home-a01-aerospace"


def main():
    master = kit_post.read(os.path.join(OUT, "masters", f"{NAME}-1600x1100.png"))[..., :3]
    four = kit_post.centre_4_3(master)
    web, check = os.path.join(OUT, "web"), os.path.join(OUT, "check")
    kit_post.write_webp(os.path.join(web, f"{NAME}-1600x1100.webp"), master)
    kit_post.write_webp(os.path.join(web, f"{NAME}-4x3-{four.shape[1]}x{four.shape[0]}.webp"), four)
    for tag, img in (("16x11", master), ("4x3", four)):
        chip = kit_post.caption_chip(kit_post.to8(img), scale=1.4)
        Image.fromarray(chip).save(os.path.join(check, f"{NAME}-{tag}.webp"), "WEBP", quality=90, method=6)
    for path in sorted(glob.glob(os.path.join(OUT, "masters", f"{NAME}-*-closeup-*.png"))):
        close = kit_post.caption_chip(kit_post.to8(kit_post.read(path)[..., :3]), scale=1.4)
        base = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(close).save(os.path.join(check, f"{base}.webp"), "WEBP", quality=92, method=6)
        Image.fromarray(close).save(os.path.join(check, f"{base}.png"))
    Image.fromarray(kit_post.caption_chip(kit_post.to8(master), scale=1.4)).save(
        os.path.join(check, f"{NAME}-16x11.png"))


if __name__ == "__main__":
    main()
