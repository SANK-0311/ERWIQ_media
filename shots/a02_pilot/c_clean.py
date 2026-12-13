"""A-02 loop, clean version: the generated c4 video only, no points and no seam.

Inputs: pilot/kling/kling-c4-closeup.png (still) and pilot/kling/kling-c4-video.mp4 (24 fps).

    clean     the same fixed masks as the seam loop (loop_clean.py): generator marks, bonnet
              emblem, centre caps, on the still and on every frame; audio dropped
    camera    static (drift under 0.05 px), not stabilised
    loop      source frames 1..144 wrapping to 1 (frame 0 repeats frame 1), 24 to 30 fps by
              optical-flow in-betweens: 180 frames, 6 s
    grade     light, towards the brand dark look: deeper blacks, shadows leaning to ink and navy,
              smoke kept white (see grade())
    outputs   masters (local only, not committed): pilot/a02/loop/masters/
              web: pilot/a02/web/home-a02-loop-clean-{16x11-1280x880,4x3-960x720}.{mp4,webm}
              posters: pilot/a02/check/home-a02-loop-clean-*-poster.webp (first frame, chip)

    python shots/a02_pilot/c_clean.py [--test]
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_loop as cl  # noqa: E402
import loop_clean as lc  # noqa: E402

NAME = "home-a02-loop-clean"
INK = np.array([0x0A, 0x0F, 0x1A], np.float32) / 255.0
NAVY = np.array([0x1D, 0x2F, 0x4E], np.float32) / 255.0
WHITE = np.array([0xF5, 0xF5, 0xF7], np.float32) / 255.0
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

BLACK_POINT = 0.012     # a little deeper black
SHADOW_GAMMA = 1.06     # slightly denser shadows, mids and highs almost untouched
NAVY_TINT = 0.22        # how far the shadows lean to navy
SMOKE_NEUTRAL = 0.35    # how far bright, pale areas (smoke) move to neutral white


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def grade(rgb):
    """Light grade on a float RGB frame (0..1)."""
    x = np.clip((rgb - BLACK_POINT) / (1 - BLACK_POINT), 0, 1)
    lum = x @ LUMA
    dense = lum ** SHADOW_GAMMA
    x = x * (dense / np.maximum(lum, 1e-6))[..., None]
    lum = dense

    # shadows lean to navy, the deepest ones to ink
    shade = (1 - smoothstep(lum / 0.35)) * NAVY_TINT
    hue = NAVY / (NAVY @ LUMA) * (1 - smoothstep(lum / 0.06))[..., None] \
        + INK / (INK @ LUMA) * smoothstep(lum / 0.06)[..., None]
    hue = hue * 0.5 + (NAVY / (NAVY @ LUMA)) * 0.5
    x = x * (1 - shade[..., None]) + (lum[..., None] * hue) * shade[..., None]

    # smoke: bright and pale stays white (a touch cooler at most, never blue)
    sat = x.max(-1) - x.min(-1)
    pale = smoothstep((lum - 0.30) / 0.35) * (1 - smoothstep((sat - 0.08) / 0.12))
    white = lum[..., None] * WHITE / (WHITE @ LUMA)
    x = x * (1 - SMOKE_NEUTRAL * pale[..., None]) + white * (SMOKE_NEUTRAL * pale[..., None])
    return np.clip(x, 0, 1).astype(np.float32)


def main():
    test = "--test" in sys.argv
    t0 = time.time()
    still = cv2.cvtColor(cv2.imread(cl.STILL), cv2.COLOR_BGR2RGB)
    hard, caps = lc.build(still, 1.0)
    os.makedirs(cl.MASTERS, exist_ok=True)
    clean_still = lc.apply(still, hard, caps, 1.0)
    graded_still = cl.to8(grade(cv2.resize(clean_still, (cl.CW, 1084), interpolation=cv2.INTER_AREA)
                                .astype(np.float32) / 255.0))
    cv2.imwrite(os.path.join(cl.MASTERS, f"{NAME}-still-1920x1084.png"), cv2.cvtColor(graded_still, cv2.COLOR_RGB2BGR))

    frames = cl.decode(cl.VIDEO)
    vh, vc = lc.for_size(hard, caps, (frames.shape[2], frames.shape[1]))
    frames = np.stack([lc.apply(f, vh, vc, frames.shape[2] / lc.STILL_W) for f in frames])
    frames = np.concatenate([frames[1:cl.LOOP_IN + 1], frames[1:2]])   # as in c_loop.py
    rt = cl.Retimer(frames)
    print(f"{len(frames)} frames ready, {time.time() - t0:.0f} s")

    if test:
        os.makedirs("/tmp/c4/clean", exist_ok=True)
        for k in (0, 90):
            base = cl.to_canvas(rt.frame(k))
            pair = np.concatenate([cl.to8(base), cl.to8(grade(base))], 1)[cl.CROP[0]:cl.CROP[1]]
            cv2.imwrite(f"/tmp/c4/clean/k{k:03d}.jpg", cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        return

    writers = {key: cl.master_writer(os.path.join(cl.MASTERS, f"{NAME}-{key}-1920x{r1 - r0}.mp4"), cl.CW, r1 - r0)
               for key, (_, (r0, r1)) in cl.WEB_SIZES.items()}
    first = None
    for k in range(cl.LOOP_OUT):
        out = grade(cl.to_canvas(rt.frame(k)))
        if first is None:
            first = out
        img = cl.to8(out)
        for key, (_, (r0, r1)) in cl.WEB_SIZES.items():
            writers[key].stdin.write(img[r0:r1].tobytes())
    for w in writers.values():
        w.stdin.close()
        w.wait()
    print(f"masters written, {time.time() - t0:.0f} s")

    sizes = {}
    for key, (size, (r0, r1)) in cl.WEB_SIZES.items():
        master = os.path.join(cl.MASTERS, f"{NAME}-{key}-1920x{r1 - r0}.mp4")
        sizes.update(cl.encode_web(master, size, os.path.join(cl.WEB, f"{NAME}-{key}-{size[0]}x{size[1]}")))
        _, b = cl.poster(first[r0:r1], size, os.path.join(cl.CHECK, f"{NAME}-{key}-poster.webp"))
        sizes[f"{NAME}-{key}-poster.webp"] = b
    notes = {
        "source": "pilot/kling/kling-c4-video.mp4 and kling-c4-closeup.png (paid Kling plan, commercial use)",
        "loop": {"frames": cl.LOOP_OUT, "fps": cl.FPS_OUT, "seconds": cl.LOOP_OUT / cl.FPS_OUT,
                 "source_frames": "1 to 144, wrapping to 1 (frame 0 repeats frame 1)",
                 "retime": "24 to 30 fps by optical-flow in-betweens"},
        "clean": "generator marks, bonnet emblem and centre caps removed with fixed masks (loop_clean.py)",
        "grade": {"black_point": BLACK_POINT, "shadow_gamma": SHADOW_GAMMA, "navy_tint": NAVY_TINT,
                  "smoke_neutral": SMOKE_NEUTRAL},
        "camera": "static (drift under 0.05 px), not stabilised", "audio": "none",
        "sizes_bytes": sizes, "render_seconds": round(time.time() - t0),
    }
    with open(os.path.join(cl.WEB, f"{NAME}.json"), "w") as fh:
        json.dump(notes, fh, indent=2)
    print(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main()
