"""Shared steps for the sector loops (A-01, A-03 to A-09), the same look and outputs as the A-02
clean loop (shots/a02_pilot/c_clean.py).

Each sector script cleans its still, then gives a frame for every step of a 6 s loop at 30 fps
(180 frames, frame 180 equal to frame 0), made only from the still with the camera locked:
nothing in the picture changes shape, only light, smoke, bubbles, particles, sparks or rotors
move as the sector notes say.

    grade     the A-02 light grade (c_clean.grade, same numbers), the same on all sectors
    crops     full height, 16:11 for Home and 4:3 for Industries, centred per sector
    outputs   masters (local only, not committed): pilot/aNN/loop/masters/
              web: pilot/aNN/web/home-aNN-loop-clean-{16x11-1280x880,4x3-960x720}.{mp4,webm}
              posters: pilot/aNN/check/home-aNN-loop-clean-*-poster.webp (first frame, chip)
"""
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "shots", "a02_pilot"))
import post  # noqa: E402  (caption chip and 8-bit helpers, as for A-02)

FPS = 30
FRAMES = 180                      # 6 s; frame 180 is frame 0 again
VIDEO_KBPS = 1950                 # about 1.5 MB for 6 s with the container, as A-02
WEB_SIZES = {"16x11": (1280, 880), "4x3": (960, 720)}
ASPECT = {"16x11": 16 / 11, "4x3": 4 / 3}

# the A-02 light grade (shots/a02_pilot/c_clean.py), copied so the numbers stay together
INK = np.array([0x0A, 0x0F, 0x1A], np.float32) / 255.0
NAVY = np.array([0x1D, 0x2F, 0x4E], np.float32) / 255.0
WHITE = np.array([0xF5, 0xF5, 0xF7], np.float32) / 255.0
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
BLACK_POINT = 0.012
SHADOW_GAMMA = 1.06
NAVY_TINT = 0.22
SMOKE_NEUTRAL = 0.35


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def grade(rgb):
    """Light grade on a float RGB frame (0..1): the same function as c_clean.grade."""
    x = np.clip((rgb - BLACK_POINT) / (1 - BLACK_POINT), 0, 1)
    lum = x @ LUMA
    dense = lum ** SHADOW_GAMMA
    x = x * (dense / np.maximum(lum, 1e-6))[..., None]
    lum = dense
    shade = (1 - smoothstep(lum / 0.35)) * NAVY_TINT
    hue = NAVY / (NAVY @ LUMA) * (1 - smoothstep(lum / 0.06))[..., None] \
        + INK / (INK @ LUMA) * smoothstep(lum / 0.06)[..., None]
    hue = hue * 0.5 + (NAVY / (NAVY @ LUMA)) * 0.5
    x = x * (1 - shade[..., None]) + (lum[..., None] * hue) * shade[..., None]
    sat = x.max(-1) - x.min(-1)
    pale = smoothstep((lum - 0.30) / 0.35) * (1 - smoothstep((sat - 0.08) / 0.12))
    white = lum[..., None] * WHITE / (WHITE @ LUMA)
    x = x * (1 - SMOKE_NEUTRAL * pale[..., None]) + white * (SMOKE_NEUTRAL * pale[..., None])
    return np.clip(x, 0, 1).astype(np.float32)


def luma(rgb):
    return (rgb @ LUMA).astype(np.float32)


# input ---------------------------------------------------------------------------------
def still_path(nn):
    return os.path.join(ROOT, "pilot", "sectors", f"a{nn}-still.png")


def read_still(nn, height=None):
    """The sector still as float RGB 0..1 (alpha dropped), resized to `height` if given."""
    img = cv2.imread(still_path(nn), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if height and img.shape[0] != height:
        w = int(round(img.shape[1] * height / img.shape[0]))
        img = cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


# clean-up ------------------------------------------------------------------------------
def poly_mask(shape, polys, width=0):
    """Mask from polygons (filled) or polylines (width > 0), in canvas pixels."""
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        p = np.round(np.array(p, np.float32)).astype(np.int32)
        if width:
            cv2.polylines(m, [p], False, 1, int(width), cv2.LINE_AA)
        else:
            cv2.fillPoly(m, [p], 1, cv2.LINE_AA)
    return m


def fill(img, mask, shift=(0, 0), radius=5, grain=1.0):
    """Fill `mask` keeping the surface's texture: smooth fill by inpainting, then the fine
    texture taken from the same picture moved by `shift` (dx, dy) onto the hole."""
    img8 = post.to8(img, dither=False)
    m = (mask > 0).astype(np.uint8)
    low = cv2.inpaint(img8, m, radius, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    low = np.where(m[..., None] > 0, cv2.GaussianBlur(low, (0, 0), 2.0), low)
    hf = img - cv2.GaussianBlur(img, (0, 0), 2.5)
    dx, dy = shift
    hf = np.roll(hf, (dy, dx), (0, 1))
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
    soft = np.maximum(soft, m.astype(np.float32))[..., None]
    filled = low + hf * grain
    return np.clip(img * (1 - soft) + filled * soft, 0, 1).astype(np.float32)


def blur_patch(img, mask, sigma):
    """Soften whatever is under `mask` (garbled print on parts) so it reads as no text."""
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(1.0, sigma / 2))
    soft = np.clip(np.maximum(soft, mask.astype(np.float32)), 0, 1)[..., None]
    return img * (1 - soft) + cv2.GaussianBlur(img, (0, 0), sigma) * soft


# loop helpers ----------------------------------------------------------------------------
def periodic_noise(h, w, scale, seed, octaves=3):
    """Smooth noise, 0 mean and about unit spread, that repeats across both edges, so it can be
    slid by whole widths or heights and still join (features about `scale` pixels)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        s = scale / (2 ** o)
        spec = np.exp(-(f * s) ** 2 * 2.0) * (f > 0)
        ph = rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))
        out += amp * np.real(np.fft.ifft2(spec * ph)).astype(np.float32)
        amp *= 0.5
    return (out / (out.std() + 1e-9)).astype(np.float32)


def phase(k):
    """Loop position 0..1 for frame k (wraps)."""
    return (k % FRAMES) / FRAMES


def bilerp(img, mx, my):
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


# output --------------------------------------------------------------------------------
def crop_box(shape, key, cx):
    h, w = shape[:2]
    cw = int(round(h * ASPECT[key]))
    x0 = int(round(np.clip(cx - cw / 2, 0, w - cw)))
    return x0, x0 + cw


def master_writer(path, w, h):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "10",
                             "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)


def encode_web(master, size, stem):
    """Two-pass H.264 (MP4) and VP9 (WebM), no audio, as A-02 (c_loop.encode_web)."""
    w, h = size
    vf = f"scale={w}:{h}:flags=lanczos,format=yuv420p"
    mp4, webm = stem + ".mp4", stem + ".webm"
    log = stem + "-pass"
    common = ["-v", "error", "-y", "-i", master, "-an", "-vf", vf, "-r", str(FPS)]
    x264 = ["-c:v", "libx264", "-preset", "veryslow", "-profile:v", "high", "-b:v", f"{VIDEO_KBPS}k",
            "-maxrate", f"{int(VIDEO_KBPS * 1.6)}k", "-bufsize", f"{VIDEO_KBPS * 2}k", "-g", str(FRAMES),
            "-passlogfile", log]
    subprocess.run(["ffmpeg"] + common + x264 + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(["ffmpeg"] + common + x264 + ["-pass", "2", "-movflags", "+faststart", mp4], check=True)
    vp9 = ["-c:v", "libvpx-vp9", "-b:v", f"{VIDEO_KBPS}k", "-deadline", "good", "-cpu-used", "1", "-row-mt", "1",
           "-g", str(FRAMES), "-passlogfile", log]
    subprocess.run(["ffmpeg"] + common + vp9 + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(["ffmpeg"] + common + vp9 + ["-pass", "2", webm], check=True)
    for f in os.listdir(os.path.dirname(stem)):
        if f.startswith(os.path.basename(log)):
            os.remove(os.path.join(os.path.dirname(stem), f))
    return {os.path.basename(mp4): os.path.getsize(mp4), os.path.basename(webm): os.path.getsize(webm)}


def poster(rgb, size, path, limit=200_000):
    """First frame, chip on, WebP under `limit` bytes (as A-02)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    img = Image.fromarray(post.caption_chip(post.to8(small), scale=size[0] / 1600 * 1.1))
    for q in range(90, 40, -4):
        img.save(path, "WEBP", quality=q, method=6)
        if os.path.getsize(path) <= limit:
            break
    return os.path.getsize(path)


DITHER = None


def to8(rgb):
    """8-bit with the same small dither on every frame (so flat dark areas don't band or crawl)."""
    global DITHER
    if DITHER is None or DITHER.shape[:2] != rgb.shape[:2]:
        DITHER = np.random.default_rng(5).uniform(-0.5, 0.5, rgb.shape).astype(np.float32)
    return np.clip(rgb * 255 + 0.5 + DITHER, 0, 255).astype(np.uint8)


def run(nn, frame, shape, centres, notes, test=None):
    """Write the loop: `frame(k)` gives the ungraded canvas for frame k (0..179).

    test: list of frames to save as graded JPEG previews instead (no video)."""
    name = f"home-a{nn}-loop-clean"
    base = os.path.join(ROOT, "pilot", f"a{nn}")
    masters, web, check = (os.path.join(base, d) for d in ("loop/masters", "web", "check"))
    boxes = {key: crop_box(shape, key, centres[key]) for key in WEB_SIZES}
    t0 = time.time()
    if test is not None:
        os.makedirs("/tmp/sec/test", exist_ok=True)
        for k in test:
            img = to8(grade(frame(k)))
            x0, x1 = boxes["16x11"]
            cv2.imwrite(f"/tmp/sec/test/a{nn}-k{k:03d}.jpg", cv2.cvtColor(img[:, x0:x1], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"test frames in {time.time() - t0:.0f} s")
        return
    seam = float(np.abs(frame(FRAMES) - frame(0)).max())
    writers = {key: master_writer(os.path.join(masters, f"{name}-{key}-{x1 - x0}x{shape[0]}.mp4"), x1 - x0, shape[0])
               for key, (x0, x1) in boxes.items()}
    first = None
    for k in range(FRAMES):
        out = grade(frame(k))
        if first is None:
            first = out
        img = to8(out)
        for key, (x0, x1) in boxes.items():
            writers[key].stdin.write(np.ascontiguousarray(img[:, x0:x1]).tobytes())
        if k % 30 == 0:
            print(f"frame {k}, {time.time() - t0:.0f} s", flush=True)
    for w in writers.values():
        w.stdin.close()
        w.wait()
    still = os.path.join(masters, f"{name}-first-frame-{shape[1]}x{shape[0]}.png")
    cv2.imwrite(still, cv2.cvtColor(to8(first), cv2.COLOR_RGB2BGR))
    render_s = round(time.time() - t0)
    sizes = {}
    for key, (x0, x1) in boxes.items():
        size = WEB_SIZES[key]
        master = os.path.join(masters, f"{name}-{key}-{x1 - x0}x{shape[0]}.mp4")
        os.makedirs(web, exist_ok=True)
        sizes.update(encode_web(master, size, os.path.join(web, f"{name}-{key}-{size[0]}x{size[1]}")))
        sizes[f"{name}-{key}-poster.webp"] = poster(first[:, x0:x1], size,
                                                     os.path.join(check, f"{name}-{key}-poster.webp"))
    info = {
        "source": f"pilot/sectors/a{nn}-still.png",
        "loop": {"frames": FRAMES, "fps": FPS, "seconds": FRAMES / FPS,
                 "seam_max_difference": round(seam, 6)},
        "camera": "locked, from the still (no zoom, no move)", "audio": "none",
        "grade": {"black_point": BLACK_POINT, "shadow_gamma": SHADOW_GAMMA, "navy_tint": NAVY_TINT,
                  "smoke_neutral": SMOKE_NEUTRAL, "same_as": "shots/a02_pilot/c_clean.py"},
        "crops": {key: {"columns": [x0, x1], "canvas": [shape[1], shape[0]]} for key, (x0, x1) in boxes.items()},
        **notes,
        "sizes_bytes": sizes, "frames_seconds": render_s, "total_seconds": round(time.time() - t0),
    }
    with open(os.path.join(web, f"{name}.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))
