"""Home hero film H-01: five Kling clips cut into one film with fades, one grade, web exports.

    python shots/hero/build.py            everything: masters, web files, posters, timing, sheets
    python shots/hero/build.py --masters  stop after the two lossless masters
    python shots/hero/build.py --reuse    web files from masters already made

Sources   home-hero/source/h01-{1-city,2-airliner,3-towers,4-dam,5-wind}.mp4 (1916x1080, 24 fps)
Masters   /tmp/h01/masters/ (lossless, not committed)
Web       home-hero/web/home-h01-16x9-1920x1080{-av1.mp4,.mp4,.webm}
          home-hero/web/home-h01-4x5-1080x1350{-av1.mp4,.mp4}
          home-hero/web/home-h01-{16x9,4x5}-poster.{avif,webp}
Timing    home-hero/timing.json
Check     home-hero/check/h01-contact-sheet.jpg, h01-phone-crops.jpg
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

import clean
import grade
import slowmo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "home-hero", "source")
OUT = os.path.join(ROOT, "home-hero")
WORK = "/tmp/h01/masters"

FPS = 24
SHOT = 4.0            # s on screen per shot, crossfades included
XFADE = 0.6
FADE_IN, FADE_OUT = 0.8, 1.0
# name, source file, first source frame, phone crop centre x (in the 1920 frame)
SHOTS = [
    ("city", "h01-1-city", 12, 1000),       # 0.5-4.5 s; towers kept in the 4:5 crop
    ("airliner", "h01-2-airliner", 25, 935),  # 1.04-5.04 s: the end, where it is largest, wingtips in frame
    ("towers", "h01-3-towers", 12, 1250),   # 0.5-4.5 s; both towers, chimney and plant
    ("dam", "h01-4-dam", 12, 1080),         # 0.5-4.5 s; the four spillways
    ("wind", "h01-5-wind", 24, 492),        # source 1.0-4.0 s slowed to 0.75x = 4 s; near turbine on the left
]
WIND_SPEED = 0.75
N = int(SHOT * FPS)                                  # 96 frames per shot
START = [i * (SHOT - XFADE) for i in range(len(SHOTS))]
LENGTH = START[-1] + SHOT                            # 17.6 s
FRAMES = int(np.ceil(LENGTH * FPS))                  # 423 frames; the last one is black
DESK, PHONE = (1920, 1080), (1080, 1350)
PHONE_W = round(1080 * PHONE[0] / PHONE[1])          # 864 px of the 1920x1080 frame


def read(path, first, count):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    for _ in range(count):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"{path}: ran out at {first + len(out)}")
        out.append(f)
    return out


def shot_frames(name, src, first):
    path = os.path.join(SRC, src + ".mp4")
    if name != "wind":
        return read(path, first, N)
    need = int(np.ceil((N - 1) * WIND_SPEED)) + 2
    frames = slowmo.slow(read(path, first, need), WIND_SPEED, N)
    frames, _ = clean.clean_wind(frames)
    return frames


def to_1920(f):
    """1916x1080 source to 1920x1080: same aspect, scaled 0.2% and one row cut top and bottom."""
    g = cv2.resize(f, (1920, 1082), interpolation=cv2.INTER_LANCZOS4)
    return g[1:1081]


def load_graded():
    raw = {name: shot_frames(name, src, first) for name, src, first, _ in SHOTS}
    stats = {k: grade.percentiles(v[::8]) for k, v in raw.items()}
    ctrl = grade.curves(stats)
    graded = {}
    for k, v in raw.items():
        g = grade.Grade(ctrl[k])
        graded[k] = [to_1920(g(f)) for f in v]
    return graded, stats, ctrl


def weights(t):
    """Opacity of each shot at time t (linear dissolves) and the fade from/to black."""
    w = []
    for i, s in enumerate(START):
        a = 0.0
        if s <= t < s + SHOT:
            a = 1.0
            if i > 0:
                a = min(a, (t - s) / XFADE)
            if i < len(START) - 1:
                a = min(a, (s + SHOT - t) / XFADE)
        w.append(a)
    w = np.array(w)
    if w.sum() > 0:
        w = w / w.sum()
    black = np.clip(t / FADE_IN, 0, 1) * np.clip((LENGTH - t) / FADE_OUT, 0, 1)
    return w, black


def frame_at(k, shots):
    t = k / FPS
    w, black = weights(t)
    acc = None
    for i, (name, *_rest) in enumerate(SHOTS):
        if w[i] <= 0:
            continue
        j = int(np.clip(round((t - START[i]) * FPS), 0, N - 1))
        f = shots[name][j].astype(np.float32) * w[i]
        acc = f if acc is None else acc + f
    if acc is None or k == FRAMES - 1:
        h, wd = next(iter(shots.values()))[0].shape[:2]
        return np.zeros((h, wd, 3), np.uint8)
    return np.clip(acc * black + 0.5, 0, 255).astype(np.uint8)


def phone_shots(shots):
    out = {}
    for name, _, _, cx in SHOTS:
        x0 = int(np.clip(cx - PHONE_W // 2, 0, 1920 - PHONE_W))
        out[name] = [cv2.resize(f[:, x0:x0 + PHONE_W], PHONE, interpolation=cv2.INTER_LANCZOS4)
                     for f in shots[name]]
    return out


def write_master(path, shots, size, grain_scale):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
                          "-c:v", "ffv1", "-pix_fmt", "bgr0", path], stdin=subprocess.PIPE)
    firsts = []
    for k in range(FRAMES):
        f = frame_at(k, shots)
        if k < FRAMES - 1:
            f = grade.grain(f, k, grain_scale)
        if k == int(np.ceil(FADE_IN * FPS)):
            firsts.append(f)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    return firsts[0]


def size_of(path):
    return os.path.getsize(path)


def x264(master, out, kbps, w, h):
    common = ["ffmpeg", "-v", "error", "-y", "-i", master, "-an", "-pix_fmt", "yuv420p"]
    enc = ["-c:v", "libx264", "-preset", "veryslow", "-profile:v", "high", "-tune", "grain",
           "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.6)}k", "-bufsize", f"{kbps * 3}k",
           "-passlogfile", os.path.join(WORK, os.path.basename(out))]
    subprocess.run(common + enc + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(common + enc + ["-pass", "2", "-movflags", "+faststart", out], check=True)


def vp9(master, out, kbps):
    common = ["ffmpeg", "-v", "error", "-y", "-i", master, "-an", "-pix_fmt", "yuv420p"]
    enc = ["-c:v", "libvpx-vp9", "-b:v", f"{kbps}k", "-deadline", "good", "-cpu-used", "1",
           "-row-mt", "1", "-auto-alt-ref", "1", "-lag-in-frames", "25", "-passlogfile", os.path.join(WORK, os.path.basename(out))]
    subprocess.run(common + enc + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(common + enc + ["-pass", "2", out], check=True)


def av1(master, out, kbps):
    common = ["ffmpeg", "-v", "error", "-y", "-i", master, "-an", "-pix_fmt", "yuv420p10le"]
    enc = ["-c:v", "libsvtav1", "-preset", "4", "-b:v", f"{kbps}k",
           "-svtav1-params", "rc=1:tune=0:film-grain=6:film-grain-denoise=0",
           "-movflags", "+faststart"]
    subprocess.run(common + enc + [out], check=True)


def fit(make, out, kbps, cap):
    """Encode, and step the rate down until the file is within its cap."""
    while True:
        make(out, kbps)
        if size_of(out) <= cap:
            return kbps
        kbps = int(kbps * cap / size_of(out) * 0.97)


def poster(frame_bgr, stem, cap=150_000):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    res = {}
    for ext, q0 in (("avif", 70), ("webp", 82)):
        q = q0
        while True:
            path = f"{stem}.{ext}"
            if ext == "avif":
                img.save(path, quality=q, speed=4)
            else:
                img.save(path, quality=q, method=6)
            if size_of(path) <= cap or q <= 30:
                break
            q -= 4
        res[ext] = q
    return res


def timing():
    shots = []
    for i, (name, *_r) in enumerate(SHOTS):
        s, e = START[i], START[i] + SHOT
        full_from = FADE_IN if i == 0 else s + XFADE
        full_to = LENGTH - FADE_OUT if i == len(SHOTS) - 1 else e - XFADE
        shots.append({"shot": i + 1, "name": name, "start": round(s, 3), "end": round(e, 3),
                      "full_from": round(full_from, 3), "full_to": round(full_to, 3)})
    return {"film": "H-01", "fps": FPS, "length": round(LENGTH, 3),
            "file_frames": FRAMES, "file_length": round(FRAMES / FPS, 3),
            "fade_in": [0.0, FADE_IN], "fade_out": [round(LENGTH - FADE_OUT, 3), round(LENGTH, 3)],
            "crossfade": XFADE, "shots": shots}


def contact_sheet(master, path, tile, per_shot=6):
    cap = cv2.VideoCapture(master)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    rows = []
    for s in timing()["shots"]:
        ks = np.linspace(s["full_from"] * FPS, s["full_to"] * FPS - 1, per_shot).round().astype(int)
        rows.append(np.hstack([cv2.resize(frames[k], tile, interpolation=cv2.INTER_AREA) for k in ks]))
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    os.makedirs(WORK, exist_ok=True)
    for d in ("web", "check"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    dm, pm = os.path.join(WORK, "h01-16x9.mkv"), os.path.join(WORK, "h01-4x5.mkv")
    pd, pp = os.path.join(WORK, "poster-16x9.png"), os.path.join(WORK, "poster-4x5.png")
    if "--reuse" not in sys.argv:
        shots, stats, ctrl = load_graded()
        with open(os.path.join(WORK, "grade.json"), "w") as fh:
            json.dump({k: {"source_pcts": stats[k].round(5).tolist(),
                           "target_pcts": ctrl[k][1][1:-1].round(5).tolist()} for k in stats}, fh, indent=1)
        cv2.imwrite(pd, write_master(dm, shots, DESK, 1.0))
        pshots = phone_shots(shots)
        del shots
        cv2.imwrite(pp, write_master(pm, pshots, PHONE, PHONE[0] / PHONE_W))
        del pshots
    first_d, first_p = cv2.imread(pd), cv2.imread(pp)
    if "--masters" in sys.argv:
        return
    web = os.path.join(OUT, "web")
    d, p = os.path.join(web, "home-h01-16x9-1920x1080"), os.path.join(web, "home-h01-4x5-1080x1350")
    report = {}
    report["d264"] = fit(lambda o, k: x264(dm, o, k, *DESK), d + ".mp4", 1750, 4_000_000)
    report["dvp9"] = fit(lambda o, k: vp9(dm, o, k), d + ".webm", 1750, 4_000_000)
    report["dav1"] = fit(lambda o, k: av1(dm, o, k), d + "-av1.mp4", 1500, 4_000_000)
    report["p264"] = fit(lambda o, k: x264(pm, o, k, *PHONE), p + ".mp4", 860, 2_000_000)
    report["pav1"] = fit(lambda o, k: av1(pm, o, k), p + "-av1.mp4", 750, 2_000_000)
    report["poster_d"] = poster(first_d, os.path.join(web, "home-h01-16x9-poster"))
    report["poster_p"] = poster(first_p, os.path.join(web, "home-h01-4x5-poster"))
    for f in os.listdir(web):
        if f.endswith((".log", ".mbtree", ".log-0.log", ".temp")) or ".log" in f:
            os.remove(os.path.join(web, f))
    with open(os.path.join(OUT, "timing.json"), "w") as fh:
        json.dump(timing(), fh, indent=2)
        fh.write("\n")
    contact_sheet(dm, os.path.join(OUT, "check", "h01-contact-sheet.jpg"), (480, 270))
    contact_sheet(pm, os.path.join(OUT, "check", "h01-phone-crops.jpg"), (216, 270), per_shot=3)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
