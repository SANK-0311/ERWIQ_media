"""A-02 loop: "The Model's View" (round 5 look) over the generated c4 video, as a seamless loop.

Inputs: pilot/kling/kling-c4-closeup.png (still) and pilot/kling/kling-c4-video.mp4 (24 fps,
first frame = last frame = the still, locked camera; checked: drift under 0.05 px, frame 144
matches frame 0, so one loop is 144 source frames, 6 s).

    clean     fixed masks from loop_clean.py on the still and on every frame (generator marks,
              bonnet emblem, centre caps); audio dropped
    once      from the cleaned still: canvas, depth, car mask, field and the point grid
              (round 5 code, c4 geometry); the still lines up with frame 0 to 0.1 px
    retime    24 to 30 fps by optical-flow in-betweens (DIS), so smoke moves smoothly: the
              loop stays 6 s, 180 frames
    animate   over one loop, eased (cosine): the seam sweeps from 35% to 70% of the car's length
              and back; points shimmer softly (field brightness +-10%, two slow waves a loop),
              never flicker: each point fades in and out over a short stretch of the seam's
              travel; behind the seam paint and glass go near black as in round 5; the smoke
              is each frame's own, continuous across the seam
    outputs   masters (local only, not committed): pilot/a02/loop/masters/
              web: pilot/a02/web/home-a02-loop-c-view-{16x11-1280x880,4x3-960x720}.{mp4,webm}
              posters: pilot/a02/check/home-a02-loop-c-view-*-poster.webp (first frame, chip)

    python shots/a02_pilot/c_loop.py [--fresh] [--test]
"""
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_view as cv  # noqa: E402
import c_view_r4 as r4  # noqa: E402
import c_view_r5 as r5  # noqa: E402
import loop_clean as lc  # noqa: E402
import post  # noqa: E402

ROOT = cv.ROOT
STILL = os.path.join(ROOT, "pilot", "kling", "kling-c4-closeup.png")
VIDEO = os.path.join(ROOT, "pilot", "kling", "kling-c4-video.mp4")
CACHE = os.path.join(ROOT, "pilot", "a02", "layers", "c4-loop.npz")
MASTERS = os.path.join(ROOT, "pilot", "a02", "loop", "masters")     # ignored by .gitignore
WEB = os.path.join(ROOT, "pilot", "a02", "web")
CHECK = os.path.join(ROOT, "pilot", "a02", "check")
NAME = "home-a02-loop-c-view"

K = 0.6                                   # render canvas = 0.6 x the 3200 work canvas
CW, CH = 1920, 1440                       # 4:3 render canvas (1.5 x the 1280 web width)
CROP = (36, 1356)                         # 16:11 rows on it
LOOP_IN, FPS_IN, FPS_OUT = 144, 24, 30
LOOP_OUT = LOOP_IN * FPS_OUT // FPS_IN    # 180
SEAM_RANGE = (0.35, 0.70)
SHIMMER, SHIMMER_WAVES = 0.10, 2
DISSOLVE = 160 * K
TINT_REACH = 80 * K
WEB_SIZES = {"16x11": ((1280, 880), CROP), "4x3": ((960, 720), (0, CH))}
VIDEO_KBPS = 1950                         # about 1.5 MB for 6 s with the container

# c4 geometry: wheels in still px (5440x3072), door shut-line on the 3200 work canvas
WHEELS_C4 = [((3066, 2105), (370, 525)), ((5035, 2005), (185, 405))]
SHUT_LINE_C4 = [(2176, 594), (2118, 714), (2059, 833), (2091, 901), (2103, 992), (2107, 1109),
                (2109, 1251), (2111, 1298)]
FIELD_STOPS = [(0.0, (0x78, 0xB0, 0xF2)), (0.42, (0xAE, 0xD0, 0xF7)), (0.70, (0xEE, 0xF5, 0xFD)),
               (0.84, (0xF2, 0xEB, 0xD5)), (1.0, (0xE2, 0xAE, 0x4A))]


def use_c4():
    """Point the shared round 3-5 code at the c4 picture. Points: round 5's look, spaced for a
    1280 px wide frame, and fewer of the larger bright ones."""
    cv.WHEELS = WHEELS_C4
    r4.SHUT_LINE = SHUT_LINE_C4
    r5.ROW_PX = 17.0
    r5.MIN_GAP = 6.0
    r5.BIG_SHARE = 0.01


def ramp(t):
    t = np.clip(t, 0, 1)
    xs = [s for s, _ in FIELD_STOPS]
    cols = np.array([c for _, c in FIELD_STOPS], np.float32) / 255.0
    return np.stack([np.interp(t, xs, cols[:, i]) for i in range(3)], -1).astype(np.float32)


smoothstep = r5.smoothstep


# once, from the still ----------------------------------------------------------------------
def flow_field(car, n, span):
    """Round 5's field with a little more weight where the air turns over the roof and the tail."""
    top, bot, x0, x1 = span
    h, w = car.shape
    m = car.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ns = np.stack([cv2.GaussianBlur(n[..., i] * m, (0, 0), 10) for i in range(3)], -1)
    ns /= np.linalg.norm(ns, axis=-1, keepdims=True) + 1e-9
    curv = np.sqrt((np.gradient(ns, axis=1) ** 2).sum(-1) + (np.gradient(ns, axis=0) ** 2).sum(-1))
    curv = np.clip(curv / (np.percentile(curv[car > 0], 95) + 1e-9), 0, 1)
    height = np.clip((bot[None] - yy) / np.maximum(bot - top, 1)[None], 0, 1)
    roof = height ** 4
    arch = np.zeros((h, w), np.float32)
    for cx, cy, ax, ay in r5.wheels():
        r = np.sqrt(((xx - cx) / (1.1 * ax)) ** 2 + ((yy - cy) / (1.1 * ay)) ** 2)
        upper = np.clip((cy + 0.33 * ay - yy) / (0.33 * ay), 0, 1)
        arch = np.maximum(arch, np.exp(-((r - 1.0) / 0.10) ** 2) * upper)
    right = np.where(car.any(1), w - 1 - car[:, ::-1].argmax(1), 0).astype(np.float32)
    right = ndimage.gaussian_filter1d(right, 20)
    rear = np.exp(-np.clip(right[:, None] - xx, 0, None) / 70.0)
    f = 0.30 * curv + 0.80 * roof + 0.35 * arch + 0.72 * rear
    f = r5.norm_blur(f, m, 28)
    v = f[car > 0]
    lo, hi = np.percentile(v, 10), np.percentile(v, 98.6)
    return (np.clip((f - lo) / (hi - lo), 0, 1) ** 1.3 * m).astype(np.float32)


def detail_map(base, car):
    """Even on the body (no speckle from the paint's reflections); the wheels keep their spokes."""
    lum = post.luma(base).astype(np.float32)
    out = np.ones(car.shape, np.float32)
    for wh in r5.wheels():
        r, _ = r5.wheel_radius(car.shape, wh)
        inside = r < 1
        v = lum[inside]
        lo, hi = np.percentile(v, 25), np.percentile(v, 97)
        wheel = 0.35 + 1.1 * np.clip((lum - lo) / (hi - lo), 0, 1)
        soft = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 8)
        out = out * (1 - soft) + wheel * soft
    return out


def prepare(fresh=False):
    if os.path.exists(CACHE) and not fresh:
        return dict(np.load(CACHE))
    t0 = time.time()
    still = cv2.cvtColor(cv2.imread(STILL), cv2.COLOR_BGR2RGB)
    hard, caps = lc.build(still, 1.0)
    clean = lc.apply(still, hard, caps, 1.0)
    img, top = cv.canvas(clean.astype(np.float64) / 255.0)
    work_src = img[top:top + int(round(still.shape[0] * cv.SCALE))]
    car_w, disp_w = cv.car_and_depth(work_src)
    car = np.zeros(img.shape[:2], np.float32)
    disp = np.zeros(img.shape[:2], np.float32)
    car[top:top + car_w.shape[0]] = car_w
    disp[top:top + disp_w.shape[0]] = disp_w
    # smoke wisps across the body show up as small depth bumps that break the rows; the body's
    # own shape is far broader, so smooth the depth inside the car first
    disp = np.where(car > 0, r5.norm_blur(disp, car, 14), disp).astype(np.float32)
    zs, P, n = cv.lift(car, disp)
    span = cv.column_span(car)
    field = flow_field(car, n, span)
    detail = detail_map(img, car)
    x, y, z, grid = r5.body_points(car, P, zs, span[1])
    top_s, bot_s, x0, x1 = span
    data = dict(car=car, field=field, detail=detail, x=x, y=y, z=z, x0=x0, x1=x1,
                hard=hard, caps=caps, still=(img * 255 + 0.5).astype(np.uint8),
                ribs=grid["ribs"], grid_points=grid["grid_points"])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **data)
    print(f"prepared in {time.time() - t0:.0f} s: {grid}")
    return data


class Static:
    """Everything that stays put, on the render canvas."""

    def __init__(self, data):
        size = (CW, CH)
        self.car = cv2.resize(data["car"], size, interpolation=cv2.INTER_AREA)
        self.carf = cv2.GaussianBlur(self.car, (0, 0), 3 * K)
        self.field = cv2.resize(data["field"], size, interpolation=cv2.INTER_AREA)
        self.x0, self.x1 = float(data["x0"]), float(data["x1"])
        x, y, z = data["x"] * K, data["y"] * K, data["z"]
        rng = np.random.default_rng(31)
        near = np.clip((z.max() - z) / (z.max() - z.min()), 0, 1)
        self.big = rng.uniform(0, 1, len(x)) < r5.BIG_SHARE
        self.radius = (1.2 + 1.0 * near ** 1.3) * np.where(self.big, 1.5, 1.0)  # 0.8-1.45 px on the web frame
        detail = cv2.resize(data["detail"], size, interpolation=cv2.INTER_AREA)
        xi = np.clip(np.round(x).astype(int), 0, CW - 1)
        yi = np.clip(np.round(y).astype(int), 0, CH - 1)
        self.x, self.y, self.xi, self.yi = x, y, xi, yi
        self.f = self.field[yi, xi]
        self.lit = (0.74 + 0.5 * self.f) * (0.84 + 0.36 * near) * detail[yi, xi]
        self.edge = rng.normal(0, 22 * K, len(x))                        # ragged seam edge, fixed per point
        self.gate = rng.uniform(0, 1, len(x))                            # when each point appears, fixed
        noise = cv2.GaussianBlur(rng.uniform(0, 1, (CH, CW)).astype(np.float32), (0, 0), 40)
        noise = (noise - noise.min()) / (noise.max() - noise.min())
        self.phase = 2 * np.pi * 2 * noise[yi, xi]                       # slow waves across the body
        ys = np.array([p[1] for p in r4.SHUT_LINE], float)
        xs = np.array([p[0] for p in r4.SHUT_LINE], float)
        self.ref = np.interp(1180, ys, xs)

    def seam(self, t):
        """Signed distance from the seam on the render canvas, positive behind it."""
        shift = self.x0 + t * (self.x1 - self.x0) - self.ref
        xs_work = r4.seam_curve(2400, shift)
        xs = np.interp(np.arange(CH) / K, np.arange(2400), xs_work) * K
        slope = np.gradient(xs)
        d = (np.arange(CW, dtype=np.float32)[None, :] - xs[:, None]) / np.sqrt(1 + slope[:, None] ** 2)
        return d.astype(np.float32)


# frames ------------------------------------------------------------------------------------
def decode(path):
    w, h = 1916, 1080
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


class Retimer:
    """Frames at 30 fps from the 24 fps clip: in-betweens by optical flow both ways (DIS)."""

    def __init__(self, frames):
        self.frames = frames
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.cache = {}
        h, w = frames.shape[1:3]
        self.grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)

    def flows(self, i):
        if i not in self.cache:
            a = cv2.cvtColor(self.frames[i], cv2.COLOR_RGB2GRAY)
            b = cv2.cvtColor(self.frames[i + 1], cv2.COLOR_RGB2GRAY)
            sa, sb = cv2.pyrDown(a), cv2.pyrDown(b)
            f01 = cv2.resize(self.dis.calc(sa, sb, None), a.shape[::-1]) * 2
            f10 = cv2.resize(self.dis.calc(sb, sa, None), a.shape[::-1]) * 2
            self.cache = {i: (f01, f10)}
        return self.cache[i]

    def frame(self, k):
        s = k * FPS_IN / FPS_OUT
        i = int(np.floor(s + 1e-9))
        a = s - i
        if a < 1e-6:
            return self.frames[i]
        f01, f10 = self.flows(i)
        m0 = self.grid - a * f01
        m1 = self.grid - (1 - a) * f10
        w0 = cv2.remap(self.frames[i], m0[..., 0], m0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(self.frames[i + 1], m1[..., 0], m1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.clip(w0 * (1 - a) + w1 * a + 0.5, 0, 255).astype(np.uint8)


def to_canvas(frame8):
    """The video frame on the render canvas, extended above and below as the stills were."""
    f = cv2.resize(frame8, (CW, 1084), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    top, bottom = int(round(cv.EXTEND[0] * K)), CH - 1084 - int(round(cv.EXTEND[0] * K))
    above = cv.stretch_rows(f[:180][::-1], top, dark=0.5)[::-1]
    below = cv.stretch_rows(f[-336:], bottom, dark=0.45)
    return np.concatenate([above, f[180:-336], below], 0).astype(np.float32)


def compose(base, st, t, phi):
    d = st.seam(t)
    a = cv.smoke_alpha(base).astype(np.float32)
    fade = smoothstep((d + DISSOLVE / 2) / DISSOLVE) * st.carf
    keep_smoke = r5.smoke_only(base)
    out = base * (1 - fade * (1 - (keep_smoke + 0.05 * (1 - keep_smoke))))[..., None]
    quiet = 0.4 + 0.6 * smoothstep(d / (220 * K))

    dp = d[st.yi, st.xi] + st.edge
    p = np.clip((dp + DISSOLVE / 2) / DISSOLVE, 0, 1)
    vis = smoothstep((p ** 1.6 - st.gate) / 0.12)                       # fades in, never pops
    on = vis > 1e-3
    f = st.f[on] * quiet[st.yi[on], st.xi[on]]
    shimmer = 1 + SHIMMER * np.sin(2 * np.pi * SHIMMER_WAVES * phi + st.phase[on])
    colour = ramp(f) * (st.lit[on] * 1.5 * shimmer)[:, None]
    colour[st.big[on]] *= 1.1
    layer = cv.splat((CH, CW), st.x[on], st.y[on], st.radius[on], colour, (0.4 + 0.6 * p[on]) * vis[on])
    out = out + (layer * (1 - 0.5 * a)[..., None]).astype(np.float32)

    behind = (st.car > 0.5) & (d > -DISSOLVE / 2)
    dist, idx = ndimage.distance_transform_edt(~behind, return_indices=True)
    near_pts = np.clip(1 - dist / TINT_REACH, 0, 1) ** 2 * (dist > 0)
    f_out = cv2.GaussianBlur((st.field * quiet)[idx[0], idx[1]], (0, 0), 25 * K)
    tint = ramp(f_out)
    tint = tint / np.maximum(post.luma(tint)[..., None], 1e-3)
    lum = post.luma(out)[..., None]
    wgt = (0.55 * a * near_pts)[..., None].astype(np.float32)
    out = out * (1 - wgt) + np.clip(lum * tint, 0, 1) * wgt
    return np.clip(out, 0, 1), int(on.sum())


def seam_at(phi):
    lo, hi = SEAM_RANGE
    return lo + (hi - lo) * 0.5 * (1 - np.cos(2 * np.pi * phi))         # eased in and out


# output ------------------------------------------------------------------------------------
DITHER = np.random.default_rng(5).uniform(-0.5, 0.5, (CH, CW, 3)).astype(np.float32)  # same every frame


def to8(rgb):
    return np.clip(rgb * 255 + 0.5 + DITHER[:rgb.shape[0], :rgb.shape[1]], 0, 255).astype(np.uint8)


def master_writer(path, w, h):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                             "-r", str(FPS_OUT), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "10",
                             "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)


def encode_web(master, size, stem):
    w, h = size
    vf = f"scale={w}:{h}:flags=lanczos,format=yuv420p"
    mp4, webm = stem + ".mp4", stem + ".webm"
    log = stem + "-pass"
    common = ["-v", "error", "-y", "-i", master, "-an", "-vf", vf, "-r", str(FPS_OUT)]
    x264 = ["-c:v", "libx264", "-preset", "veryslow", "-profile:v", "high", "-b:v", f"{VIDEO_KBPS}k",
            "-maxrate", f"{int(VIDEO_KBPS * 1.6)}k", "-bufsize", f"{VIDEO_KBPS * 2}k", "-g", str(LOOP_OUT),
            "-passlogfile", log]
    subprocess.run(["ffmpeg"] + common + x264 + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(["ffmpeg"] + common + x264 + ["-pass", "2", "-movflags", "+faststart", mp4], check=True)
    vp9 = ["-c:v", "libvpx-vp9", "-b:v", f"{VIDEO_KBPS}k", "-deadline", "good", "-cpu-used", "1", "-row-mt", "1",
           "-g", str(LOOP_OUT), "-passlogfile", log]
    subprocess.run(["ffmpeg"] + common + vp9 + ["-pass", "1", "-f", "null", "/dev/null"], check=True)
    subprocess.run(["ffmpeg"] + common + vp9 + ["-pass", "2", webm], check=True)
    for f in os.listdir(os.path.dirname(stem)):
        if f.startswith(os.path.basename(log)):
            os.remove(os.path.join(os.path.dirname(stem), f))
    return {os.path.basename(mp4): os.path.getsize(mp4), os.path.basename(webm): os.path.getsize(webm)}


def poster(rgb, size, path, limit=200_000):
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    img = Image.fromarray(post.caption_chip(post.to8(small), scale=size[0] / 1600 * 1.1))
    for q in range(90, 40, -4):
        img.save(path, "WEBP", quality=q, method=6)
        if os.path.getsize(path) <= limit:
            return q, os.path.getsize(path)
    return q, os.path.getsize(path)


def strip_sheet(tiles, gap=8):
    """Six frames across one loop (every second), one row, review copy with the chip."""
    h, w = tiles.shape[1:3]
    sheet = np.full((h, len(tiles) * w + (len(tiles) - 1) * gap, 3), 0.06, np.float32)
    for i, t in enumerate(tiles):
        sheet[:, i * (w + gap):i * (w + gap) + w] = t
    img = Image.fromarray(post.caption_chip(post.to8(sheet), scale=0.55))
    path = os.path.join(CHECK, f"{NAME}-strip.jpg")
    img.save(path, quality=90)
    return path


def main():
    use_c4()
    if "--strip" in sys.argv:
        print(strip_sheet(np.load(os.path.join(MASTERS, "strip.npy"))))
        return
    test = "--test" in sys.argv
    t0 = time.time()
    data = prepare("--fresh" in sys.argv)
    st = Static(data)
    print(f"static ready, {len(st.x)} grid points, {time.time() - t0:.0f} s")
    frames = decode(VIDEO)
    hard, caps = lc.for_size(data["hard"], data["caps"], (frames.shape[2], frames.shape[1]))
    frames = np.stack([lc.apply(f, hard, caps, frames.shape[2] / lc.STILL_W) for f in frames])
    print(f"{len(frames)} frames decoded and cleaned, {time.time() - t0:.0f} s")
    # The clip holds its first frame twice (0 and 1 are the same still), and its last frame sits one
    # normal step before frame 1. So the loop runs 1..144 and wraps back to 1: every step, the join
    # included, is one ordinary frame of motion and nothing pauses.
    frames = np.concatenate([frames[1:LOOP_IN + 1], frames[1:2]])
    rt = Retimer(frames)
    ks = [0, 45, 90, 112] if test else range(LOOP_OUT)
    if test:
        os.makedirs("/tmp/c4/test", exist_ok=True)
    else:
        wide = master_writer(os.path.join(MASTERS, f"{NAME}-16x11-1920x1320.mp4"), CW, CROP[1] - CROP[0])
        full = master_writer(os.path.join(MASTERS, f"{NAME}-4x3-1920x1440.mp4"), CW, CH)
    strip, drawn, first = [], [], None
    for k in ks:
        phi = k / LOOP_OUT
        out, n = compose(to_canvas(rt.frame(k)), st, seam_at(phi), phi)
        drawn.append(n)
        if test:
            cv2.imwrite(f"/tmp/c4/test/k{k:03d}.png", cv2.cvtColor(to8(out[CROP[0]:CROP[1]]), cv2.COLOR_RGB2BGR))
            print(k, round(seam_at(phi), 3), n, f"{time.time() - t0:.0f} s")
            continue
        if k == 0:
            first = out.copy()
        if k % (LOOP_OUT // 6) == 0:
            strip.append(cv2.resize(out[CROP[0]:CROP[1]], (480, 330), interpolation=cv2.INTER_AREA))
        o8 = to8(out)
        wide.stdin.write(o8[CROP[0]:CROP[1]].tobytes())
        full.stdin.write(o8.tobytes())
        if k % 20 == 0:
            print(k, round(seam_at(phi), 3), n, f"{time.time() - t0:.0f} s", flush=True)
    if test:
        return
    for p in (wide, full):
        p.stdin.close()
        p.wait()
    sizes = {}
    os.makedirs(WEB, exist_ok=True)
    os.makedirs(CHECK, exist_ok=True)
    for key, (size, (r0, r1)) in WEB_SIZES.items():
        master = os.path.join(MASTERS, f"{NAME}-{key}-1920x{r1 - r0}.mp4")
        sizes.update(encode_web(master, size, os.path.join(WEB, f"{NAME}-{key}-{size[0]}x{size[1]}")))
        q, b = poster(first[r0:r1], size, os.path.join(CHECK, f"{NAME}-{key}-poster.webp"))
        sizes[f"{NAME}-{key}-poster.webp"] = b
    np.save(os.path.join(MASTERS, "strip.npy"), np.stack(strip))
    strip_sheet(np.stack(strip))
    notes = {
        "source": "pilot/kling/kling-c4-video.mp4 and kling-c4-closeup.png (paid Kling plan, commercial use)",
        "loop": {"frames": LOOP_OUT, "fps": FPS_OUT, "seconds": LOOP_OUT / FPS_OUT,
                 "source_frames": "1 to 144, wrapping to 1 (frame 0 repeats frame 1)", "retime": "24 to 30 fps by optical-flow in-betweens"},
        "seam": {"range_of_car_length": SEAM_RANGE, "easing": "cosine, out and back once per loop"},
        "shimmer": {"field_brightness": SHIMMER, "waves_per_loop": SHIMMER_WAVES},
        "points_grid": int(len(st.x)), "points_drawn_min_max": [int(min(drawn)), int(max(drawn))],
        "camera": "static (drift under 0.05 px), not stabilised", "audio": "none",
        "sizes_bytes": sizes, "render_seconds": round(time.time() - t0),
        "note": "Points and field are an illustration drawn from estimated depth, not a model output",
    }
    with open(os.path.join(WEB, f"{NAME}.json"), "w") as fh:
        json.dump(notes, fh, indent=2)
    print(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main()
