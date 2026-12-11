"""What the three H-01 direction previews share (MEDIA_PLAN §9.1): the preview format,
the quiet area, a little timing maths and the run that renders and encodes a direction."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import bpy
import numpy as np

from kit import camera, flow, loop, points, render, sequence, studio
from kit.look import BRAND

FPS = 15                       # previews; the final film is 30 fps (§4)
SECONDS = 4.0
FRAMES = int(FPS * SECONDS)
SIZE = (960, 540)
SAMPLES, NOISE = 32, 0.05      # low samples, OpenImageDenoise
LOOP = 16.0                    # the final film's period: pulses and turns run at its speed
QUIET = (0.0, 0.45, 0.0, 0.5)  # lower-left 45 % stays calm for the headline
LOOK = BRAND


def new_scene():
    scene = studio.new_scene(LOOK, *SIZE, samples=SAMPLES, noise=NOISE, fps=FPS, frames=FRAMES)
    camera.motion_blur(scene)
    return scene


def seconds(frame):
    return (frame - 1) / FPS


def ramp(t, start, end):
    """0 before `start`, 1 after `end`, eased between."""
    return float(loop.ease((t - start) / max(end - start, 1e-6)))


def key_camera(scene, cam, path):
    """Key the camera on every frame from `path(t) -> (location, target)`, t in seconds."""
    previous = None
    for frame in range(1, FRAMES + 1):
        location, target = path(seconds(frame))
        camera.aim(cam, location, target)
        if previous is not None:
            cam.rotation_euler.make_compatible(previous)
        previous = cam.rotation_euler.copy()
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)


def _world(obj, local):
    m = np.array(obj.matrix_world)
    return local @ m[:3, :3].T + m[:3, 3]


class Lines:
    """Flow lines whose glow is set again on every frame, dimmed in the quiet area."""

    def __init__(self, scene, name, lines, material, radius, base=1.0, width=None, **glow):
        self.lines, self.base, self.width, self.radius, self.glow = lines, base, width, radius, glow
        self.local = lines.pos.reshape(-1, 3)
        self.obj = flow.build(scene, name, lines, np.zeros(lines.pos.shape[:2]), material, radius, width)

    def show(self, scene, cam, t, gain=1.0, mask=1.0):
        calm = camera.quiet(scene, cam, _world(self.obj, self.local), QUIET).reshape(self.lines.pos.shape[:2])
        value = flow.glow(self.lines, t / LOOP, **self.glow) * self.base * calm * gain * mask
        flow.refresh(self.obj, np.clip(value, 0.0, 1.0), self.radius, self.width)


class Points:
    """Dots whose glow (and place) is set again on every frame, dimmed in the quiet area."""

    def __init__(self, scene, name, positions, material, radius):
        self.pos = np.asarray(positions, dtype=float)
        self.obj = points.build(scene, name, self.pos, np.zeros(len(self.pos)), material, radius)

    def show(self, scene, cam, glow, positions=None):
        if positions is not None:
            self.pos = np.asarray(positions, dtype=float)
        calm = camera.quiet(scene, cam, _world(self.obj, self.pos), QUIET)
        value = np.clip(np.broadcast_to(glow, calm.shape) * calm, 0.0, 1.0)
        points.refresh(self.obj, value, self.pos if positions is not None else None)


def film(slug, build, note):
    """Build a direction, render its frames, encode the MP4 and write its record.
    `build(scene)` returns `update(frame)`."""
    opts = render.options(lambda p: p.add_argument("--frames", help="only these frames, e.g. 1,30,60"))
    scene = new_scene()
    update = build(scene)
    name = f"home-h01-{slug}-{SIZE[0]}x{SIZE[1]}"
    folder = os.path.join(opts.out, "h01_hero", slug)
    only = [int(f) for f in opts.frames.split(",")] if opts.frames else None
    times = sequence.frames(scene, folder, update, only)
    if only:
        return
    path = sequence.encode(folder, os.path.join(opts.out, "h01_hero", name + ".mp4"), FPS)
    data = sequence.record(scene, path or os.path.join(folder, name), times, {"direction": slug, "note": note})
    print(f"[film] {name}: {data['render_seconds_total']} s for {data['frames']} frames")
