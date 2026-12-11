"""Cameras and their paths (MEDIA_PLAN §4): slow track, push or orbit at constant speed
with soft ease; closed paths for loops; never a shake or a hard stop."""
import math

import bpy
import numpy as np
from mathutils import Vector

from . import loop


def add(scene, location, target, lens=50.0, fstop=None, name="Camera"):
    """A camera at `location` looking at `target`. Depth of field only when `fstop` is given."""
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.sensor_width = 36.0
    data.clip_start, data.clip_end = 0.05, 1000.0
    cam = bpy.data.objects.new(name, data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    aim(cam, location, target)
    if fstop:
        data.dof.use_dof = True
        data.dof.aperture_fstop = fstop
        data.dof.focus_distance = (Vector(target) - Vector(location)).length
    return cam


def aim(cam, location, target):
    cam.location = location
    cam.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def motion_blur(scene, shutter=0.5):
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = shutter


def animate(scene, cam, path, frames=None):
    """Key the camera on every frame from `path(phase) -> (location, target)`."""
    frames = frames or scene.frame_end
    previous = None
    for frame in range(1, frames + 1):
        location, target = path(loop.phase(frame, frames))
        aim(cam, location, target)
        if previous is not None:
            cam.rotation_euler.make_compatible(previous)
        previous = cam.rotation_euler.copy()
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)


def track(start, end, target_start, target_end, eased=True):
    """Straight move from `start` to `end` (not a loop on its own)."""
    a, b, ta, tb = map(Vector, (start, end, target_start, target_end))

    def path(ph):
        t = float(loop.ease(ph)) if eased else ph
        return a.lerp(b, t), ta.lerp(tb, t)
    return path


def push(start, target, amount=0.2, eased=True):
    """Move towards the target by `amount` of the distance."""
    a, t = Vector(start), Vector(target)
    return track(a, a.lerp(t, amount), t, t, eased)


def orbit(centre, radius, height, start_deg=0.0, sweep_deg=360.0):
    """Orbit round `centre`; a 360 degree sweep is a seamless loop."""
    c = Vector(centre)

    def path(ph):
        a = math.radians(start_deg + sweep_deg * ph)
        return c + Vector((radius * math.cos(a), radius * math.sin(a), height)), c
    return path


def closed(location, target, sway=0.05):
    """A small closed path round `location` (a few % of the frame): the loop camera."""
    home, t = Vector(location), Vector(target)
    fwd = (t - home).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)
    reach = (t - home).length * sway

    def path(ph):
        x, y = loop.circle(ph, reach)
        return home + right * x + up * (0.5 * y), t
    return path


def frame_coords(scene, cam, positions):
    """Where world positions land in the frame: u from left, v from bottom (0..1), and their
    depth in front of the camera."""
    m = np.array(cam.matrix_world.inverted())
    p = np.asarray(positions, dtype=float)
    local = p @ m[:3, :3].T + m[:3, 3]
    depth = np.maximum(-local[..., 2], 1e-6)
    scale = cam.data.lens / cam.data.sensor_width
    aspect = scene.render.resolution_x / scene.render.resolution_y
    u = 0.5 + local[..., 0] / depth * scale
    v = 0.5 + local[..., 1] / depth * scale * aspect
    return u, v, depth


def quiet(scene, cam, positions, area=(0.0, 0.45, 0.0, 0.5), level=0.1, soft=0.1):
    """Brightness factor that keeps a frame area calm (where text sits): `level` inside
    `area` = (u0, u1, v0, v1), 1 outside, with a soft edge."""
    u, v, _ = frame_coords(scene, cam, positions)
    u0, u1, v0, v1 = area

    def inside(x, a, b):
        lo = 1.0 if a <= 0.0 else np.clip((x - a) / soft + 0.5, 0.0, 1.0)
        hi = 1.0 if b >= 1.0 else np.clip((b - x) / soft + 0.5, 0.0, 1.0)
        return lo * hi
    calm = inside(u, u0, u1) * inside(v, v0, v1)
    calm = calm * calm * (3.0 - 2.0 * calm)
    return 1.0 - (1.0 - level) * calm
