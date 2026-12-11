"""Cameras and their paths (MEDIA_PLAN §4): slow track, push or orbit at constant speed
with soft ease; closed paths for loops; never a shake or a hard stop."""
import math

import bpy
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
