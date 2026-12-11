"""H-01 direction C, points first (MEDIA_PLAN §9.1): each system first appears only as its
points; the flow "reads" them and the solid surface forms; then the next. This preview is
the first system, the wing: points, then flow, then surface, and the flow carries the
points on downstream (where the next system would begin the same way).

    python shots/h01_hero/c_points.py              # 960x540, 15 fps, 60 frames
    python shots/h01_hero/c_points.py --frames 1,30,60
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import stage  # noqa: E402  (loads bpy before mathutils)
import systems
from mathutils import Vector
from kit import camera, loop, materials, studio
from stage import Points, ramp

OFFSET = Vector(systems.WING_CAMERA) - Vector(systems.WING_TARGET)


def path(t):
    """The approved look frame with a slow push."""
    target = Vector(systems.WING_TARGET)
    return target + OFFSET * (1.0 - 0.06 * ramp(t, 0.0, stage.SECONDS)), target


def front(values, at, soft):
    """0..1: 1 where a front at `at` has passed `values`, with a soft edge."""
    return loop.ease((at - values) / soft)


def build(scene):
    look = stage.LOOK
    studio.backdrop(scene, look, floor_z=systems.FLOOR_Z, centre=(4.5, -2.0), clear=10.0, fade=30.0, roughness=0.6)
    cam = camera.add(scene, systems.WING_CAMERA, systems.WING_TARGET, lens=60.0)
    stage.key_camera(scene, cam, path)

    line_mat, dot_mat = materials.glow_lines(look), materials.glow_lines(look, "Points")
    wing = systems.build_wing(scene, line_mat, dissolve=dict(axis="X", grain=0.25, edge=0.025, strength=2.5))
    systems.rig(scene, systems.WING_CAMERA, systems.WING_TARGET, 4.5, [wing.body])

    xs = np.array([v.co.x for v in wing.body.data.vertices])
    chord = (wing.grid[:, 0] - xs.min()) / np.ptp(xs)     # the surface's own 0..1 along x
    grid = Points(scene, "Wing points", wing.grid, dot_mat, 0.0022)
    drift = np.random.default_rng(6).uniform(0.6, 1.0, len(chord))
    flow_x = wing.lines.lines.pos[..., 0]
    free = systems.Stream(scene, materials.glow_lines(look, "Free stream"))
    studio.finish(scene, look, haze_start=7.0, haze_depth=26.0)

    def update(frame):
        t = stage.seconds(frame)
        formed = -0.1 + 1.2 * ramp(t, 1.7, 3.1)
        wing.reveal.default_value = formed                                   # the surface forms
        seen = front(chord, -0.15 + 1.4 * ramp(t, 0.0, 1.4), 0.15)           # points first
        under = front(chord, formed, 0.12)                                   # surface formed under a point
        carried = ramp(t, 2.6, 4.6) * drift                                  # then the flow takes it on
        moved = wing.grid + np.outer(carried * 3.0, (1.0, 0.0, 0.06))
        grid.show(scene, cam, 0.9 * seen * (1.0 - 0.55 * under) * (1.0 - carried), moved)
        read = front(flow_x, -4.0 + 13.0 * ramp(t, 0.8, 2.8), 1.2)           # the flow reads them
        wing.lines.show(scene, cam, t, mask=read)
        wing.vortex.show(scene, cam, t, gain=ramp(t, 2.3, 3.2))
        free.show(scene, cam, t, gain=0.8)
    return update


if __name__ == "__main__":
    stage.film("c-points", build, "Direction C preview (points first: the wing). "
               "Illustration: idealised potential flow on the wing; not CFD")
