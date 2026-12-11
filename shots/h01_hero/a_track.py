"""H-01 direction A, continuous track (MEDIA_PLAN §9.1): one long move along the set. This
preview is its first 4 s: the wing (points, then flow), and the track on to the blade row
along the tip vortex.

    python shots/h01_hero/a_track.py              # 960x540, 15 fps, 60 frames
    python shots/h01_hero/a_track.py --frames 1,30,60
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import stage  # noqa: E402  (loads bpy before mathutils)
import systems
from mathutils import Vector
from kit import camera, materials, points, studio
from stage import Points, ramp

ROW_CENTRE = (11.0, -2.0, 0.7)
END_TARGET = Vector(ROW_CENTRE) + Vector((-1.2, 0.3, -0.5))   # the row ends upper right
PULL = 1.45                                                     # and the camera eases back a little
DIP = 2.6                     # the aim dips mid-move, so the wing leaves high, clear of the quiet area
OFFSET = Vector(systems.WING_CAMERA) - Vector(systems.WING_TARGET)


def travelled(t, settle=1.4, steps=400):
    """0..1 of the track at time t: the camera eases into a constant speed (no hard start)."""
    ts = np.linspace(0.0, stage.SECONDS, steps)
    speed = np.array([ramp(x, 0.0, settle) for x in ts])
    dist = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(ts))])
    return float(np.interp(t, ts, dist / dist[-1]))


def path(t):
    """A slow start on the wing that grows into a steady track right, along the stream."""
    go = travelled(t)
    base = Vector(systems.WING_TARGET).lerp(END_TARGET, go)
    target = base - Vector((0.0, 0.0, DIP * math.sin(math.pi * go)))
    return base + OFFSET * (1.0 + (PULL - 1.0) * go), target


def build(scene):
    look = stage.LOOK
    studio.backdrop(scene, look, floor_z=systems.FLOOR_Z, centre=(8.0, -2.0), clear=14.0, fade=34.0, roughness=0.6)
    cam = camera.add(scene, systems.WING_CAMERA, systems.WING_TARGET, lens=60.0)
    stage.key_camera(scene, cam, path)

    line_mat = materials.glow_lines(look)
    wing = systems.build_wing(scene, line_mat, length=7.5, vortex_length=7.0)
    row = systems.build_row(scene, line_mat, ROW_CENTRE, scale=0.75, lead=4.8, tail=4.0)
    systems.rig(scene, systems.WING_CAMERA, systems.WING_TARGET, 4.5, [wing.body])
    end_cam, _ = path(stage.SECONDS)
    systems.rig(scene, end_cam, ROW_CENTRE, 2.2, row.parts)

    grid = Points(scene, "Wing points", wing.grid, materials.glow_lines(look, "Points"), 0.003)
    free = systems.Stream(scene, materials.glow_lines(look, "Free stream"))
    studio.finish(scene, look, haze_start=7.0, haze_depth=26.0)

    def update(frame):
        t = stage.seconds(frame)
        systems.turn_row(row, t)
        scene.view_layers[0].update()
        free.show(scene, cam, t, gain=1.0 - 0.6 * ramp(t, 0.6, 1.6))
        sweep = points.reveal(wing.grid, min(t / 2.2, 1.0), axis=0, soft=0.3, hold=0.25)
        grid.show(scene, cam, 1.0 * sweep * (1.0 - ramp(t, 1.8, 2.4)))
        wing.lines.show(scene, cam, t, gain=ramp(t, 0.5, 1.6))
        wing.vortex.show(scene, cam, t, gain=ramp(t, 1.0, 2.0))
        row.lines.show(scene, cam, t, gain=ramp(t, 2.0, 3.2))
    return update


if __name__ == "__main__":
    stage.film("a-track", build, "Direction A preview (first 4 s of the continuous track). Illustration: "
               "idealised potential flow on the wing, a distance-field effect on the blade row; not CFD")
