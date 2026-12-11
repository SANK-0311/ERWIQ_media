"""H-01 direction B, one stage (MEDIA_PLAN §9.1): the camera slowly orbits one plinth; the
flow stays while the object changes. This preview: the wing dissolves into its points, the
points fly to their places on a blade row, and the row forms in the same stream.

    python shots/h01_hero/b_stage.py              # 960x540, 15 fps, 60 frames
    python shots/h01_hero/b_stage.py --frames 1,30,60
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

CENTRE = Vector((1.5, -2.1, 0.1))         # the middle of the wing; the row takes its place
ROW = CENTRE + Vector((0.0, 0.0, 0.5))
AIM_WING = CENTRE + Vector((0.2, 0.1, -0.35))   # aimed low, so the subject sits high, clear of the quiet area
AIM_ROW = ROW + Vector((-0.5, 0.6, -0.7))       # the row ends upper right
RADIUS, HEIGHT = (7.8, 8.8), 4.3                # the approved look frame, easing back a little
START, SWEEP = -109.0, -22.0                    # degrees: swings towards the front of the row
MORPH = 8000                                    # points that carry the shape across


def path(t):
    u = t / stage.SECONDS
    a = math.radians(START + SWEEP * u)
    k = ramp(t, 0.5, stage.SECONDS)
    aim = AIM_WING.lerp(AIM_ROW, k)
    r = RADIUS[0] + (RADIUS[1] - RADIUS[0]) * k
    return aim + Vector((r * math.cos(a), r * math.sin(a), HEIGHT)), aim


def pairs(a, b, seed=3):
    """Match two point sets so neighbours stay neighbours on the way: sort both by place
    across the stream, then by height."""
    def order(p):
        return np.lexsort((p[:, 2], np.round((p[:, 1] - p[:, 1].min()) / 0.12)))
    rng = np.random.default_rng(seed)
    return a[order(a)], b[order(b)], rng.uniform(0.0, 0.35, len(a))


def build(scene):
    look = stage.LOOK
    studio.backdrop(scene, look, floor_z=systems.FLOOR_Z, centre=CENTRE[:2], roughness=0.6)
    systems.plinth(scene, CENTRE)
    cam = camera.add(scene, *path(0.0), lens=60.0)
    stage.key_camera(scene, cam, path)

    line_mat = materials.glow_lines(look)
    wing = systems.build_wing(scene, line_mat, dissolve=dict(axis="X"))
    row = systems.build_row(scene, line_mat, ROW, scale=0.8, lead=5.0, tail=5.0, count=220,
                            dissolve=dict(axis="Z", grain=0.5, edge=0.02, strength=2.0))
    systems.rig(scene, path(0.0)[0], AIM_WING, 4.5, [wing.body])
    systems.rig(scene, path(stage.SECONDS)[0], ROW, 2.4, row.parts)

    a, _ = points.sample(wing.body, MORPH, seed=1)
    b = np.concatenate([points.sample(row.parts[0], int(MORPH * 0.8), seed=2)[0],
                        points.sample(row.parts[1], MORPH - int(MORPH * 0.8), seed=3)[0]])
    a, b, delay = pairs(a, b)
    lead = (a[:, 0] - a[:, 0].min()) / np.ptp(a[:, 0])          # leading edge leaves first
    cloud = Points(scene, "Morph points", a, materials.glow_lines(look, "Points"), 0.0018)
    free = systems.Stream(scene, materials.glow_lines(look, "Free stream"))
    studio.finish(scene, look, haze_start=7.0, haze_depth=26.0)

    def update(frame):
        t = stage.seconds(frame)
        systems.turn_row(row, t)
        scene.view_layers[0].update()
        wing.reveal.default_value = 1.1 - 1.2 * ramp(t, 0.6, 1.7)          # the wing dissolves along the chord
        for reveal in row.reveals:
            reveal.default_value = -0.1 + 1.2 * ramp(t, 2.3, 3.5)          # the row forms
        go = np.clip((t - 1.0 - 0.6 * lead - delay) / 1.4, 0.0, 1.0)
        go = go * go * (3.0 - 2.0 * go)
        lift = np.sin(math.pi * go)[:, None] * np.array([0.0, 0.0, 0.35])
        here = a + (b - a) * go[:, None] + lift
        shine = ramp(t, 0.6, 1.1) * (1.0 - ramp(t, 2.9, 3.7))
        cloud.show(scene, cam, 0.55 * shine * (0.6 + 0.4 * np.sin(math.pi * go)), here)
        free.show(scene, cam, t)
        wing.lines.show(scene, cam, t, gain=1.0 - 0.6 * ramp(t, 1.0, 2.0) - 0.4 * ramp(t, 2.6, 3.4))   # the flow stays
        wing.vortex.show(scene, cam, t, gain=1.0 - ramp(t, 1.0, 2.4))
        row.lines.show(scene, cam, t, gain=ramp(t, 2.0, 3.3))
    return update


if __name__ == "__main__":
    stage.film("b-stage", build, "Direction B preview (one stage: wing to blade row). Illustration: idealised "
               "potential flow on the wing, a distance-field effect on the blade row; not CFD")
