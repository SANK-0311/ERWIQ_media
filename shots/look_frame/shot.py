"""The look frame (gate G-M0): the wing in the studio with flow lines, one still per look.

    python shots/look_frame/shot.py --preview            # 960x540, quick
    python shots/look_frame/shot.py --final --look brand # 1920x1080 Cycles still
    blender -b -P shots/look_frame/shot.py -- --final
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from kit import camera, flow, lights, materials, points, render, studio
from kit.look import LOOKS
from objects import wing

CAMERA = (-0.8, -9.4, 4.1)
TARGET = (1.7, -2.0, -0.2)
FLOOR_Z = -1.7
LINES = 250             # 35 % fewer than the first look frame (G-M0)
QUIET = (0.0, 0.45, 0.0, 0.5)   # lower-left area kept calm for the headline


def build(look, preview):
    scene = studio.new_scene(look, *((960, 540) if preview else (1920, 1080)),
                             samples=48 if preview else 384, noise=0.05 if preview else 0.012)
    studio.backdrop(scene, look, floor_z=FLOOR_Z, centre=(2.0, -2.0), roughness=0.6)
    cam = camera.add(scene, CAMERA, TARGET, lens=60.0)

    plan = wing.Planform(side=-1.0)
    section = flow.Joukowski(thickness=0.11, camber=0.035, alpha_deg=4.0)
    body = wing.build("Wing", plan, section, materials.satin_metal())
    lights.rig(scene, look, CAMERA, TARGET, size=4.5, subjects=[body])

    line_mat = materials.glow_lines(look)
    stream = flow.wing_lines(plan, section, count=int(LINES * 1.3), lead=2.6, length=9.5, spread=0.32,
                             span=(0.05, None), beyond_tip=0.4, seed=4)
    stream = flow.subset(stream, flow.clear_of([body], stream))        # over and under, never through
    stream = flow.subset(stream, slice(0, LINES))
    near = flow.emphasis([body], stream)                               # far lines dim, upper surface bright
    calm = camera.quiet(scene, cam, stream.pos, QUIET)
    glow = np.clip(flow.glow(stream, ph=0.0) * near * calm, 0.0, 1.0)
    width = np.clip(0.45 + 0.55 * np.minimum(near, 1.0), 0.0, 1.0)
    flow.build(scene, "Flow lines", stream, glow, line_mat,
               radius=0.0026 if look.lines_dark else 0.0016, width=width)
    vortex = flow.vortex_lines(plan.tip(), count=26, length=6.5, side=-plan.side)
    flow.build(scene, "Tip vortex", vortex, flow.glow(vortex, ph=0.0, base=0.6, head=0.04, tail=0.7, gain=1.0),
               line_mat, radius=0.0014)

    # a patch of the points a model reads, fading out as the lines take over
    pos, _ = points.drape(body, 0.045)
    along = -pos[:, 1] / plan.semi_span
    fade = np.clip((along - 0.12) / 0.2, 0.0, 1.0) * np.clip((0.8 - along) / 0.35, 0.0, 1.0)
    points.build(scene, "Points", pos, 0.8 * fade, materials.glow_lines(look, "Points"),
                 radius=0.003 if look.lines_dark else 0.0022)

    studio.finish(scene, look, haze_start=7.0, haze_depth=26.0)
    return scene, int(stream.pos.shape[0])


def main():
    opts = render.options(lambda p: p.add_argument("--look", default="all", choices=["all", *LOOKS]))
    preview = not opts.final
    for name in (LOOKS if opts.look == "all" else [opts.look]):
        scene, count = build(LOOKS[name], preview)
        size = "960x540" if preview else "1920x1080"
        render.still(scene, os.path.join(opts.out, "look_frame", f"look-frame-{name}-{size}.png"),
                     {"look": name, "flow_lines": count, "note": "Illustration: idealised potential flow, not CFD"})


if __name__ == "__main__":
    main()
