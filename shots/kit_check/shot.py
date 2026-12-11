"""Kit check: quick previews of the other kit objects with distance-field flow lines, and a
test that the loop helpers close exactly. Not a deliverable.

    python shots/kit_check/shot.py                 # all objects, 960x540
    python shots/kit_check/shot.py --object car
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import bpy
import numpy as np

from kit import camera, flow, lights, loop, materials, render, studio
from kit.look import BRAND
from objects import blade_row, car, city


def check_loops():
    """Frame 1 and the frame after the last must be the same picture."""
    section = flow.Joukowski()
    p, speed, time = section.streamlines(-2.0 + 1j * np.linspace(-0.4, 0.4, 9), 200, 0.03)
    lines = flow.Lines(np.stack([p.real, 0 * p.real, p.imag], -1), speed, time)
    assert np.allclose(flow.glow(lines, 0.0), flow.glow(lines, 1.0)), "line pulses do not loop"
    assert math.isclose(loop.whole_pitches(36, 1.0, 2), 2 * 2 * math.pi / 36)
    assert np.allclose(loop.circle(0.0), loop.circle(1.0))
    assert loop.phase(1, 240) == loop.phase(241, 240)
    inside = np.abs(section._to_circle(section._from_flow(p)) - section.mu) < section.a
    assert not inside.any(), "a flow line crossed the airfoil surface"
    print("[check] loops close; no line crosses the section")


def scene_for(which, size):
    scene = studio.new_scene(BRAND, *size, samples=48, noise=0.05, frames=240)
    line_mat = materials.glow_lines(BRAND)
    if which == "blade_row":
        parent, body = blade_row.build("Row", material=materials.satin_metal())
        parent.rotation_euler = (loop.whole_pitches(36, 0.0), 0.0, 0.0)
        cam, target, floor, size_m = (-3.2, -4.6, 1.6), (0.1, 0.0, 0.15), -1.9, 3.2
        seeds = flow.seed_plane(260, -2.5, (-1.5, 1.5), (-1.5, 1.5), seed=2)
        ring = np.hypot(seeds[:, 1], seeds[:, 2])
        seeds = seeds[(ring > 1.02) & (ring < 1.43)]
        subjects, reach, length = [body, *parent.children], 0.12, 6.0
    elif which == "car":
        parent, body = car.build("Car", material=materials.graphite_paint(), wheel_material=materials.dark_rubber())
        cam, target, floor, size_m = (-3.6, -6.6, 2.3), (2.3, 0.0, 0.45), 0.0, 4.6
        seeds = flow.seed_plane(260, -2.2, (-1.05, 1.05), (0.12, 1.25), seed=2)
        subjects, reach, length = [body], 0.45, 10.0
    else:
        parent, body = city.build("City", material=materials.matte_model(), window_material=materials.warm_glow("Windows", 4.0))
        cam, target, floor, size_m = (-5.5, -9.5, 6.5), (4.0, 0.0, 0.4), -0.06, 8.0
        seeds = flow.seed_plane(320, -1.5, (-3.0, 3.0), (0.25, 2.6), seed=2)
        subjects, reach, length = [body], 0.3, 12.0
    bpy.context.view_layer.update()
    studio.backdrop(scene, BRAND, floor_z=floor, centre=target[:2], roughness=0.6)
    cam_obj = camera.add(scene, cam, target, lens=50.0)
    camera.animate(scene, cam_obj, camera.closed(cam, target, sway=0.02))
    scene.frame_set(1)
    lights.rig(scene, BRAND, cam, target, size=size_m, subjects=list(parent.children))
    lines = flow.body_lines(subjects, seeds, length=length, step=0.04, reach=reach, floor_z=floor)
    flow.build(scene, "Flow lines", lines, flow.glow(lines, 0.0, head=0.15), line_mat, radius=0.0025)
    studio.finish(scene, BRAND, haze_start=6.0, haze_depth=30.0)
    return scene


def main():
    opts = render.options(lambda p: p.add_argument("--object", default="all",
                                                   choices=["all", "blade_row", "car", "city"]))
    check_loops()
    size = (1920, 1080) if opts.final else (960, 540)
    for which in (["blade_row", "car", "city"] if opts.object == "all" else [opts.object]):
        scene = scene_for(which, size)
        render.still(scene, os.path.join(opts.out, "kit_check", f"kit-check-{which}-{size[0]}x{size[1]}.png"))


if __name__ == "__main__":
    main()
