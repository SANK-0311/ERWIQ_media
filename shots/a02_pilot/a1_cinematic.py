"""A1, Route A cinematic: the concept car on a plinth in a dark wind tunnel, front three-quarter,
thin white smoke lines over the roof and down the rear, haze, one soft key light.

    python shots/a02_pilot/a1_cinematic.py --preview   # 800x550, few samples
    python shots/a02_pilot/a1_cinematic.py --final     # 1600x1100, Cycles 128 samples, OIDN
"""
import math

import common
import bpy
import numpy as np

from kit import camera, color, flow, materials, render, studio
from kit.lights import _area
from kit.look import BRAND, KEY, srgb
from kit import mesh as kmesh

CAMERA = (-2.9, -5.9, 1.25)
TARGET = (2.55, 0.15, 0.62)
LENS = 38.0
TUNNEL = dict(x0=-14.0, x1=34.0, half_width=6.5, height=5.6, rib_every=2.6)


def tunnel(scene):
    """Dark tunnel: floor, walls and ceiling, with faint ribs and a smoke rake ahead of the car."""
    t = TUNNEL
    shell = materials._principled("Tunnel", Base_Color=srgb("#0B0E14"), Roughness=0.8)
    floor = materials._principled("Tunnel floor", Base_Color=srgb("#0A0C11"), Roughness=0.32)
    rib = materials._principled("Ribs", Base_Color=srgb("#1A1F28"), Metallic=0.7, Roughness=0.45)
    w, h = t["half_width"], t["height"]
    v, f = [], []
    for quad in (((t["x0"], -w, 0), (t["x1"], -w, 0), (t["x1"], -w, h), (t["x0"], -w, h)),
                 ((t["x0"], w, 0), (t["x0"], w, h), (t["x1"], w, h), (t["x1"], w, 0)),
                 ((t["x0"], -w, h), (t["x1"], -w, h), (t["x1"], w, h), (t["x0"], w, h)),
                 ((t["x1"], -w, 0), (t["x1"], w, 0), (t["x1"], w, h), (t["x1"], -w, h))):
        f.append(tuple(range(len(v), len(v) + 4)))
        v += list(quad)
    kmesh.make("Tunnel walls", v, f, shell, smooth=False)
    kmesh.make("Tunnel floor", [(t["x0"], -w, 0), (t["x1"], -w, 0), (t["x1"], w, 0), (t["x0"], w, 0)],
               [(0, 1, 2, 3)], floor, smooth=False)
    rv, rf = [], []
    x = t["x0"] + 1.0
    while x < t["x1"]:
        for box in ((x, x + 0.14, -w, -w + 0.22, 0.0, h), (x, x + 0.14, w - 0.22, w, 0.0, h),
                    (x, x + 0.14, -w, w, h - 0.25, h)):
            bv, bf = kmesh.box(*box, base=len(rv))
            rv += bv
            rf += bf
        x += t["rib_every"]
    kmesh.make("Ribs", rv, rf, rib, smooth=False)
    # the smoke rake: a slim bar on two stems, where the smoke lines start
    bv, bf = kmesh.box(-2.32, -2.26, -0.6, 0.6, 0.86, 0.9)
    sv, sf = kmesh.box(-2.31, -2.27, -0.62, -0.58, 0.0, 0.9, base=8)
    tv, tf = kmesh.box(-2.31, -2.27, 0.58, 0.62, 0.0, 0.9, base=16)
    kmesh.make("Smoke rake", bv + sv + tv, bf + sf + tf, materials.trim_black(), smooth=False)


def plinth(scene, centre):
    """A low turntable under the car."""
    ring, r, top = 96, 3.15, 0.06
    verts = [(centre[0] + r * math.cos(2 * math.pi * i / ring), centre[1] + r * math.sin(2 * math.pi * i / ring), z)
             for z in (0.0, top) for i in range(ring)]
    faces = kmesh.grid_faces(2, ring) + [tuple(range(ring))[::-1], tuple(range(ring, 2 * ring))]
    mat = materials._principled("Plinth", Base_Color=srgb("#14171D"), Metallic=0.5, Roughness=0.3)
    return kmesh.make("Plinth", verts, faces, mat, smooth=False), top


def smoke(scene, parts, look, lift):
    """Thin white smoke lines from the rake, over the roof and down the rear; past the car they
    spread a little, like smoke does."""
    lines = common.surface_lines(parts, 9, 0.36, (0.58 + lift, 0.74 + lift), x_seed=-2.2, length=14.0,
                                 reach=0.3, seed=5, cling=0.9)
    x = lines.pos[..., 0]
    behind = np.clip((x - (common.CAR_LENGTH + 0.2)) / 6.0, 0.0, 1.0)
    rng = np.random.default_rng(9)
    phase = rng.uniform(0, 2 * math.pi, (lines.pos.shape[0], 1, 2))
    wobble = np.stack([np.sin(1.3 * x + phase[..., 0]), np.sin(0.9 * x + phase[..., 1])], -1)
    lines.pos[..., 1] += 0.18 * behind * wobble[..., 0]
    lines.pos[..., 2] += 0.12 * behind * wobble[..., 1] - 0.15 * behind ** 1.5
    n = lines.pos.shape[1]
    t = np.linspace(0, 1, n)[None, :]
    fade = np.clip(t / 0.02, 0, 1) * np.clip((1 - t) / 0.35, 0, 1) ** 1.5
    core = np.clip((0.55 - 0.25 * behind) * fade, 0, 1)
    mat = materials.glow_lines(look, "Smoke")
    flow.build(scene, "Smoke", lines, core, mat, radius=0.0028)
    halo = materials.glow_lines(look, "Smoke halo", reflect=0.05)
    flow.build(scene, "Smoke halo", lines, np.clip(0.12 * fade * (1 + 0.8 * behind), 0, 1), halo,
               radius=0.011 + 0.0)
    return lines


def build(preview):
    look = BRAND
    scene = common.scene_for(look, preview)
    world = bpy.data.worlds.new("Tunnel air")
    scene.world = world
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (*color.exact(scene, look.backdrop), 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    tunnel(scene)
    centre = (0.5 * common.CAR_LENGTH, 0.0)
    disc, lift = plinth(scene, centre)
    parent, body, parts = common.car()
    parent.location.z = lift
    bpy.context.view_layer.update()
    camera.add(scene, CAMERA, TARGET, lens=LENS)
    # one soft key from the upper left, cool (MEDIA_PLAN §4)
    _area(scene, "Key", (1.6, -2.2, 4.4), (2.5, 0.2, 0.5), 1500.0, srgb(KEY), 5.5, size_y=1.3, spread=120.0)
    smoke(scene, parts, look, lift)
    studio.finish(scene, look, haze_start=5.0, haze_depth=24.0, edge_start=0.7)
    return scene


def main():
    opts = common.options()
    scene = build(not opts.final)
    render.still(scene, common.out_path("a1-cinematic", not opts.final),
                 {"shot": "A-02 pilot A1, Route A cinematic", "caption": "Illustration",
                  "note": "Smoke lines are a distance-field effect, not a flow solution"})


if __name__ == "__main__":
    main()
