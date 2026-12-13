"""A-01 Aerospace & Defence still: a generic twin-engine transport research model in a dark wind
tunnel, smoke streamlines from a rake computed from potential flow round the fuselage plus a
vortex-lattice wing (lines.py), tip vortices rolling up behind the winglets.

    python shots/a01_blender/still.py --preview    # 800x550, few samples
    python shots/a01_blender/still.py --final      # 1600x1100, Cycles 128 samples, OIDN
    add --recompute to solve the flow again instead of using renders/a01/lines.npz
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from kit import camera, color, render, studio  # noqa: E402
from kit import mesh as kmesh  # noqa: E402
from kit.lights import _area  # noqa: E402
from kit.look import BRAND, KEY, srgb  # noqa: E402
import lines as flowlines  # noqa: E402
import model  # noqa: E402
import shape  # noqa: E402
import smoke  # noqa: E402
import tunnel  # noqa: E402

SIZE = (1600, 1100)
PREVIEW = (800, 550)
SAMPLES = 128
NOISE = 0.01
OUT = os.path.join(ROOT, "pilot", "a01")

CAMERA = (-0.75, -2.45, 2.85)
TARGET = (1.66, -0.1, -0.15)
LENS = 33.0
KEY_LIGHT = dict(location=(1.3, -0.6, 3.35), target=(1.5, 0.0, 0.0), power=170.0, size=3.2, size_y=1.6)


def options():
    return render.options(lambda p: p.add_argument("--recompute", action="store_true"))


def place_model(m):
    """Build the model and pitch it nose-up by alpha about the top of the belly strut."""
    root, parts, support = model.build(m)
    rot = flowlines.rotation(m)
    piv = flowlines.pivot(m)
    root.rotation_euler = (0.0, math.radians(m.alpha_deg), 0.0)
    root.location = Vector(piv - rot @ piv)
    bpy.context.view_layer.update()
    return parts, support


def clear_of_model(sets, parts, support, margin):
    """Drop every smoke line that touches or passes through the model (or its strut)."""
    bvh = kmesh.tree(parts + [support])
    kept = {}
    for key, (L, r) in sets.items():
        ok = []
        for line, rad in zip(L, r):
            good = True
            for k in range(0, len(line) - 1):
                p = Vector(line[k])
                hit = bvh.find_nearest(p, float(rad[k]) + margin)
                if hit[0] is not None:
                    good = False
                    break
                d = Vector(line[k + 1]) - p
                if bvh.ray_cast(p, d.normalized(), d.length)[0] is not None:
                    good = False
                    break
            ok.append(good)
        ok = np.array(ok)
        kept[key] = ok
        print(f"[smoke] {key}: kept {ok.sum()} of {len(ok)}")
    return kept


def smoke_lines(scene, m, parts, support, data):
    x_end = shape.MODEL.fuselage.length + 0.6
    rake = data["rake"]
    dens, rad = smoke.profile(rake, flowlines.RAKE_X, x_end, start_dens=0.8, far_dens=0.34,
                              r0=0.0028, r1=0.0055)
    vort = np.concatenate([data["vortex"], data["tip"]])
    vd, vr = smoke.profile(vort, flowlines.RAKE_X, x_end, start_dens=0.8, far_dens=0.55,
                           r0=0.0017, r1=0.0024)
    nv = len(data["vortex"])
    t = np.linspace(0, 1, vort.shape[1])[None]
    vd[:nv] *= np.clip(t / 0.06, 0, 1)                     # the bundles fade in behind the winglet
    # lines close to the lens would swamp the frame: keep their width and density in check
    cam = np.array(CAMERA)
    for L, r, d in ((rake, rad, dens), (vort, vr, vd)):
        dist = np.linalg.norm(L - cam, axis=-1)
        near = np.clip(dist / 3.6, 0.35, 1.0)
        r *= near ** 0.8
        d *= near ** 0.6
    # smoke is never perfectly even: a little variation from line to line and along each line
    rng = np.random.default_rng(11)
    for L, d in ((rake, dens), (vort, vd)):
        s = np.linspace(0.0, 1.0, L.shape[1])[None]
        d *= rng.uniform(0.78, 1.08, (len(L), 1))
        d *= 1.0 + 0.12 * np.sin(2 * np.pi * (rng.uniform(1.5, 3.5, (len(L), 1)) * s + rng.uniform(0, 1, (len(L), 1))))
    # leave a little room round each tip vortex so its twisting bundle reads against the rake
    for side in ("wake_left", "wake_right"):
        path = data[side]
        d = np.min(np.linalg.norm(rake[:, :, None, :] - path[None, None, ::2, :], axis=-1), axis=(1, 2))
        dens[d < 0.09] *= 0.0
    keep = clear_of_model({"rake": (rake, rad * 1.6), "vortex": (vort, vr * 1.6)}, parts, support, 0.004)
    core = smoke.material("Smoke", glow=0.24, lit=0.7)
    halo = smoke.material("Smoke halo", glow=0.25, lit=0.5)
    vmat = smoke.material("Vortex smoke", glow=0.7, lit=0.9)
    k = keep["rake"]
    for obj in (smoke.tubes(scene, "Smoke", rake[k], dens[k], rad[k], core),
                smoke.tubes(scene, "Smoke halo", rake[k], 0.14 * dens[k] / 0.8, rad[k] * 4.0, halo)):
        obj.visible_diffuse = False
    k = keep["vortex"]
    for obj in (smoke.tubes(scene, "Vortex smoke", vort[k], vd[k], vr[k], vmat),
                smoke.tubes(scene, "Vortex halo", vort[k], 0.10 * vd[k], vr[k] * 2.6, halo)):
        obj.visible_diffuse = False


def build(preview, recompute=False):
    look = BRAND
    size = PREVIEW if preview else SIZE
    scene = studio.new_scene(look, *size, samples=24 if preview else SAMPLES, noise=0.08 if preview else NOISE)
    scene.cycles.transparent_max_bounces = 96
    scene.cycles_curves.shape = "THICK"
    world = bpy.data.worlds.new("Tunnel air")
    scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*color.exact(scene, look.backdrop), 1.0)
    bg.inputs["Strength"].default_value = 0.0
    m = shape.MODEL
    tunnel.build(scene, m.floor_z, x0=-7.0, x1=18.0, half=4.6, ceiling=3.6, strut_x=m.strut_x, light_power=22.0)
    rake_mat = model.plain("Rake", "#15181E", 0.4, metallic=0.8)
    tunnel.rake(flowlines.RAKE_X - 0.01, 2.25, flowlines.RAKE_Z[0], flowlines.RAKE_Z[1], m.floor_z, rake_mat)
    parts, support = place_model(m)
    camera.add(scene, CAMERA, TARGET, lens=LENS)
    k = KEY_LIGHT
    _area(scene, "Key", k["location"], k["target"], k["power"], srgb(KEY), k["size"], size_y=k["size_y"], spread=110.0)
    data = flowlines.load(recompute)
    smoke_lines(scene, m, parts, support, data)
    studio.finish(scene, look, haze_start=3.0, haze_depth=16.0, edge_start=0.72)
    return scene, data


def out_path(preview):
    size = PREVIEW if preview else SIZE
    return os.path.join(OUT, "preview" if preview else "masters", f"home-a01-aerospace-{size[0]}x{size[1]}.png")


def main():
    opts = options()
    preview = not opts.final
    scene, data = build(preview, opts.recompute)
    render.still(scene, out_path(preview),
                 {"shot": "A-01 Aerospace & Defence still", "caption": "Illustration",
                  "flow": "potential flow round the fuselage (slender-body sources and doublets) plus a "
                          "vortex-ring lattice wing with a relaxed free wake, alpha 4 deg; streamlines "
                          "traced with RK4 from an upstream rake",
                  "flow_solve_seconds": round(float(data["solve_seconds"]), 1),
                  "flow_trace_seconds": round(float(data["trace_seconds"]), 1)})


if __name__ == "__main__":
    main()
