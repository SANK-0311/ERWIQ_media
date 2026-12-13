"""A-01 Aerospace & Defence still: a generic twin-engine transport research model in a dark wind
tunnel, smoke streamlines computed from potential flow round the fuselage plus a vortex-lattice
wing (lines.py): a sparse far-field rake, lines seeded close to the body, and a tight ring at
each tip rolling up into the tip vortex. Smoke stays clear of the nose and cockpit.

    python shots/a01_blender/still.py --preview    # 800x550, few samples
    python shots/a01_blender/still.py --final      # 1600x1100, Cycles 128 samples, OIDN
    add --closeups to also render the nose and wingtip close-ups (same camera, 2x, in a window)
    add --recompute to solve the flow again instead of using renders/a01/lines.npz
"""
import dataclasses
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
RIM_LIGHT = dict(location=(4.6, 2.9, 0.25), target=(1.5, 0.0, 0.0), power=55.0, size=1.2, size_y=0.6)
KEY_LIGHT = dict(location=(1.3, -0.6, 3.35), target=(1.5, 0.0, 0.0), power=170.0, size=3.2, size_y=1.6)


def options():
    def extra(p):
        p.add_argument("--recompute", action="store_true", help="solve the flow again")
        p.add_argument("--closeups", action="store_true", help="also render the nose and wingtip close-ups")
    return render.options(extra)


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


def in_front_of_model(sets, parts):
    """For each point of each line, the share of smoke to keep where it sits between the camera
    and the model: none over the nose and cockpit, about half elsewhere, so the model stays the
    hero and the smoke is only partly in front of it."""
    bvh = kmesh.tree(parts)
    cam = Vector(CAMERA)
    out = []
    for L in sets:
        keep = np.ones(L.shape[:2])
        for i, line in enumerate(L):
            for k, p in enumerate(line):
                p = Vector(p)
                hit = bvh.ray_cast(p, (p - cam).normalized(), 6.0)[0]
                if hit is not None:
                    keep[i, k] = 0.0 if hit.x < 0.85 else 0.5
        # soften the edges of each cut along the line
        kern = np.hanning(15)
        kern /= kern.sum()
        keep = np.array([np.convolve(np.pad(row, 7, mode="edge"), kern, mode="valid") for row in keep])
        out.append(keep)
    return out


def layered(scene, name, lines, dens, radius, layers):
    """One smoke tube as nested soft layers: (suffix, radius scale, density scale, material)."""
    for suffix, rs, ds, mat in layers:
        obj = smoke.tubes(scene, f"{name} {suffix}", lines, np.clip(dens * ds, 0, 1), radius * rs, mat)
        obj.visible_diffuse = False


def smoke_lines(scene, m, parts, support, data):
    x_end = shape.MODEL.fuselage.length + 0.6
    smoke_l = np.concatenate([data["rake"], data["body"]])
    dens, rad = smoke.profile(smoke_l, flowlines.RAKE_X, x_end, start_dens=1.0, far_dens=0.55,
                              r0=0.008, r1=0.016)
    tip, core = data["tip"], data["vortex"]
    td, tr = smoke.profile(tip, flowlines.RAKE_X, x_end, start_dens=1.0, far_dens=0.8, r0=0.0055, r1=0.0085)
    cd, cr = smoke.profile(core, flowlines.RAKE_X, x_end, start_dens=1.0, far_dens=0.8, r0=0.0018, r1=0.0024)
    t = np.linspace(0, 1, core.shape[1])[None]
    cd *= np.clip(t / 0.06, 0, 1)                         # core bundles fade in behind the winglet
    # lines close to the lens would swamp the frame: keep their width and density in check
    cam = np.array(CAMERA)
    rng = np.random.default_rng(11)
    for L, r, d in ((smoke_l, rad, dens), (tip, tr, td), (core, cr, cd)):
        near = np.clip(np.linalg.norm(L - cam, axis=-1) / 3.8, 0.3, 1.0)
        r *= near ** 0.9
        d *= near ** 1.2
        d *= rng.uniform(0.8, 1.05, (len(L), 1))          # no two smoke tubes quite alike
    keep = clear_of_model({"smoke": (smoke_l, rad * 1.2), "tip": (tip, tr * 1.2), "core": (core, cr)},
                          parts, support, 0.003)
    sets = [(smoke_l, dens, rad, keep["smoke"]), (tip, td, tr, keep["tip"]), (core, cd, cr, keep["core"])]
    shares = in_front_of_model([L[k] for L, _, _, k in sets], parts)
    soft = smoke.material("Smoke", glow=0.08, lit=0.5, falloff=1.6, wisp=0.45, wisp_scale=4.0)
    diffuse = smoke.material("Smoke diffuse", glow=0.07, lit=0.45, falloff=1.2, wisp=0.6, wisp_scale=3.0)
    haze = smoke.material("Smoke haze", glow=0.05, lit=0.35, falloff=1.0, wisp=0.7, wisp_scale=2.0)
    vort = smoke.material("Vortex smoke", glow=0.16, lit=0.7, falloff=1.5, wisp=0.3, wisp_scale=6.0)
    (L, d, r, k), share = sets[0], shares[0]
    layered(scene, "Smoke", L[k], d[k] * share, r[k],
            [("core", 1.0, 0.24, soft), ("diffuse", 2.2, 0.10, diffuse), ("haze", 4.5, 0.04, haze)])
    (L, d, r, k), share = sets[1], shares[1]
    layered(scene, "Tip vortex", L[k], d[k] * share, r[k],
            [("core", 1.0, 0.38, vort), ("diffuse", 2.2, 0.12, diffuse), ("haze", 4.5, 0.04, haze)])
    (L, d, r, k), share = sets[2], shares[2]
    layered(scene, "Vortex core", L[k], d[k] * share, r[k], [("core", 1.0, 0.5, vort), ("diffuse", 3.0, 0.12, diffuse)])


def build(preview, recompute=False, look=BRAND):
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
    r = RIM_LIGHT                    # soft rim from behind and above: separates the silhouette
    _area(scene, "Rim", r["location"], r["target"], r["power"], srgb(KEY), r["size"], size_y=r["size_y"], spread=70.0)
    data = flowlines.load(recompute)
    smoke_lines(scene, m, parts, support, data)
    studio.finish(scene, look, haze_start=3.0, haze_depth=16.0, edge_start=0.72)
    return scene, data


# close-ups: the same camera, a window round a point rendered at twice the resolution
CLOSEUPS = {
    "nose": dict(point=(0.32, 0.0, 0.02), width=0.30),
    "wingtip": dict(point=(2.55, -1.5, 0.05), width=0.40),
}


def closeup(name, recompute=False):
    from bpy_extras.object_utils import world_to_camera_view

    spec = CLOSEUPS[name]
    scene, _ = build(False, recompute, look=dataclasses.replace(BRAND, vignette=0.0))
    scene.render.resolution_x, scene.render.resolution_y = 2 * SIZE[0], 2 * SIZE[1]
    p = world_to_camera_view(scene, scene.camera, Vector(flowlines.to_tunnel(np.array(spec["point"]))))
    w = spec["width"]
    x0 = min(max(p.x - w / 2, 0.0), 1.0 - w)
    y0 = min(max(p.y - w / 2, 0.0), 1.0 - w)
    r = scene.render
    r.use_border, r.use_crop_to_border = True, True
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x0 + w, y0, y0 + w
    path = os.path.join(OUT, "masters", f"home-a01-aerospace-{name}-closeup-{int(w * r.resolution_x)}x{int(w * r.resolution_y)}.png")
    render.still(scene, path, {"shot": f"A-01 {name} close-up: same camera, rendered at 2x in a window",
                               "window": [round(x0, 4), round(y0, 4), w, w]})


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
    if opts.closeups:
        for name in CLOSEUPS:
            closeup(name)


if __name__ == "__main__":
    main()
