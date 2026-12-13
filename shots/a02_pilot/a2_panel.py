"""A2, Route A physics panel: the concept car on a seamless studio floor (light grey or dark),
with a framed panel over the rear half (a thin white 1 px frame, like an inspection window).
Inside the frame only: lines that follow the body, steered by its distance field and coloured
along a blue-to-gold ramp by how close they run to the surface. The rest of the car is untouched.
The lines are an effect, not a flow solution.

Two renders per floor: the car alone, and the lines alone (car held out, transparent film);
the lines go over the car only inside the frame.

    A2_FLOOR=light python shots/a02_pilot/a2_panel.py --preview
    python shots/a02_pilot/a2_panel.py --final              # both floors
"""
import dataclasses
import json
import os

import common
import bpy
import numpy as np
from mathutils import Vector

import post
from kit import camera, flow, lights, materials, render, studio
from kit import mesh as kmesh
from kit.look import TECH_DARK, TECH_LIGHT

CAMERA = (-2.4, -7.3, 1.85)
TARGET = (2.55, 0.0, 0.6)
LENS = 46.0
# The car is glossy: in the light studio it mirrors the bright cyclorama and turns silver, so the
# room lights it more softly than the camera sees it (as black flags do on a real set).
FLOORS = {"light": dataclasses.replace(TECH_LIGHT, ambient=0.07), "dark": TECH_DARK}
POWER = {"light": 0.14, "dark": 0.12}
KEY_DARK = 0.22
RAMP = {"light": ("#2F6FD6", "#C98A1E", 1.0), "dark": ("#4F8FEA", "#E2B86A", 0.8)}
MARGIN = 0.04            # frame padding, share of the frame width


def flow_lines(parts):
    """Lines over the roof, along the sides and down the rear."""
    rng = np.random.default_rng(11)
    top = np.stack([np.full(140, -1.6), rng.uniform(-0.8, 0.8, 140), rng.uniform(0.5, 1.05, 140)], 1)
    side = np.stack([np.full(120, -1.6), rng.uniform(-1.14, -0.88, 120), rng.uniform(0.55, 0.98, 120)], 1)
    over = flow.body_lines(parts, top, length=11.0, step=0.025, reach=0.35, skin=0.025, floor_z=0.0, turn=0.3,
                           cling=0.8)
    along = flow.body_lines(parts, side, length=11.0, step=0.025, reach=0.3, skin=0.025, floor_z=0.0, turn=0.3)
    lines = flow.Lines(np.vstack([over.pos, along.pos]), np.vstack([over.speed, along.speed]),
                       np.vstack([over.time, along.time]))
    lines = flow.subset(lines, flow.clear_of(parts, lines, clearance=0.008))
    tree = kmesh.tree(parts)
    flat = lines.pos.reshape(-1, 3)
    dist = np.array([tree.find_nearest(Vector(p))[3] for p in flat]).reshape(lines.pos.shape[:2])
    tone = 1.0 - np.clip(dist / 0.3, 0.0, 1.0) ** 0.8          # gold where the line hugs the body
    n = lines.pos.shape[1]
    t = np.linspace(0.0, 1.0, n)[None, :]
    behind = np.clip((lines.pos[..., 0] - common.CAR_LENGTH) / 1.4, 0.0, 1.0)
    fade = np.clip(t / 0.03, 0, 1) * (1.0 - behind) ** 1.5
    glow = np.clip(0.95 * fade * (0.55 + 0.45 * tone), 0.0, 1.0)
    return lines, glow, tone


def panel_rect(scene, cam, body):
    """The frame over the rear half of the car, in pixels (x0, y0, x1, y1), with some wake."""
    m = body.matrix_world
    pts = np.array([m @ v.co for v in body.data.vertices])
    rear = pts[pts[:, 0] > 0.5 * common.CAR_LENGTH]
    wake = rear[rear[:, 0] > common.CAR_LENGTH - 0.05] + np.array([0.9, 0.0, 0.0])
    floor = np.array([[0.5 * common.CAR_LENGTH, -1.0, 0.0], [common.CAR_LENGTH, -1.0, 0.0]])
    u, v, _ = camera.frame_coords(scene, cam, np.vstack([rear, wake, floor]))
    w, h = scene.render.resolution_x, scene.render.resolution_y
    x0, x1 = u.min() * w, u.max() * w
    y0, y1 = (1 - v.max()) * h, (1 - v.min()) * h
    pad = MARGIN * (x1 - x0)
    mid = 0.5 * common.CAR_LENGTH
    u_mid, _, _ = camera.frame_coords(scene, cam, np.array([[mid, -1.0, 1.0]]))
    x0 = u_mid[0] * w                               # left edge at the middle of the car
    return tuple(int(round(c)) for c in (x0, max(y0 - pad, 0), min(x1 + pad, w - 1), min(y1 + pad * 0.6, h - 1)))


def build(floor, preview):
    look = FLOORS[floor]
    scene = common.scene_for(look, preview)
    studio.backdrop(scene, look, floor_z=0.0, centre=(0.5 * common.CAR_LENGTH, 0.0), clear=9.0, fade=26.0,
                    roughness=0.45)
    parent, body, parts = common.car()
    cam = camera.add(scene, CAMERA, TARGET, lens=LENS)
    rig = lights.rig(scene, look, CAMERA, TARGET, size=4.8, power=POWER[floor], subjects=parts)
    if floor == "dark":
        # on the dark floor the bonnet mirrors the broad key as a white sheet: keep it to a sheen
        # and let the gold rim and the fill draw the body's edges
        rig[0].data.energy *= KEY_DARK
        rig[2].data.energy *= 2.4
    lines, glow, tone = flow_lines(parts)
    low, high, strength = RAMP[floor]
    obj = flow.build(scene, "Panel lines", lines, glow, materials.ramp_lines(low=low, high=high, strength=strength),
                     radius=0.0026 if floor == "light" else 0.0022)
    t = obj.data.attributes.new("tone", "FLOAT", "POINT")
    t.data.foreach_set("value", tone.astype(np.float32).ravel())
    obj.hide_render = True
    studio.finish(scene, look, haze_start=9.0, haze_depth=30.0)
    return scene, cam, body, parts, obj


def lines_pass(scene, parts, lines_obj):
    """Switch the scene to the lines-only pass: car held out, nothing else seen, no finish."""
    lines_obj.hide_render = False
    for obj in parts:
        obj.is_holdout = True
    for obj in scene.objects:
        if obj.type == "MESH" and obj not in parts:
            obj.visible_camera = False
    scene.render.film_transparent = True
    scene.render.use_compositing = False
    scene.render.image_settings.color_mode = "RGBA"


def main():
    opts = common.options()
    preview = not opts.final
    floors = [f for f in ("light", "dark") if os.environ.get("A2_FLOOR", f) == f]
    for floor in floors:
        scene, cam, body, parts, lines_obj = build(floor, preview)
        base_path = common.out_path(f"a2-panel-{floor}-car", preview).replace("/masters/", "/layers/")
        base = render.still(scene, base_path, {"shot": f"A-02 pilot A2, car on the {floor} floor"})
        rect = panel_rect(scene, cam, body)
        lines_pass(scene, parts, lines_obj)
        lines_path = base_path.replace("-car-", "-lines-")
        flows = render.still(scene, lines_path, {"shot": "A-02 pilot A2, panel lines (car held out)"})

        car = post.read(base_path)
        layer = post.read(lines_path)
        inside = post.frame_mask(car.shape, rect)
        out = post.over(car, layer[..., :3], layer[..., 3] * inside)
        out = post.draw_frame(out, rect)
        final = common.out_path(f"a2-panel-{floor}", preview)
        post.write_png16(final, out)
        with open(os.path.splitext(final)[0] + ".json", "w") as fh:
            json.dump({"file": os.path.basename(final), "panel_px": rect, "floor": floor,
                       "render_seconds": round(base["render_seconds"] + flows["render_seconds"], 1),
                       "renders": {"car": base, "lines": flows},
                       "note": "Lines from the body's distance field: an effect, not a flow solution"}, fh, indent=2)
        print(f"[a2] {final}  panel {rect}")


if __name__ == "__main__":
    main()
