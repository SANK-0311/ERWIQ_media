"""Shared by the A-02 Automotive pilot stills (MEDIA_PLAN §9.2): frame, render settings, the
concept car and the flow lines round it.

Every still is 1600x1100 (16:11) and keeps its subject inside the centre 4:3."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import bpy  # noqa: E402  (loads Blender before mathutils)
import numpy as np  # noqa: E402

from kit import flow, materials, render, studio  # noqa: E402
from objects import concept_car  # noqa: E402

SIZE = (1600, 1100)
PREVIEW = (800, 550)
SAMPLES = 128
NOISE = 0.01
OUT = os.path.join(ROOT, "pilot", "a02")
CAR_LENGTH = concept_car.Shape().length


def options():
    return render.options()


def scene_for(look, preview):
    size = PREVIEW if preview else SIZE
    return studio.new_scene(look, *size, samples=16 if preview else SAMPLES, noise=0.1 if preview else NOISE)


def car(name="Car"):
    """The concept car in deep satin graphite (MEDIA_PLAN §4). Returns (parent, body, parts)."""
    paint = materials.graphite_paint()
    bsdf = paint.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.0052, 0.0058, 0.0068, 1.0)   # graphite, a shade deeper
    bsdf.inputs["Roughness"].default_value = 0.38          # satin base under a clear, glossy coat
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.04
    tyre = materials.dark_rubber("Tyre")
    tyre.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.0012, 0.0012, 0.0013, 1.0)
    tyre.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    tyre.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.02
    return concept_car.build(name, paint, materials.car_glass(), materials.trim_black(), tyre, materials.rim_metal())


def surface_lines(parts, count, y_half, z_range, x_seed=-2.2, length=13.0, reach=0.4, seed=2, cling=0.0):
    """Lines that follow the car's surface, steered by its distance field (kit/flow.py): an
    effect only. Seeds sit on a rake across the stream ahead of the nose."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(-y_half, y_half, count) + rng.normal(0.0, 0.01, count)
    zs = rng.uniform(*z_range, count)
    seeds = np.stack([np.full(count, x_seed), ys, zs], axis=1)
    lines = flow.body_lines(parts, seeds, length=length, step=0.03, reach=reach, skin=0.03, floor_z=0.0, turn=0.3,
                             cling=cling)
    return flow.subset(lines, flow.clear_of(parts, lines, clearance=0.008))


def out_path(name, preview):
    size = PREVIEW if preview else SIZE
    return os.path.join(OUT, "preview" if preview else "masters", f"home-a02-pilot-{name}-{size[0]}x{size[1]}.png")
