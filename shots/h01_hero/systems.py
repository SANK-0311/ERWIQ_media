"""The systems of H-01 and the free stream, each with its flow lines (MEDIA_PLAN §9.1).
Every builder returns plain objects; the directions decide when each part shows."""
import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Vector

from kit import flow, lights, materials, points
from kit import mesh as kmesh
from objects import blade_row, wing
from stage import LOOK, LOOP, Lines, Points

WING_CAMERA = (-0.8, -9.4, 4.1)   # the approved look frame (G-M0)
WING_TARGET = (1.7, -2.0, -0.2)
FLOOR_Z = -1.7


@dataclass
class Wing:
    body: object
    plan: object
    lines: Lines
    vortex: Lines
    grid: np.ndarray        # the points a model reads, over the upper surface
    reveal: object = None   # the surface's reveal value, when it can form or dissolve


def build_wing(scene, line_mat, count=250, length=9.5, vortex_length=6.5, dissolve=None):
    plan = wing.Planform(side=-1.0)
    section = flow.Joukowski(thickness=0.11, camber=0.035, alpha_deg=4.0)
    mat = materials.satin_metal("Wing metal")
    reveal = materials.dissolvable(mat, **dissolve) if dissolve is not None else None
    body = wing.build("Wing", plan, section, mat)
    stream = flow.wing_lines(plan, section, count=int(count * 1.3), lead=2.6, length=length, spread=0.32,
                             span=(0.05, None), beyond_tip=0.4, seed=4)
    stream = flow.subset(stream, flow.clear_of([body], stream))
    stream = flow.subset(stream, slice(0, count))
    near = flow.emphasis([body], stream)
    width = np.clip(0.45 + 0.55 * np.minimum(near, 1.0), 0.0, 1.0)
    lines = Lines(scene, "Wing lines", stream, line_mat, 0.0016, base=near, width=width)
    spiral = flow.vortex_lines(plan.tip(), count=26, length=vortex_length, side=-plan.side)
    vortex = Lines(scene, "Tip vortex", spiral, line_mat, 0.0014, base=0.6, head=0.04, tail=0.7)
    grid, _ = points.drape(body, 0.045)
    return Wing(body, plan, lines, vortex, grid, reveal)


@dataclass
class Row:
    parent: object
    parts: list
    lines: Lines
    centre: Vector
    reveals: list


def build_row(scene, line_mat, centre, scale=1.5, lead=6.0, tail=5.0, count=320, dissolve=None, seed=2,
              nose=0.7, hub_r=0.62, tip_r=1.45):
    """The blade row with its axis along the stream; its lines turn with it."""
    blade_mat, hub_mat = materials.satin_metal("Blade metal"), materials.graphite_paint("Hub paint")
    reveals = [materials.dissolvable(m, **dissolve) for m in (blade_mat, hub_mat)] if dissolve is not None else []
    parent, blades = blade_row.build("Row", material=blade_mat, hub_material=hub_mat, nose=nose,
                                       hub_radius=hub_r, tip_radius=tip_r, chord=0.3)
    hub = next(c for c in parent.children if c is not blades)
    centre = Vector(centre)
    parent.location = centre
    parent.scale = (scale,) * 3
    bpy.context.view_layer.update()
    s = scale
    seeds = flow.seed_plane(count, centre.x - lead, (centre.y - tip_r * s, centre.y + tip_r * s),
                            (centre.z - tip_r * s, centre.z + tip_r * s), seed=seed)
    ring = np.hypot(seeds[:, 1] - centre.y, seeds[:, 2] - centre.z)
    seeds = seeds[(ring > (hub_r + 0.03) * s) & (ring < (tip_r - 0.03) * s)]
    stream = flow.body_lines([blades, hub], seeds, length=lead + tail, step=0.05, reach=0.12 * s)
    lines = Lines(scene, "Row lines", stream, line_mat, 0.0018, head=0.2, tail=0.35)
    lines.obj.parent = parent
    lines.obj.matrix_parent_inverse = parent.matrix_world.inverted()
    return Row(parent, [blades, hub], lines, centre, reveals)


def turn_row(row, t, pitches=2):
    """Whole blade pitches per loop, so the final film repeats exactly."""
    row.parent.rotation_euler = (2.0 * math.pi * pitches * (t / LOOP) / 36.0, 0.0, 0.0)


class Stream:
    """The free stream: a sparse field of faint particles drifting left to right. It is
    periodic: after one loop every particle is back where it started."""

    def __init__(self, scene, material, box=((-8.0, 26.0), (-11.0, 5.0), (-1.5, 4.5)), count=1400, seed=5):
        rng = np.random.default_rng(seed)
        (self.x0, self.x1), y, z = box
        self.start = np.stack([rng.uniform(self.x0, self.x1, count), rng.uniform(*y, count),
                               rng.uniform(*z, count)], axis=1)
        self.weight = rng.uniform(0.15, 0.45, count)
        self.points = Points(scene, "Free stream", self.start, material, 0.006)

    def show(self, scene, cam, t, gain=1.0):
        span = self.x1 - self.x0
        pos = self.start.copy()
        pos[:, 0] = self.x0 + (pos[:, 0] - self.x0 + span * t / LOOP) % span
        edge = np.clip((pos[:, 0] - self.x0) / 3.0, 0.0, 1.0) * np.clip((self.x1 - pos[:, 0]) / 3.0, 0.0, 1.0)
        self.points.show(scene, cam, gain * self.weight * edge, pos)


def plinth(scene, centre, radius=2.6, height=0.1, floor_z=FLOOR_Z, ring=128):
    """A low, dark round plinth for the one-stage direction (not lit by the rig, so it stays
    quiet under the subject)."""
    cx, cy = centre[0], centre[1]
    verts = [(cx + radius * math.cos(2 * math.pi * i / ring), cy + radius * math.sin(2 * math.pi * i / ring), z)
             for z in (floor_z, floor_z + height) for i in range(ring)]
    faces = kmesh.grid_faces(2, ring) + [tuple(range(ring)), tuple(range(ring, 2 * ring))]
    obj = kmesh.make("Plinth", verts, faces, materials.dark_rubber("Plinth"), smooth=False)
    obj.data.polygons.foreach_set("use_smooth", [True] * ring + [False, False])
    return obj


def rig(scene, camera_location, target, size, subjects):
    return lights.rig(scene, LOOK, camera_location, target, size=size, subjects=subjects)
