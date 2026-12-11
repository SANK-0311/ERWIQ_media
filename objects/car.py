"""A generic concept car body: one smooth shell, no grille, no badge, no real model's shape.
Nose at x = 0 facing the stream, wheels on z = 0."""
import math

import bpy
import numpy as np

from kit import mesh as kmesh


def _shell(length, width, height, clearance, sections, around):
    verts = []
    for u in np.linspace(0.006, 0.994, sections):
        e = 2.0 * u - 1.0
        half = 0.5 * width * (1.0 - e ** 6) ** 0.5
        belt = 0.56 * height * (1.0 - e ** 4) ** 0.55 * (0.86 + 0.14 * u)      # body without cabin
        cabin = 0.44 * height * math.exp(-(((u - 0.55) / 0.235) ** 4))          # smooth roof
        bottom = clearance + 0.22 * height * e ** 6
        top = clearance + belt + cabin
        mid, hh = 0.5 * (top + bottom), 0.5 * (top - bottom)
        share = cabin / max(belt + cabin, 1e-6)
        for phi in np.linspace(0.0, 2.0 * math.pi, around, endpoint=False):
            c, s = math.cos(phi), math.sin(phi)
            y = half * math.copysign(abs(c) ** (2.0 / 3.2), c)
            z = mid + hh * math.copysign(abs(s) ** (2.0 / 2.6), s)
            if s > 0.0:
                y *= 1.0 - 0.3 * share * s * s                                  # cabin narrows upwards
            verts.append((u * length, y, z))
    faces = kmesh.grid_faces(sections, around)
    front, rear = len(verts), len(verts) + 1
    verts.append(tuple(np.mean(np.array(verts[:around]), axis=0)))
    verts.append(tuple(np.mean(np.array(verts[-around - 1:-1]), axis=0)))
    last = (sections - 1) * around
    for i in range(around):
        k = (i + 1) % around
        faces += [(front, k, i), (rear, last + i, last + k)]
    return verts, faces


def _wheel(x, y, radius, width, ring=48):
    verts = [(x + radius * math.cos(2 * math.pi * i / ring), y + side, radius + radius * math.sin(2 * math.pi * i / ring))
             for side in (-0.5 * width, 0.5 * width) for i in range(ring)]
    return verts, kmesh.grid_faces(2, ring) + [tuple(range(ring)), tuple(range(ring, 2 * ring))]


def build(name, length=4.6, width=1.9, height=1.12, clearance=0.17, material=None, wheel_material=None):
    """Returns the parent object and the body mesh object."""
    verts, faces = _shell(length, width, height, clearance, 72, 56)
    body = kmesh.make(name + " body", verts, faces, material)
    wv, wf = [], []
    for u in (0.2, 0.8):
        for side in (-1.0, 1.0):
            v, f = _wheel(u * length, side * (0.5 * width - 0.19), 0.34, 0.25)
            wf += [tuple(i + len(wv) for i in face) for face in f]
            wv += v
    wheels = kmesh.make(name + " wheels", wv, wf, wheel_material or material, smooth=False)
    parent = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(parent)
    body.parent = wheels.parent = parent
    return parent, body
