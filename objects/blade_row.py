"""A turbine blade row: generic cambered profiles arrayed round a hub. The row's axis is x
(the flow direction), so turning it about x moves the blades through the stream."""
import math

import bpy
import numpy as np

from kit import flow
from kit import mesh as kmesh


def build(name, count=36, hub_radius=1.0, tip_radius=1.45, chord=0.34, material=None,
          hub_material=None, around=64, spans=10, nose=0.0):
    """Returns the parent object (rotate it about x) and the blade mesh object.
    One blade pitch is 2*pi/count: see `kit.loop.whole_pitches`. `nose` > 0 gives the hub a
    rounded spinner of that length in front instead of a flat face."""
    profile = flow.Joukowski(thickness=0.17, camber=0.26, alpha_deg=0.0).surface(around) - 0.5
    verts, faces = [], []
    for k in range(count):
        theta = 2.0 * math.pi * k / count
        ct, st = math.cos(theta), math.sin(theta)
        base = len(verts)
        for j in range(spans):
            t = j / (spans - 1)
            r = hub_radius * 0.98 + (tip_radius - hub_radius * 0.98) * t
            q = profile * chord * (1.0 - 0.18 * t) * np.exp(-1j * math.radians(28.0 + 24.0 * t))
            for p in q:
                verts.append((p.real, r * ct - p.imag * st, r * st + p.imag * ct))
        faces += [tuple(base + i for i in f) for f in kmesh.grid_faces(spans, around)]
        centre = len(verts)
        verts.append(tuple(np.mean(np.array(verts[-around:]), axis=0)))
        last = base + (spans - 1) * around
        faces += [(centre, last + i, last + (i + 1) % around) for i in range(around)]
    blades = kmesh.make(name + " blades", verts, faces, material)

    ring, half = 96, chord * 0.75
    if nose > 0.0:                      # a rounded spinner in front and a short cone behind
        front = [(-half - nose * math.sin(a), hub_radius * math.cos(a)) for a in np.linspace(0.0, 0.5 * math.pi, 14)]
        back = [(half + 0.5 * nose * math.sin(a), hub_radius * math.cos(a)) for a in np.linspace(0.0, 0.5 * math.pi, 8)]
        profile = front[::-1] + back                     # nose tip, round to the hub, back to the tail
        rows = profile[1:-1]
        hv = [(x, r * math.cos(2 * math.pi * i / ring), r * math.sin(2 * math.pi * i / ring)) for x, r in rows for i in range(ring)]
        tip, tail = len(hv), len(hv) + 1
        hv += [(profile[0][0], 0.0, 0.0), (profile[-1][0], 0.0, 0.0)]
        hf = kmesh.grid_faces(len(rows), ring)
        last = (len(rows) - 1) * ring
        hf += [(tip, (i + 1) % ring, i) for i in range(ring)] + [(tail, last + i, last + (i + 1) % ring) for i in range(ring)]
        hub = kmesh.make(name + " hub", hv, hf, hub_material or material)
    else:
        hv = [(x, hub_radius * math.cos(2 * math.pi * i / ring), hub_radius * math.sin(2 * math.pi * i / ring))
              for x in (-half, half) for i in range(ring)]
        hf = kmesh.grid_faces(2, ring) + [tuple(range(ring)), tuple(range(ring, 2 * ring))]
        hub = kmesh.make(name + " hub", hv, hf, hub_material or material)
        sharp = hub.data.attributes.new("sharp_face", "BOOLEAN", "FACE")
        sharp.data.foreach_set("value", [False] * ring + [True, True])

    parent = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(parent)
    blades.parent = hub.parent = parent
    return parent, blades
