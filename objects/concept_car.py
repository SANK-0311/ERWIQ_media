"""An unbranded concept car that reads as a real car: a lofted body with a shoulder line and
tumblehome, a dark glass cabin, wheel arches cut into the body, tyres and simple spoked rims.
No grille, no badge, no lamps, no real model's shape.

Nose at x = 0 facing the stream (+x runs to the tail), centred on y = 0, wheels on z = 0."""
import math
from dataclasses import dataclass

import bpy
import numpy as np

from kit import mesh as kmesh


@dataclass
class Shape:
    length: float = 4.85
    width: float = 1.96
    height: float = 1.36
    clearance: float = 0.15
    wheelbase: float = 2.95
    front_axle: float = 0.98     # from the nose
    wheel_radius: float = 0.37
    tyre_width: float = 0.255
    track_inset: float = 0.17    # wheel centre plane, in from the body side


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bump(u, a, b, c, d):
    """0 before a, rises to 1 at b, stays 1 to c, falls to 0 at d."""
    return _smooth((u - a) / max(b - a, 1e-6)) * (1.0 - _smooth((u - c) / max(d - c, 1e-6)))


def _profiles(s, u):
    """Half width, floor, shoulder height, top height and cabin share along the body (u = 0..1)."""
    half = 0.5 * s.width
    front = np.clip(u / 0.2, 0.0, 1.0)
    rear = np.clip((1.0 - u) / 0.09, 0.0, 1.0)
    w = half * (1.0 - (1.0 - front) ** 2.3) ** (1 / 2.3) * (1.0 - (1.0 - rear) ** 2.6) ** (1 / 2.6)
    w = np.maximum(w, 0.05) * (1.0 - 0.02 * _bump(u, 0.33, 0.43, 0.6, 0.7))         # waisted doors

    z0 = s.clearance + 0.17 * (1.0 - _smooth(u / 0.11)) + 0.15 * _smooth((u - 0.88) / 0.12)
    zs = (0.56 + 0.26 * _smooth(u / 0.28) ** 0.7                                       # bonnet rises
          + 0.06 * _smooth((u - 0.3) / 0.6)                                          # belt climbs back
          - 0.05 * _smooth((u - 0.96) / 0.04))                                       # tail edge
    roof = s.height
    ws0, ws1, r1, d1 = 0.29, 0.47, 0.6, 0.95                                      # screen, roof, fastback
    deck = zs + 0.03
    rise = _smooth((u - ws0) / (ws1 - ws0)) ** 0.8
    fall = (1.0 - _smooth((u - r1) / (d1 - r1))) ** 1.1
    shape = np.where(u < ws0, 0.0, np.where(u < ws1, rise, np.where(u < r1, 1.0, np.where(u < d1, fall, 0.0))))
    top = deck + (roof - deck) * shape
    return w, z0, zs, top, shape


def _catmull(points, n):
    """`n` points along a Catmull-Rom curve through `points`, spaced by arc length."""
    p = np.asarray(points, dtype=float)
    p = np.vstack([p[0], p, p[-1]])
    dense = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0.0, 1.0, 24, endpoint=False):
            t2, t3 = t * t, t * t * t
            dense.append(0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3))
    dense.append(p[-2])
    dense = np.array(dense)
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    at = np.linspace(0.0, seg[-1], n)
    return np.stack([np.interp(at, seg, dense[:, 0]), np.interp(at, seg, dense[:, 1])], axis=1)


def _section(w, z0, zs, top, cabin, n):
    """Half section from the floor centre round the side to the roof centre: (y, z) points,
    and the index of the point on the shoulder line (where the cabin glass starts)."""
    h = zs - z0
    tumble = 0.06 + 0.26 * cabin
    pts = [(0.0, z0), (0.6 * w, z0), (0.88 * w, z0 + 0.03 * h), (0.97 * w, z0 + 0.2 * h),
           (w, z0 + 0.58 * h), (0.985 * w, zs - 0.05 * h), (0.95 * w, zs),
           (w - tumble * 0.6, zs + 0.5 * (top - zs) * (0.35 + 0.65 * cabin)),
           (w - tumble - 0.05 * cabin, top - 0.06 * cabin - 0.01),
           (max(0.55 * w - 0.12 * cabin, 0.0), top - 0.004), (0.0, top)]
    lower = int(round(n * 0.55))                   # same sample count below the shoulder on every ring,
    curve = np.vstack([_catmull(pts[:7], lower),   # so the glass edge runs as one clean line
                       _catmull(pts[6:], n - lower + 1)[1:]])
    return curve, lower - 1


def body_mesh(s, sections=170, half_points=44, edge=(0.16, 0.12)):
    """Vertices, faces and per-face part labels (0 paint, 1 glass, 2 trim) of the body. The
    nose and tail close with a few shrinking rings (a rounded edge and an almost flat face),
    so no fan of thin triangles shows."""
    u = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, sections))
    u = np.clip(u, 0.002, 0.998)
    w, z0, zs, top, cabin = _profiles(s, u)
    around = 2 * half_points - 2
    rings, info = [], []
    for i in range(sections):
        half, belt_at = _section(w[i], z0[i], zs[i], top[i], cabin[i], half_points)
        ring = np.array([(y, z) for y, z in half] + [(-y, z) for y, z in half[-2:0:-1]])
        rings.append((u[i] * s.length, ring))
        info.append((belt_at, z0[i], cabin[i], top[i]))
    def cap(index, sign, radius):
        x, ring = rings[index]
        mid = np.array([0.0, 0.5 * (ring[:, 1].min() + ring[:, 1].max())])
        extra = []
        for a in np.linspace(0.0, 0.5 * math.pi, 7)[1:]:
            k = math.cos(a) * 0.82 + 0.18 * (1.0 - a / (0.5 * math.pi))
            extra.append((x + sign * radius * math.sin(a), mid + (ring - mid) * max(k, 0.03)))
        return extra, info[index]
    head, hi = cap(0, -1.0, edge[0])
    tail, ti = cap(-1, 1.0, edge[1])
    rings = head[::-1] + rings + tail
    info = [hi] * len(head) + info + [ti] * len(tail)
    verts = [(x, y, z) for x, ring in rings for y, z in ring]
    faces = kmesh.grid_faces(len(rings), around)
    labels = []
    for f in faces:
        row = f[0] // around
        belt, floor, c, top_row = info[row]
        col = f[0] % around
        z = np.mean([verts[k][2] for k in f])
        xs = np.mean([verts[k][0] for k in f]) / s.length
        if c > 0.04 and belt + 1 <= col < around - belt - 1 and 0.0 < xs < 1.0:
            labels.append(1)
        elif min(col, around - col) <= 3 or (xs >= 0.999 and z < floor + 0.3):
            labels.append(2)
        else:
            labels.append(0)
    n = len(rings)
    front, rear = len(verts), len(verts) + 1
    verts.append(tuple(np.mean(np.array(verts[:around]), axis=0)))
    verts.append(tuple(np.mean(np.array(verts[(n - 1) * around:]), axis=0)))
    last = (n - 1) * around
    for i in range(around):
        k = (i + 1) % around
        faces += [(front, k, i), (rear, last + i, last + k)]
        labels += [0, 2]
    return verts, faces, labels


def _revolve(profile, x, y_side, ring=72, sign=1.0):
    """Surface of revolution round an axis along y through (x, ., r = 0 at z = profile r)."""
    verts = []
    for r, dy in profile:
        for i in range(ring):
            a = 2.0 * math.pi * i / ring
            verts.append((x + r * math.cos(a), y_side + sign * dy, r * math.sin(a)))
    return verts, kmesh.grid_faces(len(profile), ring)


def _wheel(s, x, side, ring=96):
    """Tyre, rim face and spokes for one wheel. `side` is +1 or -1 (which body side)."""
    R, W = s.wheel_radius, s.tyre_width
    yc = side * (0.5 * s.width - s.track_inset)
    # tyre: rounded box section revolved; dy measured outward from the wheel centre plane
    sec = []
    for t in np.linspace(-1.0, 1.0, 13):
        bulge = (1.0 - abs(t) ** 4) ** 0.25
        sec.append((R - 0.115 + 0.115 * bulge, 0.5 * W * t * (0.92 + 0.08 * bulge)))
    sec = [(R - 0.115, -0.5 * W * 0.92)] + sec + [(R - 0.115, 0.5 * W * 0.92)]
    tv, tf = [], []
    for r, dy in sec:
        for i in range(ring):
            a = 2.0 * math.pi * i / ring
            tv.append((x + r * math.cos(a), yc + side * dy, s.wheel_radius + r * math.sin(a)))
    tf = kmesh.grid_faces(len(sec), ring)

    # rim: a shallow dish inside the tyre, a hub and ten spokes standing just proud of it
    rv, rf = [], []
    face_y = yc + side * (0.5 * W * 0.86)
    dish = [(R - 0.115, 0.0), (R - 0.13, -0.012), (0.09, -0.06), (0.05, -0.05), (0.0, -0.05)]
    for r, dy in dish:
        for i in range(ring):
            a = 2.0 * math.pi * i / ring
            rv.append((x + r * math.cos(a), face_y + side * dy, s.wheel_radius + r * math.sin(a)))
    rf = kmesh.grid_faces(len(dish), ring)
    spokes = 10
    for k in range(spokes):
        a = 2.0 * math.pi * (k + 0.25) / spokes
        ca, sa = math.cos(a), math.sin(a)
        base = len(rv)
        for r, half_w, dy in ((0.065, 0.032, -0.012), (R - 0.135, 0.018, 0.002)):
            for side_w in (-half_w, half_w):
                for depth in (0.0, -0.03):
                    px = x + r * ca - side_w * sa
                    pz = s.wheel_radius + r * sa + side_w * ca
                    rv.append((px, face_y + side * (dy + depth), pz))
        # 8 corners: inner(-w,front),(-w,back),(+w,front),(+w,back), outer same order
        q = lambda i: base + i
        rf += [(q(0), q(2), q(6), q(4)), (q(1), q(5), q(7), q(3)), (q(0), q(4), q(5), q(1)),
               (q(2), q(3), q(7), q(6)), (q(0), q(1), q(3), q(2)), (q(4), q(6), q(7), q(5))]
    return (tv, tf), (rv, rf)


def _cutter(s, x, material):
    """A short cylinder along y for one wheel arch (both sides), used to cut the body."""
    ring, r = 64, s.wheel_radius + 0.055
    verts = [(x + r * math.cos(2 * math.pi * i / ring), y, s.wheel_radius - 0.02 + r * math.sin(2 * math.pi * i / ring))
             for y in (-s.width, s.width) for i in range(ring)]
    faces = kmesh.grid_faces(2, ring) + [tuple(range(ring))[::-1], tuple(range(ring, 2 * ring))]
    obj = kmesh.make("Arch cutter", verts, faces, material, smooth=False)
    obj.hide_render = True
    obj.hide_viewport = True
    return obj


def build(name, paint, glass, trim, tyre, rim, shape=None):
    """Returns the parent empty, the body object and every visible part (for lighting and
    for the flow lines' distance field)."""
    s = shape or Shape()
    verts, faces, labels = body_mesh(s)
    body = kmesh.make(name + " body", verts, faces, paint)
    body.data.materials.append(glass)
    body.data.materials.append(trim)
    body.data.polygons.foreach_set("material_index", np.array(labels, dtype=np.int32))
    body.data.update()

    for x in (s.front_axle, s.front_axle + s.wheelbase):
        cut = _cutter(s, x, trim)
        mod = body.modifiers.new("Arch", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.material_mode = "TRANSFER"
        mod.object = cut

    tyres_v, tyres_f, rims_v, rims_f = [], [], [], []
    for x in (s.front_axle, s.front_axle + s.wheelbase):
        for side in (-1.0, 1.0):
            (tv, tf), (rv, rf) = _wheel(s, x, side)
            tyres_f += [tuple(i + len(tyres_v) for i in f) for f in tf]
            tyres_v += tv
            rims_f += [tuple(i + len(rims_v) for i in f) for f in rf]
            rims_v += rv
    tyres = kmesh.make(name + " tyres", tyres_v, tyres_f, tyre)
    rims = kmesh.make(name + " rims", rims_v, rims_f, rim)
    for obj in (tyres, rims):            # open shells: keep the normals as built
        obj.data.update()

    parent = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(parent)
    for obj in (body, tyres, rims):
        obj.parent = parent
    bpy.context.view_layer.update()
    return parent, body, [body, tyres, rims]
