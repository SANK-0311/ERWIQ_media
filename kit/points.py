"""Surface points: "what a model reads" (MEDIA_PLAN §4, §5). Tiny dots on a surface that can
appear and fade."""
import bpy
import numpy as np
from mathutils import Vector

from . import loop
from . import mesh as kmesh


def sample(obj, count, seed=1, lift=0.002):
    """`count` random points spread evenly over a mesh object's surface (world space),
    lifted slightly off it. Returns positions and normals."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    mesh.calc_loop_triangles()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    ev.to_mesh_clear()
    m = np.array(ev.matrix_world)
    co = co @ m[:3, :3].T + m[:3, 3]
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1.0
    u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
    normal = cross[pick] / np.maximum(area[pick], 1e-12)[:, None]
    pos = a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])
    return pos + normal * lift, normal


def drape(obj, spacing, direction=(0.0, 0.0, -1.0), lift=0.002):
    """A regular grid of points laid over a mesh object's surface: a lattice with `spacing`
    is projected along `direction` onto the object. Returns positions and normals."""
    tree = kmesh.tree([obj])
    d = Vector(direction).normalized()
    side = d.orthogonal().normalized()
    other = d.cross(side)
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    centre = sum(corners, Vector()) / 8.0
    reach = max((c - centre).length for c in corners)
    n = int(reach / spacing) + 1
    pos, normals = [], []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            origin = centre + side * (i * spacing) + other * (j * spacing) - d * (reach * 2.0)
            hit, normal, _, _ = tree.ray_cast(origin, d)
            if hit is not None:
                pos.append(hit + normal * lift)
                normals.append(normal)
    return np.array(pos), np.array(normals)


def reveal(positions, ph, axis=0, soft=0.25, hold=0.3):
    """0..1 glow per point for a wave that sweeps along `axis` once per loop: points appear
    as it arrives and fade behind it."""
    x = positions[:, axis]
    t = (x - x.min()) / max(np.ptp(x), 1e-9)
    d = (ph * (1.0 + hold + 2.0 * soft) - soft - t)
    return loop.ease(d / soft) * loop.ease((hold + soft - d) / soft)


def build(scene, name, positions, glow_values, material, radius=0.004):
    """Turn points into tiny renderable dots that carry their glow."""
    data = bpy.data.pointclouds.new(name)
    data.resize(len(positions))
    r = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.full(len(positions), radius, dtype=np.float32))
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    obj.visible_shadow = False
    scene.collection.objects.link(obj)
    refresh(obj, glow_values, positions)
    return obj


def refresh(obj, glow_values, positions=None):
    """Set the glow, and optionally move the points, of a cloud made by `build`: call it on
    every frame of a film."""
    data = obj.data
    if positions is not None:
        data.attributes["position"].data.foreach_set("vector", np.asarray(positions, dtype=np.float32).ravel())
    g = data.attributes.get("glow") or data.attributes.new("glow", "FLOAT", "POINT")
    g.data.foreach_set("value", np.asarray(glow_values, dtype=np.float32).ravel())
