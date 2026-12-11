"""Small mesh helpers shared by the objects."""
import bmesh
import bpy
from mathutils.bvhtree import BVHTree


def make(name, verts, faces, material=None, smooth=True, sharp_edges=()):
    """Build a mesh object from vertices and faces, normals pointing outwards."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0.0:               # make sure "out" really is out
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    if sharp_edges:
        bm.verts.ensure_lookup_table()
        wanted = {frozenset(e) for e in sharp_edges}
        for e in bm.edges:
            if frozenset((e.verts[0].index, e.verts[1].index)) in wanted:
                e.smooth = False
    for f in bm.faces:
        f.smooth = smooth
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)
    return obj


def grid_faces(rows, cols, close_cols=True):
    """Quads for a rows x cols vertex grid (index = row * cols + col)."""
    faces = []
    for j in range(rows - 1):
        for i in range(cols if close_cols else cols - 1):
            k = (i + 1) % cols
            faces.append((j * cols + i, j * cols + k, (j + 1) * cols + k, (j + 1) * cols + i))
    return faces


def box(x0, x1, y0, y1, z0, z1, base=0):
    """Vertices and faces of one box; `base` offsets the face indices."""
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return v, [tuple(i + base for i in q) for q in f]


def tree(objects):
    """One BVH tree of the given mesh objects, in world space."""
    deps = bpy.context.evaluated_depsgraph_get()
    verts, polys = [], []
    for obj in objects:
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        base = len(verts)
        verts += [ev.matrix_world @ v.co for v in mesh.vertices]
        polys += [tuple(base + i for i in p.vertices) for p in mesh.polygons]
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys)
