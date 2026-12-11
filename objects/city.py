"""An invented city block: instanced towers on a slab, a few lit windows. No real skyline,
no landmarks. Model scale: the block is a few metres across."""
import bpy
import numpy as np

from kit import mesh as kmesh


def build(name, blocks=(9, 7), pitch=0.9, street=0.26, max_height=3.2, material=None,
          window_material=None, lit=0.03, seed=11):
    """Returns the parent object and the building mesh object. `lit` is the share of
    window cells that glow."""
    rng = np.random.default_rng(seed)
    nx, ny = blocks
    verts, faces, wv, wf = [], [], [], []

    def add(x0, x1, y0, y1, z0, z1):
        v, f = kmesh.box(x0, x1, y0, y1, z0, z1, base=len(verts))
        verts.extend(v)
        faces.extend(f)
        cell = 0.11
        for wall in range(4):                                   # a few lit windows per wall
            span = (x1 - x0) if wall % 2 == 0 else (y1 - y0)
            for a in np.arange(cell, span - cell, cell):
                for z in np.arange(z0 + cell, z1 - cell, cell):
                    if rng.random() > lit:
                        continue
                    w, h, off = cell * 0.45, cell * 0.55, 0.003
                    if wall == 0:
                        quad = [(x0 + a, y0 - off, z), (x0 + a + w, y0 - off, z), (x0 + a + w, y0 - off, z + h), (x0 + a, y0 - off, z + h)]
                    elif wall == 2:
                        quad = [(x0 + a, y1 + off, z), (x0 + a + w, y1 + off, z), (x0 + a + w, y1 + off, z + h), (x0 + a, y1 + off, z + h)]
                    elif wall == 1:
                        quad = [(x1 + off, y0 + a, z), (x1 + off, y0 + a + w, z), (x1 + off, y0 + a + w, z + h), (x1 + off, y0 + a, z + h)]
                    else:
                        quad = [(x0 - off, y0 + a, z), (x0 - off, y0 + a + w, z), (x0 - off, y0 + a + w, z + h), (x0 - off, y0 + a, z + h)]
                    wf.append(tuple(range(len(wv), len(wv) + 4)))
                    wv.extend(quad)

    size_x, size_y = nx * pitch, ny * pitch
    for i in range(nx):
        for j in range(ny):
            cx, cy = (i + 0.5) * pitch, (j + 0.5 - ny / 2.0) * pitch
            centre = 1.0 - 0.6 * np.hypot((i + 0.5) / nx - 0.5, (j + 0.5) / ny - 0.5) * 2.0
            height = float(np.clip(rng.lognormal(-0.5, 0.7) * (0.5 + centre), 0.18, max_height))
            half = 0.5 * (pitch - street) * rng.uniform(0.7, 1.0)
            hx, hy = half * rng.uniform(0.75, 1.0), half * rng.uniform(0.75, 1.0)
            if height > 1.4 and rng.random() < 0.6:                # towers step back near the top
                split = height * rng.uniform(0.55, 0.75)
                add(cx - hx, cx + hx, cy - hy, cy + hy, 0.0, split)
                add(cx - hx * 0.7, cx + hx * 0.7, cy - hy * 0.7, cy + hy * 0.7, split, height)
            else:
                add(cx - hx, cx + hx, cy - hy, cy + hy, 0.0, height)
    slab_v, slab_f = kmesh.box(-0.4, size_x + 0.4, -size_y / 2 - 0.4, size_y / 2 + 0.4, -0.06, 0.0, base=len(verts))
    verts.extend(slab_v)
    faces.extend(slab_f)

    city = kmesh.make(name + " buildings", verts, faces, material, smooth=False)
    parent = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(parent)
    city.parent = parent
    if wv:
        windows = kmesh.make(name + " windows", wv, wf, window_material, smooth=False)
        windows.visible_shadow = False
        windows.parent = parent
    return parent, city
