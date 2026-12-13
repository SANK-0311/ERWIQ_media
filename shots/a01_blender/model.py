"""A-01: the transport model as Blender meshes (shape from shape.py) and its materials.

Fuselage, nacelles (with intake lip, inlet duct and fan face) and flap track fairings are bodies
of revolution; wing, winglets, tailplane, fin, pylons and the belly strut are lofted from
airfoil sections; the cockpit panes sit in raised frames. The wing turns up into its winglet along a short
arc, so the junction is smooth."""
import math

import bpy
import numpy as np

import shape
from kit import mesh as kmesh
from kit.look import srgb


# geometry helpers --------------------------------------------------------------------------
def revolve(name, xs, rs, zc, around=72, mat=None, y0=0.0):
    """Body of revolution along x; rings at xs with radii rs and centre heights zc."""
    th = np.linspace(0.0, 2 * math.pi, around, endpoint=False)
    verts = []
    for x, r, z in zip(xs, rs, zc):
        for t in th:
            verts.append((x, y0 + r * math.sin(t), z + r * math.cos(t)))
    faces = kmesh.grid_faces(len(xs), around)
    a = len(verts)
    verts.append((xs[0] - 1e-4, y0, zc[0]))
    verts.append((xs[-1] + 1e-4, y0, zc[-1]))
    last = (len(xs) - 1) * around
    for i in range(around):
        k = (i + 1) % around
        faces.append((a, k, i))
        faces.append((a + 1, last + i, last + k))
    return kmesh.make(name, verts, faces, mat)


def loft(name, stations, n=48, mat=None, cap_end=True, cap_start=True):
    """Lofted surface. Each station: (le, chord, thickness, camber, chord_dir, thick_dir)."""
    rings = []
    for le, c, t, cam, cdir, tdir in stations:
        xs, zu, zl = shape.section(n, t, cam)
        up = [le + c * (x * cdir + z * tdir) for x, z in zip(xs[::-1], zu[::-1])]
        lo = [le + c * (x * cdir + z * tdir) for x, z in zip(xs[1:-1], zl[1:-1])]
        rings.append(up + lo)
    around = len(rings[0])
    verts = [tuple(p) for r in rings for p in r]
    faces = kmesh.grid_faces(len(rings), around)
    for which, cap in ((0, cap_start), (len(rings) - 1, cap_end)):
        if not cap:
            continue
        centre = len(verts)
        verts.append(tuple(np.mean(rings[which], axis=0)))
        base = which * around
        for i in range(around):
            k = (i + 1) % around
            faces.append((centre, base + k, base + i) if which == 0 else (centre, base + i, base + k))
    return kmesh.make(name, verts, faces, mat)


EX = np.array([1.0, 0.0, 0.0])


def wing_stations(m, side):
    """Wing, the short arc up into the winglet, and the winglet itself, one side."""
    w, wl = m.wing, m.winglet
    st = []
    dih = math.radians(w.dihedral_deg)
    tdir = np.array([0.0, -side * math.sin(dih), math.cos(dih)])
    for e in 1.0 - (1.0 - np.linspace(0.03, 0.985, 34)) ** 1.25:
        st.append((w.le(e, side), float(w.chord(e)), float(w.thick(e)), w.camber, EX, tdir))
    # arc from the wing's dihedral up to the winglet's lean
    le = w.le(0.985, side)
    c_tip = float(w.chord(1.0))
    rho = 0.035
    phi0, phi1 = dih, math.radians(90.0 - wl.cant_deg)
    pos = le.copy()
    prev = phi0
    for phi in np.linspace(phi0, phi1, 10)[1:]:
        dphi = phi - prev
        mid = 0.5 * (phi + prev)
        step = rho * dphi
        d = np.array([0.0, side * math.cos(mid), math.sin(mid)])
        pos = pos + step * d + step * math.tan(math.radians(0.5 * (w.sweep_deg + wl.sweep_deg))) * EX
        f = (phi - phi0) / (phi1 - phi0)
        st.append((pos.copy(), c_tip * (1 - 0.06 * f), float(w.thick(1.0)) * (1 - 0.15 * f), w.camber * (1 - f),
                   EX, np.array([0.0, -side * math.sin(phi), math.cos(phi)])))
        prev = phi
    d = np.array([0.0, side * math.cos(phi1), math.sin(phi1)])
    tl = np.array([0.0, -side * math.sin(phi1), math.cos(phi1)])
    base = pos
    c0 = c_tip * 0.94
    for t in np.linspace(0.0, 1.0, 9)[1:]:
        h = t * (wl.height - rho)
        p = base + h * d + h * math.tan(math.radians(wl.sweep_deg)) * EX
        st.append((p, c0 * (1 + (wl.tip_chord_ratio - 1) * t), 0.085, 0.0, EX, tl))
    return st


def surface_stations(s, side, count=16, start=0.0):
    dih = math.radians(s.dihedral_deg)
    tdir = np.array([0.0, -side * math.sin(dih), math.cos(dih)])
    return [(s.le(e, side), float(s.chord(e)), float(s.thick(e)), s.camber, EX, tdir)
            for e in np.linspace(start, 1.0, count)]


def fin_stations(m, count=14):
    x0, y0, z0 = m.fin_root_le
    out = []
    for t in np.linspace(-0.12, 1.0, count):
        h = t * m.fin_height
        le = np.array([x0 + math.tan(math.radians(m.fin_sweep_deg)) * h, y0, z0 + h])
        c = m.fin_chord[0] + (m.fin_chord[1] - m.fin_chord[0]) * max(t, 0.0)
        out.append((le, c, 0.10, 0.0, EX, np.array([0.0, 1.0, 0.0])))
    return out


def lower_surface_z(m, eta, x, side):
    """Height of the wing's lower surface at span station eta and streamwise position x."""
    w = m.wing
    le = w.le(eta, side)
    c = float(w.chord(eta))
    u = np.clip((x - le[0]) / c, 0.0, 1.0)
    xs, _, zl = shape.section(200, float(w.thick(eta)), w.camber)
    return le[2] + c * np.interp(u, xs, zl)


# materials ---------------------------------------------------------------------------------
def composite(name="Carbon composite"):
    """Matte graphite carbon-fibre composite: a fine twill weave in the roughness and colour,
    and thin panel seams pressed into the surface."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.5
    coord = nt.nodes.new("ShaderNodeTexCoord")

    # weave: 2x2 basket cells, each cell a set of tows, the tows turning 90 degrees from one cell
    # to the next (bands along x in one, diagonal in the other), so it reads as woven up close
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    cells = nt.nodes.new("ShaderNodeTexChecker")
    cells.inputs["Scale"].default_value = 90.0
    cells.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    cells.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(mapping.outputs["Vector"], cells.inputs["Vector"])
    tows = []
    for direction in ("X", "DIAGONAL"):
        wv = nt.nodes.new("ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.bands_direction = direction
        wv.wave_profile = "SIN"
        wv.inputs["Scale"].default_value = 90.0 * 3.0
        wv.inputs["Distortion"].default_value = 0.0
        nt.links.new(mapping.outputs["Vector"], wv.inputs["Vector"])
        tows.append(wv.outputs["Fac"])
    tw = nt.nodes.new("ShaderNodeMix")
    tw.data_type = "FLOAT"
    nt.links.new(cells.outputs["Fac"], tw.inputs[0])
    nt.links.new(tows[0], tw.inputs[2])
    nt.links.new(tows[1], tw.inputs[3])

    def math_node(op, a=None, b=None, clamp=False):
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = op
        node.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if hasattr(v, "is_output"):
                nt.links.new(v, node.inputs[i])
            else:
                node.inputs[i].default_value = v
        return node.outputs[0]

    weave = math_node("ADD", math_node("MULTIPLY", cells.outputs["Fac"], 0.55),     # 0..1 weave height
                      math_node("MULTIPLY", tw.outputs[0], 0.45))
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Object"], sep.inputs[0])

    def seam(axis, spacing, width=0.0017):
        f = math_node("FRACT", math_node("DIVIDE", sep.outputs[axis], spacing))
        d = math_node("MULTIPLY", math_node("MINIMUM", f, math_node("SUBTRACT", 1.0, f)), spacing)
        return math_node("SUBTRACT", 1.0, math_node("DIVIDE", d, width, clamp=True), clamp=True)

    seams = math_node("MAXIMUM", seam("X", 0.235), seam("Y", 0.29))
    base = nt.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    nt.links.new(weave, base.inputs[0])
    base.inputs[6].default_value = (*srgb("#15171A"), 1.0)
    base.inputs[7].default_value = (*srgb("#1D2024"), 1.0)
    dark = nt.nodes.new("ShaderNodeMix")
    dark.data_type = "RGBA"
    nt.links.new(seams, dark.inputs[0])
    nt.links.new(base.outputs[2], dark.inputs[6])
    dark.inputs[7].default_value = (*srgb("#050608"), 1.0)
    nt.links.new(dark.outputs[2], bsdf.inputs["Base Color"])
    rough = math_node("ADD", 0.5, math_node("MULTIPLY", weave, 0.14))
    nt.links.new(rough, bsdf.inputs["Roughness"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(math_node("SUBTRACT", math_node("MULTIPLY", weave, 0.25), seams), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Coat Weight"].default_value = 0.15
    bsdf.inputs["Coat Roughness"].default_value = 0.3
    return mat


def plain(name, hex_code, roughness, metallic=0.0):
    mat = bpy.data.materials.new(name)
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*srgb(hex_code), 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


# build ---------------------------------------------------------------------------------------
def _pane_point(f, pane, u, v, lift):
    """A point on the nose skin inside a window outline: u runs round the nose, v up the pane."""
    a0, a1, xa0, xa1, xb0, xb1 = pane
    th = math.radians(a0 + (a1 - a0) * u)
    xa = xa0 + (xb0 - xa0) * u
    xb = xa1 + (xb1 - xa1) * u
    x = xa + (xb - xa) * v
    r = float(f.radius_at(x)) + lift
    return x, r * math.sin(th), float(f.centre_z(x)) + r * math.cos(th)


# cockpit panes: angle range from the top (deg), then x at the lower and upper edge, both ends
PANES = [(10, 27, 0.262, 0.335, 0.292, 0.352), (30, 50, 0.296, 0.356, 0.326, 0.374),
         (53, 70, 0.33, 0.378, 0.36, 0.396), (73, 86, 0.364, 0.398, 0.392, 0.416)]


def windows(m, glass, frame):
    """Cockpit windows: four panes a side set a hair proud of the skin, each in a raised frame."""
    f = m.fuselage
    nu, nv = 7, 5
    gv, gf, fv, ff = [], [], [], []
    loop = ([(i / 6, 0.0) for i in range(6)] + [(1.0, i / 4) for i in range(4)]
            + [(1 - i / 6, 1.0) for i in range(6)] + [(0.0, 1 - i / 4) for i in range(4)])
    e = 0.12                                   # frame width as a fraction of the pane
    for side in (-1.0, 1.0):
        for pane in PANES:
            base = len(gv)
            for i in range(nv):
                for j in range(nu):
                    x, y, z = _pane_point(f, pane, j / (nu - 1), i / (nv - 1), 0.0010)
                    gv.append((x, side * y, z))
            for i in range(nv - 1):
                for j in range(nu - 1):
                    q = base + i * nu + j
                    gf.append((q, q + 1, q + nu + 1, q + nu))
            # frame: an inner and outer loop round the pane, raised a little more than the glass
            base = len(fv)
            n = len(loop)
            for (u, v) in loop:
                x, y, z = _pane_point(f, pane, u, v, 0.0022)
                fv.append((x, side * y, z))
            for (u, v) in loop:
                x, y, z = _pane_point(f, pane, -e + (1 + 2 * e) * u, -e + (1 + 2 * e) * v, 0.0022)
                fv.append((x, side * y, z))
            for k in range(n):
                k2 = (k + 1) % n
                ff.append((base + k, base + k2, base + n + k2, base + n + k))
    return [kmesh.make("Cockpit windows", gv, gf, glass),
            kmesh.make("Window frames", fv, ff, frame)]


def _fan(name, x, y0, zc, r_hub, r_tip, blades, mat):
    """Fan face: thin twisted blades round a hub, seen in the intake."""
    verts, faces = [], []
    for b in range(blades):
        a = 2 * math.pi * b / blades
        quad = []
        for r, twist in ((r_hub, 0.55), (r_tip, 0.22)):          # blade angle eases off outboard
            for s_ in (-1.0, 1.0):
                da = s_ * 0.07 * (r_hub / r) ** 0.3
                dx = s_ * 0.010 * twist
                th = a + da
                quad.append((x + dx, y0 + r * math.sin(th), zc + r * math.cos(th)))
        base = len(verts)
        verts += quad
        faces.append((base, base + 1, base + 3, base + 2))
    return kmesh.make(name, verts, faces, mat, smooth=False)


def nacelle(m, side, skin, dark, fan_mat):
    """Nacelle with a rounded intake lip, a short inlet duct and a fan face at its back, an
    exhaust cone and a pylon into the wing."""
    nc = m.nacelle
    w = m.wing
    le = w.le(nc.eta, side)
    lz = float(lower_surface_z(m, nc.eta, le[0] + 0.1, side))
    zc = lz - nc.drop
    x0 = le[0] - nc.ahead
    R = nc.radius
    y0 = float(le[1])
    # one profile round the lip: fan face -> inlet duct -> lip -> outer skin -> nozzle
    r_in, r_lip, depth = 0.74 * R, 0.08 * R, 0.07
    duct_x = np.linspace(x0 + depth, x0 + r_lip, 8)
    duct_r = np.full_like(duct_x, r_in)
    lip = np.linspace(-math.pi / 2, math.pi / 2, 11)[1:-1]
    lip_x = x0 + r_lip - r_lip * np.cos(lip)
    lip_r = r_in + r_lip + r_lip * np.sin(lip)
    s = np.linspace(0.0, 1.0, 36)
    out_r = R * np.where(s < 0.2, 0.9 + 0.1 * np.sin(np.clip(s / 0.2, 0, 1) * math.pi / 2),
                         1.0 - 0.32 * (np.clip((s - 0.2) / 0.8, 0, 1)) ** 1.7)
    out_r[0] = r_in + 2 * r_lip
    out_x = x0 + r_lip + s * (nc.length - r_lip)
    xs = np.concatenate([duct_x, lip_x, out_x])
    rs = np.concatenate([duct_r, lip_r, out_r])
    body = revolve(f"Nacelle {side:+.0f}", xs, rs, np.full_like(xs, zc), around=64, mat=skin, y0=y0)
    face = revolve(f"Fan disc {side:+.0f}", np.array([x0 + depth - 0.003, x0 + depth - 0.002]),
                   np.full(2, r_in * 0.99), np.full(2, zc), mat=dark, y0=y0)
    fan = _fan(f"Fan {side:+.0f}", x0 + depth - 0.012, y0, zc, 0.3 * R, 0.97 * r_in, 22, fan_mat)
    sp = np.linspace(0.0, 1.0, 12)
    spinner = revolve(f"Spinner {side:+.0f}", x0 + depth - 0.05 + 0.045 * sp,
                      0.3 * R * np.sqrt(np.clip(sp, 0, 1)), np.full(12, zc), mat=skin, y0=y0)
    ex = np.linspace(0.0, 1.0, 10)
    cone = revolve(f"Exhaust cone {side:+.0f}", x0 + nc.length + ex * 0.07,
                   R * 0.5 * (1 - ex) ** 0.8 + 0.002, np.full(10, zc), mat=dark, y0=y0)
    top = zc + R * 0.6
    stations = []
    for t in np.linspace(0.0, 1.0, 6):
        z = top + t * (lz + 0.03 - top)
        stations.append((np.array([x0 + 0.13 + 0.04 * t, le[1], z]), 0.38 - 0.06 * t, 0.07, 0.0, EX,
                         np.array([0.0, 1.0, 0.0])))
    pylon = loft(f"Pylon {side:+.0f}", stations, n=32, mat=skin)
    return [body, face, fan, spinner, cone, pylon]


def flap_fairings(m, side, skin, etas=(0.2, 0.42, 0.62)):
    """Canoe-shaped flap track fairings under the wing, running past the trailing edge."""
    w = m.wing
    out = []
    for k, eta in enumerate(etas):
        le = w.le(eta, side)
        c = float(w.chord(eta))
        xa, xb = le[0] + 0.5 * c, le[0] + 1.0 * c + 0.36 * c
        rmax = 0.015 + 0.006 * (1 - eta)
        s = np.linspace(0.0, 1.0, 28)
        rs = rmax * np.sin(np.pi * s ** 0.8) ** 0.6
        xs = xa + s * (xb - xa)
        zc = float(lower_surface_z(m, eta, le[0] + 0.7 * c, side)) - 0.45 * rmax
        out.append(revolve(f"Flap fairing {side:+.0f} {k}", xs, rs, np.full_like(xs, zc), around=24, mat=skin,
                           y0=float(le[1])))
    return out


def strut(m, mat):
    f = m.fuselage
    x = m.strut_x
    zb = float(f.centre_z(x) - f.radius_at(x)) + 0.03
    st = []
    for z in np.linspace(m.floor_z - 0.02, zb, 6):
        st.append((np.array([x - 0.05, 0.0, z]), 0.11, 0.34, 0.0, EX, np.array([0.0, 1.0, 0.0])))
    return loft("Belly strut", st, n=32, mat=mat)


def build(m=shape.MODEL):
    """All parts in the model's own frame. Returns (root empty, parts)."""
    skin = composite()
    glass = plain("Cockpit glass", "#05070B", 0.06)
    glass.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 1.0
    dark = plain("Intake dark", "#06070A", 0.55, metallic=0.4)
    steel = plain("Strut", "#202329", 0.35, metallic=0.8)
    frame = plain("Window frame", "#24272D", 0.38, metallic=0.6)
    fan_mat = plain("Fan blades", "#3A3F47", 0.32, metallic=0.85)

    f = m.fuselage
    u = np.linspace(0.0, 1.0, 180)
    xs = f.length * (0.5 - 0.5 * np.cos(math.pi * u))
    xs[0] = 0.0005
    parts = [revolve("Fuselage", xs, f.radius_at(xs), f.centre_z(xs), around=96, mat=skin)]
    parts += windows(m, glass, frame)
    for side in (-1.0, 1.0):
        parts.append(loft(f"Wing {side:+.0f}", wing_stations(m, side), n=60, mat=skin))
        parts.append(loft(f"Tailplane {side:+.0f}", surface_stations(m.tailplane, side, start=0.02), n=40, mat=skin))
        parts += nacelle(m, side, skin, dark, fan_mat)
        parts += flap_fairings(m, side, skin)
    parts.append(loft("Fin", fin_stations(m), n=40, mat=skin))
    support = strut(m, steel)
    root = bpy.data.objects.new("Model", None)
    bpy.context.scene.collection.objects.link(root)
    for p in parts:
        p.parent = root
    return root, parts, support
