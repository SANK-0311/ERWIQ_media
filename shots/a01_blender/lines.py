"""A-01: the smoke lines, computed (no bpy here).

1. Solve the vortex lattice with the fuselage in the stream and let the wake roll up (flow.py).
2. Seed a sparse rake upstream for the far field, and lines through chosen points close to the
   body (round the nose, over and under the wing ahead of it, along the flank), traced back to
   the rake plane and on downstream through the computed velocity field (RK4).
3. Seed a tight ring just outboard of each tip, traced back to the rake and on, so the lines
   from under the wing roll round the tip into the vortex, plus a thin bundle on each core.

Flow is solved in the model's frame, where the stream comes in at the angle of attack. The
tunnel frame has the stream along +x and the model pitched nose-up by alpha about the top of
its support strut. Everything returned is in the tunnel frame.

    python shots/a01_blender/lines.py      # writes renders/a01/lines.npz
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flow  # noqa: E402
import shape  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(ROOT, "renders", "a01", "lines.npz")

RAKE_X = -1.1                       # tunnel frame
RAKE_Y = (-2.1, 2.1)
RAKE_Z = (-0.55, 0.66)
RAKE_COLS, RAKE_ROWS = 9, 3         # sparse far field; most lines are seeded near the body
CLEAR = 0.45                        # far-field rake lines start at least this far from the model
POINTS = 260                        # points kept per line after resampling


def pivot(m=shape.MODEL):
    f = m.fuselage
    x = m.strut_x
    return np.array([x, 0.0, float(f.centre_z(x) - f.radius_at(x))])


def rotation(m=shape.MODEL):
    """Body frame -> tunnel frame rotation (nose-up pitch by alpha)."""
    a = math.radians(m.alpha_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def to_tunnel(p, m=shape.MODEL):
    piv = pivot(m)
    return (p - piv) @ rotation(m).T + piv


def to_body(p, m=shape.MODEL):
    piv = pivot(m)
    return (p - piv) @ rotation(m) + piv


def resample(line, n=POINTS):
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, line[:, k]) for k in range(3)], -1)


class Backwards:
    """The same field with the flow reversed, to trace a line upstream."""

    def __init__(self, wing):
        self.wing, self.m = wing, wing.m

    def velocity(self, p):
        return -self.wing.velocity(p)


def rake_seeds():
    rows = []
    for j, z in enumerate(np.linspace(*RAKE_Z, RAKE_ROWS)):
        ys = np.linspace(*RAKE_Y, RAKE_COLS)
        ys = ys + (0.5 if j % 2 else 0.0) * (ys[1] - ys[0])     # stagger rows: even cover from above
        rows.append(np.stack([np.full(RAKE_COLS, RAKE_X), ys, np.full(RAKE_COLS, z)], -1))
    p = np.concatenate(rows)
    m = shape.MODEL
    span = m.wing.semi_span + 0.1
    near = (np.abs(p[:, 1]) < span + CLEAR) & (np.abs(p[:, 2] + 0.02) < 0.16 + CLEAR * 0.5)
    near |= (np.abs(p[:, 1]) < 0.45) & (p[:, 2] < 0.8)
    return p[~near]


def near_body_points(m=shape.MODEL):
    """Points the near-body lines must pass through (body frame): beside and under the nose so
    the stream parts round it, above and below the wing ahead of its leading edge, and along the
    fuselage flank. Lines are traced back to the rake from here and on downstream."""
    f, w = m.fuselage, m.wing
    pts = []
    for ang in (100.0, 145.0, 180.0, 215.0, 260.0):           # degrees from the top, round the nose
        a = math.radians(ang)
        r = 0.07
        pts.append((-0.05, r * math.sin(a), float(f.centre_z(0.0)) + r * math.cos(a)))
    for side in (-1.0, 1.0):
        for eta in (0.32, 0.58, 0.8):
            le = w.le(eta, side)
            c = float(w.chord(eta))
            pts.append(le + np.array([-0.18 * c, 0.0, 0.05]))       # over the wing
            pts.append(le + np.array([-0.18 * c, 0.0, -0.06]))      # under it
        x = 0.75
        r = float(f.radius_at(x)) + 0.05
        pts.append((x, side * r, float(f.centre_z(x)) + 0.02))       # along the flank
    return np.array(pts)


def tip_ring(m, side, radius=0.024, count=8):
    """A tight ring just outboard of the wingtip at mid-chord (body frame): the lower half rolls
    up round the tip into the vortex."""
    w = m.wing
    le = w.le(1.0, side)
    c = float(w.chord(1.0))
    centre = le + np.array([0.5 * c, side * 0.055, -0.02])
    ang = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([np.full(count, centre[0]), centre[1] + radius * np.cos(ang), centre[2] + radius * np.sin(ang)], -1)


def vortex_seeds(wing, side, radii=(0.012, 0.024), per_ring=3):
    """Small rings round the tip-vortex core, just behind the winglet trailing edge (body frame)."""
    line = 0 if side < 0 else wing.ns
    c = wing.wake[line, 3]
    out = []
    for r_i, r in enumerate(radii):
        ang = np.linspace(0, 2 * np.pi, per_ring, endpoint=False) + r_i * np.pi / per_ring
        out.append(np.stack([np.full(per_ring, c[0]), c[1] + r * np.cos(ang), c[2] + r * np.sin(ang)], -1))
    return np.concatenate(out)


def compute():
    t0 = time.time()
    m = shape.MODEL
    # fine near wake and a vortex core of about an eighth of the winglet tip chord, relaxed until
    # the tip roll-up settles
    wing = flow.Wing(m, wake_core=0.02, wake_cap=0.06)
    wing.relax(iterations=12, blend=0.5)
    t1 = time.time()
    # far-field rake: seeds in the tunnel frame, traced in the body frame
    seeds = to_body(rake_seeds(), m)
    rake = flow.trace(wing, seeds, length=8.5, step=0.012)
    rake = np.array([resample(to_tunnel(l, m)) for l in rake])
    back = Backwards(wing)

    def through(points, ahead=6.0, step=0.006):
        """Lines through given points: traced back to the rake plane, then on downstream."""
        B = flow.trace(back, points, length=4.5, step=0.01)
        F = flow.trace(wing, points, length=ahead, step=step)
        out = []
        for b, f in zip(B, F):
            whole = to_tunnel(np.concatenate([b[::-1], f[1:]]), m)
            out.append(resample(whole[whole[:, 0] >= RAKE_X]))
        return out

    body = np.array(through(near_body_points(m), ahead=8.0, step=0.01))
    # tip vortices: a ring just outboard of each tip, and a thin bundle on the vortex core
    tip, vort = [], []
    for side in (-1.0, 1.0):
        tip += through(tip_ring(m, side), step=0.004)
        L = flow.trace(wing, vortex_seeds(wing, side), length=6.0, step=0.004)
        vort += [resample(to_tunnel(l, m)) for l in L]
    t2 = time.time()
    data = dict(rake=rake, body=body, vortex=np.array(vort), tip=np.array(tip),
                wake_left=to_tunnel(wing.wake[0], m), wake_right=to_tunnel(wing.wake[wing.ns], m),
                core_left=to_tunnel(flow.tip_vortex_core(wing, -1.0), m),
                core_right=to_tunnel(flow.tip_vortex_core(wing, 1.0), m),
                solve_seconds=t1 - t0, trace_seconds=t2 - t1)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **data)
    print(f"[lines] solve {t1 - t0:.1f} s, trace {t2 - t1:.1f} s, {len(rake)} rake, {len(body)} body, {len(vort)} vortex, {len(tip)} tip")
    return data


def load(recompute=False):
    if recompute or not os.path.exists(CACHE):
        return compute()
    d = np.load(CACHE)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    compute()
