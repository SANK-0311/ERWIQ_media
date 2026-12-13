"""A-01: the smoke lines, computed (no bpy here).

1. Solve the vortex lattice with the fuselage in the stream and let the wake roll up (flow.py).
2. Seed a rake upstream of the model, in the tunnel frame (horizontal stream), staggered so the
   lines fill the space above, below and beside the model evenly, and trace each line through
   the computed velocity field (RK4).
3. Seed two thin bundles round each tip-vortex core just behind the winglet trailing edge, and a
   few lines that reach the tip from under the wing (traced backwards to the rake, then
   forwards), so the roll-up from the lower surface round the tip shows.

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
RAKE_COLS, RAKE_ROWS = 19, 5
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
    return np.concatenate(rows)


def vortex_seeds(wing, side, radii=(0.01, 0.02, 0.032), per_ring=3):
    """Small rings round the tip-vortex core, just behind the winglet trailing edge (body frame)."""
    line = 0 if side < 0 else wing.ns
    c = wing.wake[line, 3]
    out = []
    for r_i, r in enumerate(radii):
        ang = np.linspace(0, 2 * np.pi, per_ring, endpoint=False) + r_i * np.pi / per_ring
        out.append(np.stack([np.full(per_ring, c[0]), c[1] + r * np.cos(ang), c[2] + r * np.sin(ang)], -1))
    return np.concatenate(out)


def under_tip_seeds(m, side, count=4):
    """Points just under the wing near the tip, a little behind the leading edge (body frame)."""
    w = m.wing
    out = []
    for k, eta in enumerate(np.linspace(0.86, 0.97, count)):
        le = w.le(eta, side)
        c = float(w.chord(eta))
        out.append(le + np.array([0.25 * c, 0.0, -0.035 - 0.012 * k]))
    return np.array(out)


def compute():
    t0 = time.time()
    m = shape.MODEL
    # fine near wake and a vortex core of about an eighth of the winglet tip chord, relaxed until
    # the tip roll-up settles
    wing = flow.Wing(m, wake_core=0.02, wake_cap=0.06)
    wing.relax(iterations=12, blend=0.5)
    t1 = time.time()
    # rake: seeds in the tunnel frame, traced in the body frame
    seeds = to_body(rake_seeds(), m)
    rake = flow.trace(wing, seeds, length=8.5, step=0.012)
    rake = np.array([resample(to_tunnel(l, m)) for l in rake])
    # tip vortex bundles
    vort = []
    for side in (-1.0, 1.0):
        L = flow.trace(wing, vortex_seeds(wing, side), length=6.0, step=0.004)
        vort += [resample(to_tunnel(l, m)) for l in L]
    # under-tip lines: back to the rake plane, then on round the tip
    back = Backwards(wing)
    tip = []
    for side in (-1.0, 1.0):
        s = under_tip_seeds(m, side)
        B = flow.trace(back, s, length=4.0, step=0.01)
        F = flow.trace(wing, s, length=6.0, step=0.006)
        for b, f in zip(B, F):
            whole = to_tunnel(np.concatenate([b[::-1], f[1:]]), m)
            whole = whole[whole[:, 0] >= RAKE_X]
            tip.append(resample(whole))
    t2 = time.time()
    data = dict(rake=rake, vortex=np.array(vort), tip=np.array(tip),
                wake_left=to_tunnel(wing.wake[0], m), wake_right=to_tunnel(wing.wake[wing.ns], m),
                core_left=to_tunnel(flow.tip_vortex_core(wing, -1.0), m),
                core_right=to_tunnel(flow.tip_vortex_core(wing, 1.0), m),
                solve_seconds=t1 - t0, trace_seconds=t2 - t1)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **data)
    print(f"[lines] solve {t1 - t0:.1f} s, trace {t2 - t1:.1f} s, {len(rake)} rake, {len(vort)} vortex, {len(tip)} tip")
    return data


def load(recompute=False):
    if recompute or not os.path.exists(CACHE):
        return compute()
    d = np.load(CACHE)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    compute()
