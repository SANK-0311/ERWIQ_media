"""A-01: the flow round the transport model, computed (not drawn).

    fuselage   slender-body potential flow: a line of point sources for the axial flow
               (strength from the rate of change of the cross-section area) and a line of
               point doublets for the cross flow at the angle of attack
    wing       vortex-lattice model on the camber surface, wing and winglets as one lattice from
               tip to tip (carried through the body); the body's own velocity is in the boundary
               condition, so the wing sees the body's upwash
    wake       trailing vortex lines from the trailing edge, relaxed a few times so they move with
               the local flow: the sheet rolls up into the tip vortices
    lines      streamlines from a rake upstream (RK4, steps of fixed length); a streamline that
               reaches the body surface is pushed back out to it

Vortex segments carry a small core (velocity stays finite near a filament). Units: U = 1, metres.
"""
import math

import numpy as np
from numba import njit, prange

import shape

FOUR_PI = 4.0 * math.pi


def freestream(m=shape.MODEL):
    a = math.radians(m.alpha_deg)
    return np.array([math.cos(a), 0.0, math.sin(a)])


# fuselage --------------------------------------------------------------------------------
def body_singularities(m=shape.MODEL, n=260):
    f = m.fuselage
    u = freestream(m)
    edges = np.linspace(0.0, f.length, n + 1)
    xc = 0.5 * (edges[:-1] + edges[1:])
    area = math.pi * f.radius_at(edges) ** 2
    sources = u[0] * np.diff(area)                       # volume rate of each source
    doublets = 2.0 * math.pi * u[2] * f.radius_at(xc) ** 2 * np.diff(edges)   # 2 pi V R^2 per length
    pos = np.stack([xc, np.zeros_like(xc), f.centre_z(xc)], -1)
    return pos, sources, doublets


def body_velocity(p, sing):
    pos, src, dbl = sing
    return _body(np.ascontiguousarray(p, dtype=np.float64), pos, src, dbl)


@njit(parallel=True, fastmath=True, cache=True)
def _body(p, pos, src, dbl):
    out = np.zeros_like(p)
    for i in prange(p.shape[0]):
        vx = vy = vz = 0.0
        for k in range(pos.shape[0]):
            rx, ry, rz = p[i, 0] - pos[k, 0], p[i, 1] - pos[k, 1], p[i, 2] - pos[k, 2]
            d2 = rx * rx + ry * ry + rz * rz + 1e-6
            d = math.sqrt(d2)
            s = src[k] / (FOUR_PI * d2 * d)                     # point source
            vx += s * rx
            vy += s * ry
            vz += s * rz
            m = dbl[k] / FOUR_PI                                # point doublet along +z
            t = 3.0 * rz / (d2 * d2 * d)
            vx -= m * t * rx
            vy -= m * t * ry
            vz += m * (1.0 / (d2 * d) - t * rz)
        out[i, 0], out[i, 1], out[i, 2] = vx, vy, vz
    return out


# vortex segments ------------------------------------------------------------------------------
def segment_velocity(p, a, b, gamma, core):
    """Velocity at points p (N,3) from straight vortex segments a->b with circulation gamma."""
    return _segments(np.ascontiguousarray(p, dtype=np.float64), np.ascontiguousarray(a, dtype=np.float64),
                     np.ascontiguousarray(b, dtype=np.float64), np.asarray(gamma, dtype=np.float64),
                     np.asarray(core, dtype=np.float64))


@njit(parallel=True, fastmath=True, cache=True)
def _segments(p, a, b, gamma, core):
    out = np.zeros_like(p)
    for i in prange(p.shape[0]):
        vx = vy = vz = 0.0
        for k in range(a.shape[0]):
            x0, y0, z0 = b[k, 0] - a[k, 0], b[k, 1] - a[k, 1], b[k, 2] - a[k, 2]
            x1, y1, z1 = p[i, 0] - a[k, 0], p[i, 1] - a[k, 1], p[i, 2] - a[k, 2]
            x2, y2, z2 = p[i, 0] - b[k, 0], p[i, 1] - b[k, 1], p[i, 2] - b[k, 2]
            cx, cy, cz = y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2
            n1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1) + 1e-9
            n2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2) + 1e-9
            kk = (x0 * x1 + y0 * y1 + z0 * z1) / n1 - (x0 * x2 + y0 * y2 + z0 * z2) / n2
            den = cx * cx + cy * cy + cz * cz + core[k] * core[k] * (x0 * x0 + y0 * y0 + z0 * z0)
            f = gamma[k] / FOUR_PI * kk / den
            vx += f * cx
            vy += f * cy
            vz += f * cz
        out[i, 0], out[i, 1], out[i, 2] = vx, vy, vz
    return out


# lattice ----------------------------------------------------------------------------------
def lattice(m=shape.MODEL, n_span=20, n_let=4, n_chord=5):
    """Nodes (n_chord+1, n_cols, 3) on the camber surface from the left winglet tip to the right."""
    w = m.wing
    eta = 1.0 - (1.0 - np.linspace(0.0, 1.0, n_span + 1)) ** 1.5      # finer towards the tip
    tl = np.linspace(0.0, 1.0, n_let + 1)[1:]
    xc = np.linspace(0.0, 1.0, n_chord + 1)

    def column(le, c, camber, lift_dir):
        return le[None] + np.outer(xc * c, [1.0, 0.0, 0.0]) + np.outer(shape.camber_line(xc, camber) * c, lift_dir)

    cols = []
    for side in (-1.0, 1.0):
        half = []
        for e in eta:
            half.append(column(w.le(e, side), float(w.chord(e)), w.camber, np.array([0.0, 0.0, 1.0])))
        for t in tl:
            half.append(column(shape.winglet_le(t, m, side), float(shape.winglet_chord(t, m)), 0.0,
                               np.array([0.0, 0.0, 1.0])))
        cols.append(half)
    left = cols[0][::-1]                 # left tip ... root
    right = cols[1][1:]                  # root shared
    return np.stack(left + right, axis=1)


class Wing:
    def __init__(self, m=shape.MODEL, core=0.012, wake_core=0.035, wake_len=10.0, wake_cap=0.18):
        self.m = m
        self.u = freestream(m)
        self.body = body_singularities(m)
        P = lattice(m)
        self.P = P
        nc, ns = P.shape[0] - 1, P.shape[1] - 1
        self.nc, self.ns = nc, ns
        R = P.copy()
        R[:-1] = P[:-1] + 0.25 * (P[1:] - P[:-1])
        R[-1] = P[-1] + 0.25 * (P[-1] - P[-2])
        self.R = R
        a = P[:-1] + 0.75 * (P[1:] - P[:-1])
        self.cp = 0.5 * (a[:, :-1] + a[:, 1:]).reshape(-1, 3)
        d1 = R[1:, 1:] - R[:-1, :-1]
        d2 = R[:-1, 1:] - R[1:, :-1]
        n = np.cross(d1, d2).reshape(-1, 3)
        self.n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        self.core, self.wake_core = core, wake_core
        # wake lines from each trailing-edge ring corner, spacing growing downstream
        h = np.minimum(0.015 * 1.06 ** np.arange(1000), wake_cap)
        s = np.concatenate([[0.0], np.cumsum(h)])
        s = s[s <= wake_len]
        self.ws = s
        te = R[-1]
        self.wake = te[:, None, :] + s[None, :, None] * self.u[None, None]
        self.gamma = np.zeros(nc * ns)

    # segments of the bound rings (unit strength per panel), panel index for each
    def ring_segments(self):
        R, nc, ns = self.R, self.nc, self.ns
        a, b, idx = [], [], []
        for i in range(nc):
            for j in range(ns):
                k = i * ns + j
                c = [R[i, j], R[i, j + 1], R[i + 1, j + 1], R[i + 1, j]]
                last = i == nc - 1
                for q in range(4):
                    if last and q == 2:          # trailing edge: cancelled by the wake ring
                        continue
                    a.append(c[q])
                    b.append(c[(q + 1) % 4])
                    idx.append(k)
        return np.array(a), np.array(b), np.array(idx)

    def wake_segments(self):
        """Wake segments, each tied to the trailing-edge panel strips on either side."""
        W = self.wake
        ns = self.ns
        a = W[:, :-1].reshape(-1, 3)
        b = W[:, 1:].reshape(-1, 3)
        line = np.repeat(np.arange(ns + 1), W.shape[1] - 1)
        return a, b, line

    def wake_strength(self):
        te = self.gamma.reshape(self.nc, self.ns)[-1]
        g = np.zeros(self.ns + 1)
        g[:-1] += -te          # strip j traverses line j upstream
        g[1:] += te            # and line j+1 downstream
        return g

    def solve(self):
        a, b, idx = self.ring_segments()
        wa, wb, line = self.wake_segments()
        npan = self.nc * self.ns
        A = np.zeros((len(self.cp), npan))
        # influence: one panel at a time would be slow; do it by panel groups
        for k in range(npan):
            sel = idx == k
            v = segment_velocity(self.cp, a[sel], b[sel], np.ones(sel.sum()), np.full(sel.sum(), self.core))
            i, j = divmod(k, self.ns)
            if i == self.nc - 1:
                for ln, sgn in ((j, -1.0), (j + 1, 1.0)):
                    s2 = line == ln
                    v += segment_velocity(self.cp, wa[s2], wb[s2], np.full(s2.sum(), sgn),
                                          np.full(s2.sum(), self.wake_core))
            A[:, k] = (v * self.n).sum(-1)
        # inside the body (the wing carried through it) the body's own singular field means
        # nothing, so those panels see the free stream only
        f = self.m.fuselage
        inside = np.hypot(self.cp[:, 1], self.cp[:, 2] - f.centre_z(self.cp[:, 0])) < f.radius_at(self.cp[:, 0])
        vb = body_velocity(self.cp, self.body)
        vb[inside] = 0.0
        rhs = -((self.u[None] + vb) * self.n).sum(-1)
        self.gamma = np.linalg.solve(A, rhs)
        return self.gamma

    def segments(self):
        a, b, idx = self.ring_segments()
        wa, wb, line = self.wake_segments()
        g = self.wake_strength()
        return (np.concatenate([a, wa]), np.concatenate([b, wb]),
                np.concatenate([self.gamma[idx], g[line]]),
                np.concatenate([np.full(len(a), self.core), np.full(len(wa), self.wake_core)]))

    def velocity(self, p):
        a, b, g, c = self._segs
        return self.u[None] + body_velocity(p, self.body) + segment_velocity(p, a, b, g, c)

    def relax(self, iterations=5, blend=0.5):
        for _ in range(iterations):
            self.solve()
            self._segs = self.segments()
            W = self.wake
            v = self.velocity(W.reshape(-1, 3)).reshape(W.shape)
            d = v / np.linalg.norm(v, axis=-1, keepdims=True)
            step = np.diff(self.ws)
            new = W.copy()
            for k in range(len(step)):
                new[:, k + 1] = new[:, k] + step[k] * d[:, k]
            self.wake = (1 - blend) * W + blend * new
            self.wake[:, 0] = self.R[-1]
        self.solve()
        self._segs = self.segments()


# streamlines --------------------------------------------------------------------------------------
def push_out_of_body(p, m=shape.MODEL, skin=0.012):
    f = m.fuselage
    x = p[:, 0]
    r_body = f.radius_at(x)
    inside = r_body > 0
    dy, dz = p[:, 1], p[:, 2] - f.centre_z(x)
    rho = np.sqrt(dy ** 2 + dz ** 2) + 1e-9
    need = inside & (rho < r_body + skin)
    scale = np.where(need, (r_body + skin) / rho, 1.0)
    q = p.copy()
    q[:, 1] = dy * scale
    q[:, 2] = f.centre_z(x) + dz * scale
    return q


def trace(wing, seeds, length=9.0, step=0.012, x_end=8.0):
    """Streamlines from all seeds at once. Returns (lines, n_points, steps)."""
    n = int(length / step)
    p = seeds.astype(float).copy()
    out = np.empty((len(p), n + 1, 3))
    out[:, 0] = p

    def unit(q):
        v = wing.velocity(q)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    for k in range(n):
        k1 = unit(p)
        k2 = unit(p + 0.5 * step * k1)
        k3 = unit(p + 0.5 * step * k2)
        k4 = unit(p + step * k3)
        p = p + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        p = push_out_of_body(p, wing.m)
        out[:, k + 1] = p
    return out


def tip_vortex_core(wing, side=-1.0):
    """The rolled-up tip vortex: the centroid of the outer wake lines, weighted by strength."""
    g = wing.wake_strength()
    ns = wing.ns
    half = slice(0, ns // 2) if side < 0 else slice(ns // 2 + 1, ns + 1)
    w = np.abs(g[half])
    W = wing.wake[half]
    return (W * w[:, None, None]).sum(0) / w.sum()
