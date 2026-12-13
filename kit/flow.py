"""Flow lines (MEDIA_PLAN §5). Visual effects, not solutions:

* `Joukowski`: exact potential flow round a Joukowski airfoil section. Idealised flow with
  no viscosity; not transonic, not CFD.
* `body_lines`: lines that follow the surface of any 3D body, steered by its distance
  field. An effect only.
* `vortex_lines`: spiralling filaments for wingtips.

No colour scales and no numbers: a line only carries a 0..1 glow.
"""
import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Vector

from . import loop
from . import mesh as kmesh


@dataclass
class Lines:
    """A bundle of lines, all with the same number of points."""
    pos: np.ndarray     # (lines, points, 3) positions
    speed: np.ndarray   # (lines, points) local speed relative to the free stream
    time: np.ndarray    # (lines, points) travel time from the line's start


class Joukowski:
    """A Joukowski airfoil and the exact potential flow round it.

    The circle |zeta - mu| = a maps to the airfoil through z = zeta + 1/zeta. Everything this
    class returns is in the "flow frame": chord length 1, leading edge near the origin,
    free stream along +x, and the airfoil pitched nose-up by the angle of attack."""

    def __init__(self, thickness=0.11, camber=0.035, alpha_deg=4.0, pivot=0.25):
        self.mu = complex(-thickness / 1.3, camber)
        self.a = abs(1.0 - self.mu)
        self.alpha = math.radians(alpha_deg)
        beta = math.asin(self.mu.imag / self.a)
        self.gamma = 4.0 * math.pi * self.a * math.sin(self.alpha + beta)   # Kutta condition
        ring = self.mu + self.a * np.exp(1j * np.linspace(0.0, 2.0 * math.pi, 4001))
        z = ring + 1.0 / ring
        lead = int(np.argmin(z.real))
        self.z_lead = z[lead]
        self.chord = 2.0 - z.real[lead]
        self.pivot = pivot
        self.turn = np.exp(-1j * self.alpha)

    # frames -----------------------------------------------------------------------------
    def _to_flow(self, z):
        return ((z - self.z_lead) / self.chord - self.pivot) * self.turn + self.pivot

    def _from_flow(self, p):
        return ((p - self.pivot) / self.turn + self.pivot) * self.chord + self.z_lead

    def _to_circle(self, z):
        root = np.sqrt(z * z - 4.0 + 0j)
        one, two = (z + root) / 2.0, (z - root) / 2.0
        return np.where(np.abs(one - self.mu) >= np.abs(two - self.mu), one, two)

    # geometry ---------------------------------------------------------------------------
    def surface(self, n=200):
        """The section as `n` complex points (x + i z), from the trailing edge over the
        upper surface, round the nose and back along the lower surface."""
        theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        zeta = self.mu + self.a * np.exp(1j * theta)
        return self._to_flow(zeta + 1.0 / zeta)

    # flow -------------------------------------------------------------------------------
    def _velocity(self, zeta):
        """Complex velocity in the airfoil plane (unit free stream) at circle-plane `zeta`."""
        d = zeta - self.mu
        dw = (np.exp(-1j * self.alpha) - self.a ** 2 * np.exp(1j * self.alpha) / d ** 2
              + 1j * self.gamma / (2.0 * math.pi * d))
        dz = 1.0 - 1.0 / zeta ** 2
        dz = np.where(np.abs(dz) < 1e-6, 1e-6, dz)
        return np.conj(dw / dz), dz

    def _march(self, zeta):
        """d(zeta) per unit distance travelled in the airfoil plane, and the local speed."""
        v, dz = self._velocity(zeta)
        speed = np.abs(v)
        step = v / np.maximum(speed, 1e-9) / dz
        size = np.abs(step)
        return np.where(size > 4.0, step * 4.0 / np.maximum(size, 1e-9), step), speed

    def streamlines(self, seeds, steps, step):
        """Follow the flow from complex `seeds` (flow frame) for `steps` steps of length
        `step` (chords; a number or one value per seed). Returns positions (complex), speed
        and travel time, each shaped (seeds, steps + 1)."""
        seeds = np.asarray(seeds, dtype=complex)
        h = np.broadcast_to(np.asarray(step, dtype=float), seeds.shape) * self.chord
        zeta = self._to_circle(self._from_flow(seeds))
        pos = np.empty((seeds.size, steps + 1), dtype=complex)
        speed = np.empty((seeds.size, steps + 1))
        time = np.zeros((seeds.size, steps + 1))
        for i in range(steps + 1):
            pos[:, i] = self._to_flow(zeta + 1.0 / zeta)
            k1, q = self._march(zeta)
            speed[:, i] = q
            if i == steps:
                break
            k2, _ = self._march(zeta + 0.5 * h * k1)
            k3, _ = self._march(zeta + 0.5 * h * k2)
            k4, _ = self._march(zeta + h * k3)
            zeta = zeta + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            d = zeta - self.mu                       # keep round-off from crossing the surface
            r = np.abs(d)
            zeta = np.where(r < self.a * 1.0005, self.mu + d / np.maximum(r, 1e-9) * self.a * 1.0005, zeta)
            time[:, i + 1] = time[:, i] + h / self.chord / np.maximum(q, 0.08)
        return pos, speed, time


def wing_lines(planform, section, count=1200, lead=3.0, length=10.0, step=0.03,
               spread=0.45, span=(-0.2, None), beyond_tip=0.9, jitter=0.8, seed=1):
    """Lines round a wing built from `section`: each line lies in a streamwise plane and is the
    exact section flow there, scaled by the local chord. Every line starts about `lead` ahead of
    its own leading edge. Past the tip the lines relax to the free stream."""
    rng = np.random.default_rng(seed)
    b = planform.semi_span
    along = rng.uniform(span[0], (span[1] if span[1] is not None else b + beyond_tip), count)
    y = along * planform.side
    c = planform.chord(y)
    near = rng.normal(0.0, spread * 0.3, count)
    wide = rng.uniform(-spread, spread, count)
    z0 = np.where(rng.random(count) < 0.75, near, wide) * planform.root_chord
    x_start = planform.le_x(y) - lead - rng.uniform(0.0, jitter, count)
    seeds = (x_start - planform.le_x(y)) / c + 1j * (z0 / c)
    steps = int(round(length / step))
    p, speed, time = section.streamlines(seeds, steps, step / c)

    x = planform.le_x(y)[:, None] + c[:, None] * p.real
    z = planform.z(y)[:, None] + c[:, None] * p.imag
    s = np.arange(steps + 1) * step
    past = np.clip((along - b) / max(beyond_tip, 1e-6), 0.0, 1.0)
    keep = (np.cos(np.pi * past) * 0.5 + 0.5)[:, None]
    straight = x_start[:, None] + s[None, :]
    x = straight + keep * (x - straight)
    z = (planform.z(y) + z0)[:, None] + keep * (z - (planform.z(y) + z0)[:, None])
    speed = 1.0 + keep * (speed - 1.0)
    pos = np.stack([x, np.broadcast_to(y[:, None], x.shape), z], axis=-1)
    return Lines(pos, speed, time * c[:, None])


def subset(lines, keep):
    """The lines selected by a boolean mask or index array."""
    return Lines(lines.pos[keep], lines.speed[keep], lines.time[keep])


def clear_of(objects, lines, clearance=0.01):
    """Mask of the lines that never touch or enter the objects: every point stays at least
    `clearance` outside the surface, so lines pass over and under, never through."""
    tree = kmesh.tree(objects)
    keep = np.ones(lines.pos.shape[0], dtype=bool)
    for li, line in enumerate(lines.pos):
        for p in line:
            p = Vector(p)
            hit, normal, _, dist = tree.find_nearest(p, clearance * 6.0)
            if hit is not None and (dist < clearance or (p - hit).dot(normal) < 0.0):
                keep[li] = False
                break
    return keep


def emphasis(objects, lines, near=0.08, far=1.2, dim=0.3, upper=1.8, upper_reach=0.4):
    """Per-point brightness factor: lines fade towards `dim` as they get further from the
    objects, and are brighter (up to `upper`) just over the upper surface."""
    tree = kmesh.tree(objects)
    flat = lines.pos.reshape(-1, 3)
    factor = np.empty(len(flat))
    for i, p in enumerate(flat):
        p = Vector(p)
        hit, normal, _, dist = tree.find_nearest(p)
        t = float(loop.ease((dist - near) / (far - near)))
        w = 1.0 - (1.0 - dim) * t
        if normal.z > 0.3 and (p - hit).dot(normal) > 0.0:
            w *= 1.0 + (upper - 1.0) * (1.0 - float(loop.ease(dist / upper_reach)))
        factor[i] = w
    return factor.reshape(lines.pos.shape[:2])


def body_lines(objects, seeds, direction=(1.0, 0.0, 0.0), length=10.0, step=0.04,
               reach=0.5, skin=0.02, floor_z=None, turn=0.35, cling=0.0):
    """Lines that flow round any 3D body. The body's distance field steers them: within `reach`
    of the surface the part of the motion that points into the body is removed, so lines
    slide along the surface and carry on behind it. With `cling` > 0, lines near the surface
    are also drawn towards it, so they follow a curved roof down the rear instead of leaving
    it. A visual effect, not a flow solution."""
    tree = kmesh.tree(objects)
    u = Vector(direction).normalized()
    steps = int(round(length / step))
    seeds = np.asarray(seeds, dtype=float)
    pos = np.empty((len(seeds), steps + 1, 3))
    speed = np.ones((len(seeds), steps + 1))
    lift = Vector((0.0, 0.0, 1.0))
    for li, seed in enumerate(seeds):
        p, heading = Vector(seed), u.copy()
        for i in range(steps + 1):
            pos[li, i] = p
            hit, normal, _, dist = tree.find_nearest(p)
            v = u.copy()
            if hit is not None and dist < reach:
                n = (p - hit)
                inside = n.dot(normal) < 0.0
                n = (-n if inside else n).normalized() if dist > 1e-7 else normal
                d = -dist if inside else dist
                w = 1.0 - min(max(d / reach, 0.0), 1.0)
                w = w * w * (3.0 - 2.0 * w)
                v -= n * (v.dot(n) * w)
                if v.length < 0.5:                      # head-on: slide up and over
                    v += (lift - n * lift.dot(n)) * (0.5 - v.length)
                if d < skin:
                    v += n * (skin - d) / skin
                elif cling > 0.0:
                    v -= n * cling * w * min((d - skin) / reach, 1.0)
            if floor_z is not None and p.z < floor_z + skin:
                v.z = max(v.z, (floor_z + skin - p.z) / skin)
            q = v.length
            speed[li, i] = min(q, 1.5)
            if q > 1e-6:                                # turn gently, so lines stay smooth
                heading = (heading * (1.0 - turn) + (v / q) * turn).normalized()
            p = p + heading * step
    time = np.concatenate([np.zeros((len(seeds), 1)),
                           np.cumsum(step / np.maximum(speed[:, :-1], 0.15), axis=1)], axis=1)
    return Lines(pos, speed, time)


def seed_plane(count, x, y_range, z_range, seed=1):
    """Random seed points on a plane across the stream, for `body_lines`."""
    rng = np.random.default_rng(seed)
    return np.stack([np.full(count, float(x)), rng.uniform(*y_range, count), rng.uniform(*z_range, count)], axis=1)


def vortex_lines(origin, count=28, length=6.0, step=0.04, r_start=0.015, r_end=0.22,
                 turns=2.5, sink=0.12, side=1.0, seed=3):
    """Spiralling filaments trailing from a wingtip at `origin`, along +x."""
    rng = np.random.default_rng(seed)
    s = np.arange(int(round(length / step)) + 1) * step
    t = s / length
    radius = (r_start + (r_end - r_start) * np.sqrt(t))[None, :] * rng.uniform(0.35, 1.0, count)[:, None]
    angle = rng.uniform(0.0, 2.0 * math.pi, count)[:, None] + side * 2.0 * math.pi * turns * (1.0 - np.exp(-2.2 * t))[None, :]
    o = np.asarray(origin, dtype=float)
    pos = np.stack([o[0] + np.broadcast_to(s, radius.shape),
                    o[1] + radius * np.cos(angle),
                    o[2] + radius * np.sin(angle) - sink * (t ** 1.5)[None, :] * length * 0.1], axis=-1)
    return Lines(pos, np.ones(radius.shape), np.broadcast_to(s, radius.shape).copy())


def glow(lines, ph=0.0, period=3.0, cycles=2, base=0.12, head=0.3, tail=0.3, gain=1.0, seed=7):
    """The 0..1 glow of every point: lines fade in at their start and out at their end, shine
    brighter where the flow is faster, and carry light pulses that travel with the flow. The
    pulses repeat exactly once the loop phase `ph` goes from 0 to 1."""
    n = lines.pos.shape[1]
    t = np.linspace(0.0, 1.0, n)[None, :]
    envelope = loop.ease(t / head) * loop.ease((1.0 - t) / tail)
    offset = np.random.default_rng(seed).random((lines.pos.shape[0], 1))
    pulses = loop.travelling(lines.time, ph, period, cycles, offset, width=0.4)
    fast = np.clip(lines.speed, 0.35, 1.7) ** 2 / 1.7
    weight = np.random.default_rng(seed + 1).uniform(0.45, 1.0, (lines.pos.shape[0], 1))
    return np.clip(gain * envelope * (base + (1.0 - base) * pulses) * fast * weight, 0.0, 1.0)


def build(scene, name, lines, glow_values, material, radius=0.0025, width=None):
    """Turn lines into thin renderable tubes that carry their glow. `width` (0..1 per point)
    thins lines further, e.g. far from the subject."""
    count, n, _ = lines.pos.shape
    data = bpy.data.hair_curves.new(name)
    data.add_curves([n] * count)
    data.attributes["position"].data.foreach_set("vector", lines.pos.astype(np.float32).ravel())
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    obj.visible_shadow = False
    scene.collection.objects.link(obj)
    refresh(obj, glow_values, radius, width)
    return obj


def refresh(obj, glow_values, radius=0.0025, width=None):
    """Set the glow (and the radius that follows it) of lines made by `build`: call it on
    every frame of a film."""
    data = obj.data
    glow_values = np.asarray(glow_values, dtype=float)
    r = radius * (0.35 + 0.65 * np.clip(glow_values, 0.0, 1.0))
    if width is not None:
        r = r * width
    size = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    size.data.foreach_set("value", r.astype(np.float32).ravel())
    g = data.attributes.get("glow") or data.attributes.new("glow", "FLOAT", "POINT")
    g.data.foreach_set("value", glow_values.astype(np.float32).ravel())
