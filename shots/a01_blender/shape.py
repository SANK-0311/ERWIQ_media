"""A-01: a generic twin-engine swept-wing transport research model (no real type).

Numbers only, no Blender: the flow model and the mesh both read the shape from here.
Axes: x downstream (nose at x = 0), y to starboard, z up. Metres, at tunnel-model scale."""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Fuselage:
    length: float = 3.0
    radius: float = 0.165
    nose: float = 0.48           # nose length
    tail_start: float = 2.05     # where the tail cone begins
    tail_radius: float = 0.022   # radius at the very end
    upsweep: float = 0.10        # how far the tail cone's centre rises

    def radius_at(self, x):
        x = np.asarray(x, dtype=float)
        t = np.clip(x / self.nose, 0.0, 1.0)
        nose = self.radius * (1.0 - (1.0 - t) ** 2.4) ** 0.5
        u = np.clip((x - self.tail_start) / (self.length - self.tail_start), 0.0, 1.0)
        cone = self.tail_radius + (self.radius - self.tail_radius) * (1.0 - u ** 1.6) ** 1.2
        r = np.where(x < self.nose, nose, np.where(x > self.tail_start, cone, self.radius))
        return np.where((x < 0) | (x > self.length), 0.0, r)

    def centre_z(self, x):
        u = np.clip((np.asarray(x, dtype=float) - self.tail_start) / (self.length - self.tail_start), 0.0, 1.0)
        return self.upsweep * u ** 1.8


@dataclass(frozen=True)
class Surface:
    """A lifting surface, one side; mirrored for the other. Root at y = 0 (inside the body)."""
    root_le: tuple            # (x, y, z) of the root leading edge
    semi_span: float
    root_chord: float
    tip_chord: float
    sweep_deg: float          # leading-edge sweep
    dihedral_deg: float
    thickness: tuple = (0.12, 0.10)   # thickness/chord at root and tip
    camber: float = 0.02

    def le(self, eta, side=1.0):
        """Leading edge at span fraction eta (0 root, 1 tip)."""
        s = np.asarray(eta, dtype=float) * self.semi_span
        x = self.root_le[0] + math.tan(math.radians(self.sweep_deg)) * s
        y = self.root_le[1] + side * s
        z = self.root_le[2] + math.tan(math.radians(self.dihedral_deg)) * s
        return np.stack([x, y * np.ones_like(x), z], -1)

    def chord(self, eta):
        return self.root_chord + (self.tip_chord - self.root_chord) * np.asarray(eta, dtype=float)

    def thick(self, eta):
        return self.thickness[0] + (self.thickness[1] - self.thickness[0]) * np.asarray(eta, dtype=float)


@dataclass(frozen=True)
class Winglet:
    height: float = 0.13
    cant_deg: float = 18.0        # leans outward from vertical
    sweep_deg: float = 38.0
    tip_chord_ratio: float = 0.5


@dataclass(frozen=True)
class Nacelle:
    eta: float = 0.33            # span station of the engine
    length: float = 0.44
    radius: float = 0.072
    ahead: float = 0.26          # how far the intake sits ahead of the leading edge
    drop: float = 0.115          # centre below the wing's lower surface


@dataclass(frozen=True)
class Model:
    fuselage: Fuselage = field(default_factory=Fuselage)
    wing: Surface = field(default_factory=lambda: Surface(
        root_le=(1.12, 0.0, -0.085), semi_span=1.45, root_chord=0.64, tip_chord=0.17,
        sweep_deg=32.0, dihedral_deg=5.0))
    winglet: Winglet = field(default_factory=Winglet)
    nacelle: Nacelle = field(default_factory=Nacelle)
    tailplane: Surface = field(default_factory=lambda: Surface(
        root_le=(2.55, 0.0, 0.06), semi_span=0.56, root_chord=0.34, tip_chord=0.13,
        sweep_deg=35.0, dihedral_deg=6.0, thickness=(0.10, 0.09), camber=0.0))
    fin_root_le: tuple = (2.34, 0.0, 0.11)
    fin_height: float = 0.56
    fin_chord: tuple = (0.52, 0.19)
    fin_sweep_deg: float = 40.0
    floor_z: float = -1.32       # tunnel floor (the belly strut reaches it)
    strut_x: float = 1.42        # belly strut station
    alpha_deg: float = 4.0       # flow angle of attack


MODEL = Model()


def section(n, thickness, camber, p=0.4):
    """NACA 4-digit-style section: (x/c, z_upper/c, z_lower/c) at cosine-spaced points."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n)))
    yt = 5 * thickness * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc = np.where(x < p, camber / p ** 2 * (2 * p * x - x ** 2),
                  camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
    return x, yc + yt, yc - yt


def camber_line(x, camber, p=0.4):
    x = np.asarray(x, dtype=float)
    return np.where(x < p, camber / p ** 2 * (2 * p * x - x ** 2),
                    camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))


def winglet_root(m=MODEL, side=1.0):
    """Leading edge and chord where the winglet meets the wing tip."""
    return m.wing.le(1.0, side), float(m.wing.chord(1.0))


def winglet_le(t, m=MODEL, side=1.0):
    """Winglet leading edge at fraction t of its height."""
    le0, _ = winglet_root(m, side)
    h = m.winglet.height * np.asarray(t, dtype=float)
    cant = math.radians(m.winglet.cant_deg)
    x = le0[0] + math.tan(math.radians(m.winglet.sweep_deg)) * h
    y = le0[1] + side * math.sin(cant) * h
    z = le0[2] + math.cos(cant) * h
    return np.stack([x, y * np.ones_like(x), z], -1)


def winglet_chord(t, m=MODEL):
    c0 = float(m.wing.chord(1.0))
    return c0 * (1.0 + (m.winglet.tip_chord_ratio - 1.0) * np.asarray(t, dtype=float))
