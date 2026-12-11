"""An unbranded swept wing built from Joukowski sections, so the flow lines of `kit/flow.py`
fit its surface exactly."""
import math
from dataclasses import dataclass

import numpy as np

from kit import mesh as kmesh


@dataclass
class Planform:
    """Half wing: root at y = 0, tip at y = semi_span; x is streamwise, z is up."""
    semi_span: float = 4.2
    root_chord: float = 2.1
    tip_chord: float = 0.62
    sweep_deg: float = 30.0      # leading-edge sweep
    dihedral_deg: float = 4.0
    side: float = 1.0            # -1 puts the tip on the -y side

    def _y(self, y):
        return np.clip(np.asarray(y, dtype=float) * self.side, 0.0, self.semi_span)

    def chord(self, y):
        return self.root_chord + (self.tip_chord - self.root_chord) * self._y(y) / self.semi_span

    def le_x(self, y):
        return math.tan(math.radians(self.sweep_deg)) * self._y(y)

    def z(self, y):
        return math.tan(math.radians(self.dihedral_deg)) * self._y(y)

    def tip(self):
        """World position of the tip's trailing edge (where the tip vortex starts)."""
        b = self.semi_span
        y = b * self.side
        return float(self.le_x(y) + self.tip_chord), y, float(self.z(y))


def build(name, planform, section, material=None, spans=96, around=220, tip_round=0.035):
    """The wing mesh: `spans` stations of the section, a rounded tip and a closed root."""
    b = planform.semi_span
    profile = section.surface(around)
    eta = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, spans)))          # denser at root and tip
    verts = []
    for e in eta:
        y = e * b * planform.side
        past = max(0.0, (e - (1.0 - tip_round)) / tip_round)               # 0..1 through the tip cap
        shrink = math.sqrt(max(1.0 - past * past, 0.0)) if past < 1.0 else 0.0
        shrink = max(shrink, 0.02)
        c = float(planform.chord(y))
        p = 0.45 + (profile - 0.45) * shrink
        for q in p:
            verts.append((planform.le_x(y) + c * q.real, y, planform.z(y) + c * q.imag))
    faces = kmesh.grid_faces(spans, around)
    root_centre, tip_centre = len(verts), len(verts) + 1
    verts.append(tuple(np.mean(np.array(verts[:around]), axis=0)))
    verts.append(tuple(np.mean(np.array(verts[-around - 1:-1]), axis=0)))
    last = (spans - 1) * around
    for i in range(around):
        k = (i + 1) % around
        faces.append((root_centre, k, i))
        faces.append((tip_centre, last + i, last + k))
    trailing = [(j * around, (j + 1) * around) for j in range(spans - 1)]
    root_rim = [(i, (i + 1) % around) for i in range(around)]
    return kmesh.make(name, verts, faces, material, smooth=True, sharp_edges=trailing + root_rim)
