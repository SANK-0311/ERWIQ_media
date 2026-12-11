"""Makes motion periodic, so a clip's last frame leads into its first (MEDIA_PLAN §5)."""
import math

import numpy as np


def phase(frame, frames):
    """0..1 through the loop; frame 1 and frame `frames + 1` give the same phase."""
    return ((frame - 1) % frames) / frames


def ease(t):
    """Soft ease in and out, 0..1 -> 0..1."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pulse(u, width=0.35):
    """A soft bump repeating every 1.0 of `u`; 1 at the centre, 0 between bumps."""
    d = np.abs((np.asarray(u, dtype=float) + 0.5) % 1.0 - 0.5) / (0.5 * width)
    return ease(1.0 - np.clip(d, 0.0, 1.0))


def travelling(time_along, ph, period=1.0, cycles=1, offset=0.0, width=0.35):
    """Light pulses travelling along a line: `time_along` is the travel time to each point.
    A whole number of `cycles` passes per loop, so the picture repeats exactly."""
    return pulse(np.asarray(time_along) / period - cycles * ph + offset, width)


def whole_pitches(count, ph, pitches=1):
    """Rotation angle that moves a row of `count` blades by whole pitches per loop."""
    return 2.0 * math.pi * pitches * ph / count


def circle(ph, radius=1.0):
    """A point moving round a circle once per loop: feed it to a noise texture's
    extra coordinates so the noise repeats exactly."""
    a = 2.0 * math.pi * ph
    return radius * math.cos(a), radius * math.sin(a)
