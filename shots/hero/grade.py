"""One shared grade for the five H-01 shots: natural colour, matched exposure and contrast, light grain.

Tone only. Each shot gets one fixed curve on linear luma (no change from frame to frame), and the
colour ratios are kept, so city lights stay warm and the skies keep their own colours; no tint.
The curve moves each shot's luma percentiles part of the way to the five-shot mean (in log),
so the night city stays a night shot and the bright dawn shot comes down, but the cut does not jump.
"""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

PCTS = [1, 5, 25, 50, 75, 95, 99.5]
STRENGTH = [0.4, 0.5, 0.6, 0.6, 0.6, 0.6, 0.6]   # how far each percentile moves to the mean
LUMA = np.array([0.0722, 0.7152, 0.2126], np.float32)  # BGR order
GRAIN = 2.2       # 8-bit units, std of the grain in the mid-tones after its blur
GRAIN_SIZE = 0.6  # px blur of the grain at 1080 lines


def to_lin(bgr8):
    return (bgr8.astype(np.float32) / 255.0) ** 2.2


def to_8bit(lin):
    return np.clip(np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5, 0, 255).astype(np.uint8)


def percentiles(frames):
    ys = [(to_lin(f[::4, ::4]) @ LUMA).ravel() for f in frames]
    return np.percentile(np.concatenate(ys), PCTS)


def curves(stats):
    """stats: {shot: percentiles}. Returns {shot: (x, y)} control points in linear luma."""
    logp = {k: np.log(np.maximum(v, 1e-4)) for k, v in stats.items()}
    mean = np.mean(list(logp.values()), axis=0)
    out = {}
    for k, lp in logp.items():
        tgt = np.exp(lp + np.array(STRENGTH) * (mean - lp))
        x = np.concatenate([[0], np.exp(lp), [1]])
        y = np.concatenate([[0], tgt, [1]])
        y = np.maximum.accumulate(y)          # stay monotone
        out[k] = (x, y)
    return out


class Grade:
    def __init__(self, ctrl):
        x, y = ctrl
        self.f = PchipInterpolator(np.log(np.maximum(x, 1e-5)), np.log(np.maximum(y, 1e-5)))
        self.lo, self.gain_lo = x[1], y[1] / x[1]   # below the 1st percentile: a plain gain

    def __call__(self, bgr8):
        lin = to_lin(bgr8)
        y = lin @ LUMA
        yy = np.maximum(y, 1e-5)
        ny = np.exp(self.f(np.log(yy))).astype(np.float32)
        ny = np.where(y < self.lo, y * self.gain_lo, ny)
        out = lin * (ny / yy)[..., None]
        # a channel pushed over white rolls toward the luma, not to a hard clip
        peak = out.max(axis=2, keepdims=True)
        over = np.clip(peak - 1, 0, None)
        out = out + (ny[..., None] - out) * np.clip(over / np.maximum(peak - ny[..., None], 1e-5), 0, 1)
        return to_8bit(out)


def grain(frame8, k, scale=1.0):
    """Light luma grain, strongest in the mid-tones; frame k gives its own seed."""
    h, w = frame8.shape[:2]
    rng = np.random.default_rng(1000 + k)
    n = rng.standard_normal((h, w)).astype(np.float32)
    s = GRAIN_SIZE * scale
    n = cv2.GaussianBlur(n, (0, 0), s)
    n *= GRAIN / max(n.std(), 1e-6)
    v = frame8.astype(np.float32).mean(axis=2) / 255
    wgt = np.clip(4 * v * (1 - v), 0, 1) * 0.8 + 0.2
    return np.clip(frame8.astype(np.float32) + (n * wgt)[..., None], 0, 255).astype(np.uint8)
