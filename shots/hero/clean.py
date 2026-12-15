"""Paint out the dark lettering on the near turbine's nacelle (wind shot).

The mark is fixed to the nacelle, which drifts a little with the camera. A clean copy of the
nacelle side is made once (inpainted on the first frame); each frame is matched to that frame
around the nacelle and the clean patch is laid back only where the nacelle shows, so a blade
passing in front stays untouched.
"""
import cv2
import numpy as np

MARK = (432, 322, 471, 335)        # x0, y0, x1, y1 on the first slowed frame (1916x1080 source)
TRACK = (410, 290, 470, 345)       # left end of the nacelle with its mast, to follow the camera
SEARCH = 20                        # px, how far the nacelle may drift either way
SURE = 0.9                         # match score below this means a blade hides the nacelle


def _find(frame, tmpl):
    x0, y0, x1, y1 = TRACK
    area = cv2.cvtColor(frame[y0 - SEARCH:y1 + SEARCH, x0 - SEARCH:x1 + SEARCH], cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (bx, by) = cv2.minMaxLoc(res)
    return bx - SEARCH, by - SEARCH, score


def _track(frames, tmpl):
    """Nacelle shift per frame; frames where a blade hides it take the shift of their neighbours."""
    m = np.array([_find(f, tmpl) for f in frames], np.float32)
    good = np.where(m[:, 2] >= SURE)[0]
    k = np.arange(len(frames))
    return [(int(round(dx)), int(round(dy))) for dx, dy in
            zip(np.interp(k, good, m[good, 0]), np.interp(k, good, m[good, 1]))]


def clean_wind(frames):
    ref = frames[0]
    x0, y0, x1, y1 = MARK
    pad = 3
    box = ref[y0 - pad:y1 + pad, x0 - pad:x1 + pad].copy()
    mask = np.zeros(box.shape[:2], np.uint8)
    mask[pad:-pad, pad:-pad] = 255
    clean = cv2.inpaint(box, mask, 5, cv2.INPAINT_TELEA).astype(np.float32)
    keep = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.0)
    tx0, ty0, tx1, ty1 = TRACK
    tmpl = cv2.cvtColor(ref[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2GRAY)
    refbox = box.astype(np.float32)
    shifts = _track(frames, tmpl)
    out = []
    for f, (dx, dy) in zip(frames, shifts):
        g = f.copy()
        sl = (slice(y0 - pad + dy, y1 + pad + dy), slice(x0 - pad + dx, x1 + pad + dx))
        cur = g[sl].astype(np.float32)
        # paint only where the frame still matches the reference (nacelle, mark included);
        # a blade passing in front differs from it and is left as it is
        diff = np.abs(cur - refbox).max(axis=2)
        match = cv2.GaussianBlur((diff < 35).astype(np.float32), (0, 0), 1.0)
        w = keep * match
        g[sl] = np.clip(cur * (1 - w[..., None]) + clean * w[..., None], 0, 255).astype(np.uint8)
        out.append(g)
    return out, shifts
