"""0.75x slow motion by optical-flow interpolation (DIS, bidirectional, occlusion-aware)."""
import cv2, numpy as np, sys

def read_frames(path, first, count):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    for _ in range(count):
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    return out

def flow(a, b, dis):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return dis.calc(ga, gb, None)

def warp(img, fl):
    h, w = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def between(i0, i1, f01, f10, t):
    # flows from time t back to each key frame (Super SloMo linear approximation)
    ft0 = -(1 - t) * t * f01 + t * t * f10
    ft1 = (1 - t) ** 2 * f01 - t * (1 - t) * f10
    w0 = warp(i0.astype(np.float32), ft0); w1 = warp(i1.astype(np.float32), ft1)
    # occlusion: forward-backward consistency of each key frame's flow, warped to t
    e0 = np.linalg.norm(f01 + warp(f10, f01), axis=2)
    e1 = np.linalg.norm(f10 + warp(f01, f10), axis=2)
    c0 = warp(np.exp(-e0 / 2.0).astype(np.float32), ft0)[..., None] + 1e-3
    c1 = warp(np.exp(-e1 / 2.0).astype(np.float32), ft1)[..., None] + 1e-3
    a0 = (1 - t) * c0; a1 = t * c1
    return np.clip((a0 * w0 + a1 * w1) / (a0 + a1), 0, 255).astype(np.uint8)

def slow(frames, speed, n_out):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    dis.setFinestScale(0); dis.setPatchSize(12); dis.setPatchStride(4)
    dis.setGradientDescentIterations(25); dis.setVariationalRefinementIterations(5)
    cache = {}
    out = []
    for k in range(n_out):
        s = k * speed; i = int(np.floor(s)); t = s - i
        if t < 1e-6:
            out.append(frames[i]); continue
        if i not in cache:
            cache = {i: (flow(frames[i], frames[i + 1], dis), flow(frames[i + 1], frames[i], dis))}
        f01, f10 = cache[i]
        out.append(between(frames[i], frames[i + 1], f01, f10, t))
    return out

if __name__ == "__main__":
    src, first, n_out, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    speed = 0.75
    frames = read_frames(src, first, int(np.ceil((n_out - 1) * speed)) + 2)
    out = slow(frames, speed, n_out)
    h, w = out[0].shape[:2]
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"FFV1"), 24, (w, h))
    for f in out: vw.write(f)
    vw.release()
