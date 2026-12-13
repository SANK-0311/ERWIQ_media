"""The two open-source vision models Route C uses, run on the CPU with onnxruntime.

    depth   Depth Anything V2, Small (Apache-2.0), ONNX export by fabio-sim/Depth-Anything-ONNX.
            Relative depth (larger = nearer) from one picture.
    segment IS-Net, general use (Apache-2.0), from the danielgatis/rembg model releases.
            A soft mask of the main object.

The files are fetched once into ~/.cache/erwiq_media/models and checked against their SHA-256;
they are never committed. Only the Small depth model is used: the Base and Large ones carry a
non-commercial licence.
"""
import hashlib
import os
import urllib.request

import cv2
import numpy as np

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "erwiq_media", "models")
FILES = {
    "depth": ("depth_anything_v2_vits_dynamic.onnx",
              "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/"
              "depth_anything_v2_vits_dynamic.onnx",
              "46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f"),
    "segment": ("isnet-general-use.onnx",
                "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
                "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"),
}


def path(key):
    name, url, sha = FILES[key]
    target = os.path.join(CACHE, name)
    if not os.path.exists(target):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(url, target + ".part")
        os.replace(target + ".part", target)
    digest = hashlib.sha256()
    with open(target, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise RuntimeError(f"{name}: checksum does not match")
    return target


def _session(key):
    import onnxruntime as ort
    return ort.InferenceSession(path(key), providers=["CPUExecutionProvider"])


def depth(rgb, size=(1036, 588)):
    """Relative inverse depth (0 far .. 1 near) at the picture's own size. size must be a
    multiple of 14 on both sides."""
    s = _session("depth")
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    x = cv2.resize(rgb.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    d = s.run(None, {s.get_inputs()[0].name: x})[0].reshape(size[1], size[0])
    d = (d - d.min()) / (d.max() - d.min())
    return cv2.resize(d, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def segment(rgb):
    """Soft object mask (0..1) at the picture's own size."""
    s = _session("segment")
    x = cv2.resize(rgb.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA)
    x = (x - 0.5).transpose(2, 0, 1)[None].astype(np.float32)
    m = s.run(None, {s.get_inputs()[0].name: x})[0][0, 0]
    m = (m - m.min()) / (m.max() - m.min())
    return cv2.resize(m, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
