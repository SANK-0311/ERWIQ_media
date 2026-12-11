"""Finds the scene colour that comes out of the view transform as an exact palette colour,
so the backdrop and the frame edges match the site's colours after AgX."""
import os
import tempfile

import bpy

from .look import srgb

_cache = {}


def _shown(scene, rgb):
    """What a scene-linear colour looks like after the view transform (as linear sRGB)."""
    img = bpy.data.images.new("_probe", 2, 2, float_buffer=True)
    img.pixels.foreach_set((list(rgb) + [1.0]) * 4)
    path = os.path.join(tempfile.gettempdir(), "_erwiq_probe.png")
    settings = scene.render.image_settings
    old = (settings.file_format, settings.color_mode, settings.color_depth)
    settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGB", "16"
    img.save_render(path, scene=scene)
    settings.file_format, settings.color_mode, settings.color_depth = old
    bpy.data.images.remove(img)
    back = bpy.data.images.load(path)
    out = tuple(back.pixels[0:3])
    bpy.data.images.remove(back)
    os.remove(path)
    return out


def exact(scene, hex_code):
    """Scene-linear RGB that the current view transform shows as `hex_code`."""
    key = (hex_code, scene.view_settings.view_transform, scene.view_settings.look)
    if key in _cache:
        return _cache[key]
    target = srgb(hex_code)
    rgb = list(target)
    for _ in range(40):
        shown = _shown(scene, rgb)
        rgb = [max(1e-6, c * (t + 1e-6) / (s + 1e-6)) for c, t, s in zip(rgb, target, shown)]
    _cache[key] = tuple(rgb)
    return _cache[key]
