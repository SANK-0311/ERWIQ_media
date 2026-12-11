"""The light rig (MEDIA_PLAN §4): one cool key from upper left, a gold rim from behind,
a faint fill. Placed relative to the camera so every shot is lit the same way."""
import bpy
from mathutils import Vector

from .look import GOLD, KEY, srgb


def _area(scene, name, location, target, power, colour, size, size_y=None, spread=180.0):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = power
    data.color = colour
    data.shape = "RECTANGLE" if size_y else "SQUARE"
    data.size = size
    if size_y:
        data.size_y = size_y
    data.spread = spread * 3.14159265 / 180.0
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    obj.visible_camera = False
    scene.collection.objects.link(obj)
    return obj


def rig(scene, look, camera_location, target, size=4.0, power=1.0, subjects=None):
    """Key, rim and fill round `target` (a subject about `size` metres across).

    With `subjects` given, the three lights reach only those objects, so they leave no
    streaks on the floor; the floor then gets its own soft pool of light from above."""
    target = Vector(target)
    fwd = (target - Vector(camera_location)).normalized()
    fwd = Vector((fwd.x, fwd.y, 0.0)).normalized()
    up = Vector((0, 0, 1))
    right = fwd.cross(up).normalized()
    d = size * 1.6
    unit = power * size * size

    key = _area(scene, "Key", target - right * d * 0.45 + up * d * 0.7 + fwd * d * 0.8, target,
                120.0 * unit * look.key, srgb(KEY), size * 1.3)
    rim = _area(scene, "Rim", target + fwd * d * 0.3 + up * d * 0.03 - right * d * 0.95, target,
                300.0 * unit * look.rim, srgb(GOLD), size * 2.0, size * 0.5, spread=120.0)
    fill = _area(scene, "Fill", target - fwd * d * 0.8 + right * d * 0.9 + up * d * 0.1, target,
                 120.0 * unit * look.fill, srgb(KEY), size * 2.0)
    made = [key, rim, fill]
    if subjects:
        lit = bpy.data.collections.new("Lit subjects")
        for obj in subjects:
            lit.objects.link(obj)
        for light in made:
            light.light_linking.receiver_collection = lit
        pool = _area(scene, "Pool", target + up * d * 1.2 + right * d * 0.35 + fwd * d * 0.3, target,
                     40.0 * unit * look.key, srgb(look.floor_light), size * 4.0, spread=110.0)
        made.append(pool)
    return made
