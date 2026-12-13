"""A-01: streamlines as smoke, the way a smoke-rake photo looks.

Each line is drawn as three nested round tubes with soft edges (a dense core, a wider diffuse
layer and a faint outer haze), so it reads as a soft volume without a volume shader. Density
varies slowly along each tube; lines are densest at the rake and widen and thin downstream as
smoke does. Vortex tubes are tighter."""
import bpy
import numpy as np

from kit.look import CORE, srgb


def material(name, glow=0.6, lit=0.8, falloff=1.8, wisp=0.0, wisp_scale=5.0):
    """White smoke: lit by the key, a little self-glow so it stays white in the dark tunnel; the
    point attribute `dens` (0..1) sets how opaque it is, and the tube's edge falls off softly.
    `wisp` adds slow, uneven density along and across the tube (a noise in space)."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "dens"
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5

    def m(op, a, b=None, clamp=True):
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = op
        node.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if hasattr(v, "is_output"):
                nt.links.new(v, node.inputs[i])
            else:
                node.inputs[i].default_value = v
        return node.outputs[0]

    centre = m("POWER", m("SUBTRACT", 1.0, lw.outputs["Facing"]), falloff)   # 1 on the axis, 0 at the rim
    alpha = m("MULTIPLY", attr.outputs["Fac"], centre)
    if wisp > 0.0:
        coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = wisp_scale
        noise.inputs["Detail"].default_value = 3.0
        noise.inputs["Roughness"].default_value = 0.55
        nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
        uneven = m("ADD", 1.0 - wisp, m("MULTIPLY", noise.outputs["Fac"], 2.0 * wisp), clamp=False)
        alpha = m("MULTIPLY", alpha, uneven)

    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (*[c * lit for c in srgb(CORE)], 1.0)
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*srgb(CORE), 1.0)
    emit.inputs["Strength"].default_value = glow
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(diffuse.outputs[0], add.inputs[0])
    nt.links.new(emit.outputs[0], add.inputs[1])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha, mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(add.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def tubes(scene, name, lines, dens, radius, mat):
    """Hair curves through the line points, with per-point radius and density."""
    count, n, _ = lines.shape
    data = bpy.data.hair_curves.new(name)
    data.add_curves([n] * count)
    data.attributes["position"].data.foreach_set("vector", lines.astype(np.float32).ravel())
    r = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.asarray(radius, np.float32).ravel())
    d = data.attributes.new("dens", "FLOAT", "POINT")
    d.data.foreach_set("value", np.asarray(dens, np.float32).ravel())
    data.materials.append(mat)
    obj = bpy.data.objects.new(name, data)
    obj.visible_shadow = False
    scene.collection.objects.link(obj)
    return obj


def profile(lines, x_rake, x_model_end, start_dens=0.85, far_dens=0.32, r0=0.0045, r1=0.010):
    """Density and radius along each line: densest at the rake, thinning and widening downstream,
    fading in over the first centimetres and out towards the far end."""
    x = lines[..., 0]
    travel = np.clip((x - x_rake) / max(x_model_end - x_rake, 1e-6), 0.0, 1.6)
    dens = far_dens + (start_dens - far_dens) * np.exp(-1.8 * travel)
    n = lines.shape[1]
    t = np.linspace(0.0, 1.0, n)[None]
    dens = dens * np.clip(t / 0.01, 0, 1) * np.clip((1.0 - t) / 0.25, 0, 1) ** 1.3
    radius = r0 + (r1 - r0) * np.clip(travel, 0, 1.6) / 1.6
    return dens, radius
