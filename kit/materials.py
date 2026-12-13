"""The materials of the look (MEDIA_PLAN §4)."""
import bpy

from .look import BLUE, GOLD_SOFT, srgb


def _principled(name, **values):
    mat = bpy.data.materials.new(name)
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    for key, value in values.items():
        sock = bsdf.inputs[key.replace("_", " ")]
        sock.default_value = (*value, 1.0) if isinstance(value, tuple) else value
    return mat


def satin_metal(name="Satin metal"):
    """Satin dark metal: wing, blades."""
    return _principled(name, Base_Color=srgb("#59606B"), Metallic=1.0, Roughness=0.34)


def graphite_paint(name="Graphite paint"):
    """Deep satin graphite: the car."""
    return _principled(name, Base_Color=srgb("#17191D"), Metallic=0.6, Roughness=0.42,
                       Coat_Weight=0.6, Coat_Roughness=0.25)


def matte_model(name="Matte model"):
    """Matte warm grey: city, models."""
    return _principled(name, Base_Color=srgb("#8C8782"), Roughness=0.85)


def dark_rubber(name="Dark rubber"):
    return _principled(name, Base_Color=srgb("#0C0D0F"), Roughness=0.7)


def dark_glass(name="Dark glass"):
    """Dark glass: the layer stacks."""
    return _principled(name, Base_Color=srgb("#1D2F4E"), Roughness=0.08, Transmission_Weight=0.9, IOR=1.45)


def glow_lines(look, name="Flow lines", attribute="glow", reflect=0.15):
    """Emissive lines and points. Each point carries a 0..1 `glow` value: bright points show
    the core colour, faint ones the tail colour, and zero is fully transparent. It is a
    visual effect only, not a colour scale."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attribute
    glow = attr.outputs["Fac"]

    tint = nt.nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.inputs[6].default_value = (*srgb(look.line_tail), 1.0)
    tint.inputs[7].default_value = (*srgb(look.line_core), 1.0)
    sharpen = nt.nodes.new("ShaderNodeMath")
    sharpen.operation = "POWER"
    sharpen.inputs[1].default_value = 0.5 if look.lines_dark else 1.6
    nt.links.new(glow, sharpen.inputs[0])
    nt.links.new(sharpen.outputs[0], tint.inputs[0])

    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(tint.outputs[2], emit.inputs["Color"])
    path = nt.nodes.new("ShaderNodeLightPath")
    dim = nt.nodes.new("ShaderNodeMath")             # reflections of the lines stay faint
    dim.operation = "MULTIPLY"
    dim.inputs[1].default_value = 1.0 - reflect
    nt.links.new(path.outputs["Is Glossy Ray"], dim.inputs[0])
    hide = nt.nodes.new("ShaderNodeMath")            # and lines never light matte surfaces (noise)
    hide.operation = "ADD"
    nt.links.new(path.outputs["Is Diffuse Ray"], hide.inputs[0])
    nt.links.new(dim.outputs[0], hide.inputs[1])
    seen = nt.nodes.new("ShaderNodeMath")
    seen.operation = "SUBTRACT"
    seen.use_clamp = True
    seen.inputs[0].default_value = 1.0
    nt.links.new(hide.outputs[0], seen.inputs[1])
    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "MULTIPLY"
    nt.links.new(seen.outputs[0], power.inputs[0])
    if look.lines_dark:
        power.inputs[1].default_value = 1.0
    else:
        scaled = nt.nodes.new("ShaderNodeMath")
        scaled.operation = "MULTIPLY"
        scaled.inputs[1].default_value = look.line_emission
        nt.links.new(glow, scaled.inputs[0])
        nt.links.new(scaled.outputs[0], power.inputs[1])
    nt.links.new(power.outputs[0], emit.inputs["Strength"])

    alpha = nt.nodes.new("ShaderNodeMapRange")
    alpha.interpolation_type = "SMOOTHSTEP"
    alpha.inputs["From Max"].default_value = 0.4 if look.lines_dark else 0.3
    nt.links.new(glow, alpha.inputs["Value"])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha.outputs["Result"], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def warm_glow(name="Warm glow", strength=2.0):
    """Faint warm glow for heat; never a colour scale."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*srgb(GOLD_SOFT), 1.0)
    emit.inputs["Strength"].default_value = strength
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    return mat


def dissolvable(mat, axis="X", invert=False, grain=0.3, scale=14.0, edge=0.04, strength=3.0):
    """Let a material form or dissolve: a surface point shows only where its place along
    `axis` (0..1 over the object, roughened by noise) is below the returned node's value.
    Animate that value from -0.1 (nothing) to 1.1 (all); a thin blue edge marks the front."""
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    surface = out.inputs["Surface"].links[0].from_socket

    coords = nt.nodes.new("ShaderNodeTexCoord")
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coords.outputs["Generated"], split.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    nt.links.new(coords.outputs["Generated"], noise.inputs["Vector"])

    def math(op, a, b):
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = op
        for i, v in enumerate((a, b)):
            if hasattr(v, "is_output"):
                nt.links.new(v, node.inputs[i])
            else:
                node.inputs[i].default_value = v
        return node.outputs[0]

    place = split.outputs[axis]
    if invert:
        place = math("SUBTRACT", 1.0, place)
    place = math("ADD", math("MULTIPLY", place, 1.0 - grain), math("MULTIPLY", noise.outputs["Fac"], grain))
    reveal = nt.nodes.new("ShaderNodeValue")
    reveal.label = "Reveal"
    reveal.outputs[0].default_value = 1.1
    ahead = math("SUBTRACT", reveal.outputs[0], place)          # > 0 where the surface shows
    shown = math("GREATER_THAN", ahead, 0.0)
    band = math("MULTIPLY", shown, math("LESS_THAN", ahead, edge))

    glow = nt.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*srgb(BLUE), 1.0)
    glow.inputs["Strength"].default_value = strength
    edged = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(band, edged.inputs[0])
    nt.links.new(surface, edged.inputs[1])
    nt.links.new(glow.outputs[0], edged.inputs[2])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(shown, mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(edged.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return reveal.outputs[0]


def car_glass(name="Car glass"):
    """Near-black glass for a car's cabin: glossy, no see-through, so no interior is needed."""
    return _principled(name, Base_Color=srgb("#06070A"), Metallic=0.0, Roughness=0.04,
                       Coat_Weight=1.0, Coat_Roughness=0.02, Specular_IOR_Level=0.6)


def trim_black(name="Black trim"):
    """Satin black plastic: sills, diffuser, arch liners."""
    return _principled(name, Base_Color=srgb("#0B0C0E"), Roughness=0.55)


def rim_metal(name="Rim metal"):
    """Dark satin alloy for wheels."""
    return _principled(name, Base_Color=srgb("#2B2E33"), Metallic=1.0, Roughness=0.3)


def ramp_lines(name="Ramp lines", low="#3D7FD9", high="#D9A441", strength=1.0, attribute="tone"):
    """Lines coloured along a two-colour ramp by a 0..1 `tone` attribute (blue to gold), with
    the usual 0..1 `glow` for brightness and fade. A visual effect only: no scale is shown."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tone = nt.nodes.new("ShaderNodeAttribute")
    tone.attribute_name = attribute
    glow = nt.nodes.new("ShaderNodeAttribute")
    glow.attribute_name = "glow"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].color = (*srgb(low), 1.0)
    ramp.color_ramp.elements[1].color = (*srgb(high), 1.0)
    nt.links.new(tone.outputs["Fac"], ramp.inputs["Fac"])
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "MULTIPLY"
    power.inputs[1].default_value = strength
    nt.links.new(glow.outputs["Fac"], power.inputs[0])
    nt.links.new(power.outputs[0], emit.inputs["Strength"])
    alpha = nt.nodes.new("ShaderNodeMapRange")
    alpha.interpolation_type = "SMOOTHSTEP"
    alpha.inputs["From Max"].default_value = 0.35
    nt.links.new(glow.outputs["Fac"], alpha.inputs["Value"])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha.outputs["Result"], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat
