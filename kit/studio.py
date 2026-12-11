"""The studio: an endless backdrop, a floor that fades into it, light haze and the
finishing pass (MEDIA_PLAN §4, §5)."""
import addon_utils
import bpy

from . import color


def new_scene(look, width=1920, height=1080, samples=256, noise=0.01, fps=30, frames=1):
    """Empty scene with the render, colour and output settings every shot shares."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("cycles")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.film_transparent = False
    scene.render.compositor_device = "CPU"      # no GPU needed for the finishing pass

    cy = scene.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = noise
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 6
    cy.transparent_max_bounces = 32
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 4.0
    cy.filter_width = 1.5

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look.contrast
    scene.display_settings.display_device = "sRGB"

    img = scene.render.image_settings
    img.file_format = "PNG"
    img.color_mode = "RGB"
    img.color_depth = "16"
    img.compression = 30
    return scene


def backdrop(scene, look, floor_z=0.0, centre=(0.0, 0.0), clear=7.0, fade=22.0, roughness=0.32):
    """World colour plus a floor that is solid under the subject and melts into the
    backdrop further out, so there is no horizon."""
    back = color.exact(scene, look.backdrop)
    world = bpy.data.worlds.new("Backdrop")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    cam_bg = nt.nodes.new("ShaderNodeBackground")
    cam_bg.inputs["Color"].default_value = (*back, 1.0)
    lit_bg = nt.nodes.new("ShaderNodeBackground")
    lit_bg.inputs["Color"].default_value = (*back, 1.0)
    lit_bg.inputs["Strength"].default_value = look.ambient
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(lit_bg.outputs[0], mix.inputs[1])
    nt.links.new(cam_bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

    mat = bpy.data.materials.new("Floor")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color.exact(scene, look.floor), 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    far = nt.nodes.new("ShaderNodeEmission")
    far.inputs["Color"].default_value = (*back, 1.0)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    off = nt.nodes.new("ShaderNodeVectorMath")
    off.operation = "SUBTRACT"
    off.inputs[1].default_value = (centre[0], centre[1], floor_z)
    dist = nt.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHERSTEP"
    ramp.inputs["From Min"].default_value = clear
    ramp.inputs["From Max"].default_value = fade
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Position"], off.inputs[0])
    nt.links.new(off.outputs["Vector"], dist.inputs[0])
    nt.links.new(dist.outputs["Value"], ramp.inputs["Value"])
    nt.links.new(ramp.outputs["Result"], mix.inputs[0])
    nt.links.new(bsdf.outputs[0], mix.inputs[1])
    nt.links.new(far.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

    mesh = bpy.data.meshes.new("Floor")
    s = 400.0
    mesh.from_pydata([(-s, -s, floor_z), (s, -s, floor_z), (s, s, floor_z), (-s, s, floor_z)], [], [(0, 1, 2, 3)])
    mesh.materials.append(mat)
    floor = bpy.data.objects.new("Floor", mesh)
    scene.collection.objects.link(floor)
    if look.shadow_floor:
        floor.is_shadow_catcher = True
    return floor


def _socket(sockets, identifier):
    return next(s for s in sockets if s.identifier == identifier)


def _mix(nt, a, b, fac):
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    for value, ident in ((fac, "Factor_Float"), (a, "A_Color"), (b, "B_Color")):
        sock = _socket(node.inputs, ident)
        if hasattr(value, "is_output"):
            nt.links.new(value, sock)
        else:
            sock.default_value = value
    return _socket(node.outputs, "Result_Color")


def _math(nt, op, a, b=None):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    for i, value in enumerate((a, b)):
        if value is None:
            continue
        if hasattr(value, "is_output"):
            nt.links.new(value, node.inputs[i])
        else:
            node.inputs[i].default_value = value
    return node.outputs[0]


def finish(scene, look, haze_start=4.0, haze_depth=30.0, edge_start=0.72):
    """Finishing pass: depth haze towards the backdrop, a soft glow round bright lines and
    frame edges that fall off to the slot colour."""
    scene.view_layers[0].use_pass_mist = True
    mist = scene.world.mist_settings
    mist.start, mist.depth, mist.falloff = haze_start, haze_depth, "QUADRATIC"

    nt = bpy.data.node_groups.new("Finish", "CompositorNodeTree")
    nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = nt
    layers = nt.nodes.new("CompositorNodeRLayers")
    layers.scene = scene
    out = nt.nodes.new("NodeGroupOutput")
    image = layers.outputs["Image"]

    if look.haze > 0:
        back = (*color.exact(scene, look.backdrop), 1.0)
        image = _mix(nt, image, back, _math(nt, "MULTIPLY", layers.outputs["Mist"], look.haze))

    if look.bloom > 0:
        glare = nt.nodes.new("CompositorNodeGlare")
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Threshold"].default_value = 1.0
        glare.inputs["Strength"].default_value = look.bloom
        glare.inputs["Size"].default_value = 0.35
        nt.links.new(image, glare.inputs["Image"])
        image = glare.outputs["Image"]

    if look.vignette > 0:
        edge = (*color.exact(scene, look.edge), 1.0)
        coords = nt.nodes.new("CompositorNodeImageCoordinates")
        nt.links.new(layers.outputs["Image"], coords.inputs["Image"])
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(coords.outputs["Normalized"], sep.inputs[0])
        keep = None
        for axis in ("X", "Y"):
            d = _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", _math(nt, "MULTIPLY", sep.outputs[axis], 2.0), 1.0))
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.interpolation_type = "SMOOTHSTEP"
            ramp.inputs["From Min"].default_value = edge_start
            ramp.inputs["From Max"].default_value = 1.0
            nt.links.new(d, ramp.inputs["Value"])
            t = ramp.outputs["Result"]
            inside = _math(nt, "SUBTRACT", 1.0, t)
            keep = inside if keep is None else _math(nt, "MULTIPLY", keep, inside)
        fac = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", 1.0, keep), look.vignette)
        image = _mix(nt, image, edge, fac)

    if look.grain > 0:
        coords = nt.nodes.new("CompositorNodeImageCoordinates")
        nt.links.new(layers.outputs["Image"], coords.inputs["Image"])
        noise = nt.nodes.new("ShaderNodeTexWhiteNoise")
        noise.noise_dimensions = "4D"
        noise.inputs["W"].default_value = float(scene.frame_current)
        nt.links.new(coords.outputs["Pixel"], noise.inputs["Vector"])
        gain = _math(nt, "ADD", _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", noise.outputs["Value"], 0.5),
                                      2.0 * look.grain), 1.0)
        scale = nt.nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        nt.links.new(image, scale.inputs[0])
        nt.links.new(gain, scale.inputs["Scale"])
        image = scale.outputs["Vector"]

    nt.links.new(image, out.inputs[0])
    return nt
