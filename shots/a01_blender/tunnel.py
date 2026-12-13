"""A-01: the dark wind-tunnel test section: perforated walls and floor, long strip lights along
the ceiling in the flow direction, a turntable under the strut and the smoke rake upstream."""
import math

import bpy

from kit import mesh as kmesh
from kit.look import KEY, srgb

PITCH = 0.04          # hole pitch of the perforated panels (m)


def perforated(name, hex_code, hole=0.32, roughness=0.42, panel=1.2):
    """Dark metal sheet with a regular grid of round holes and faint panel joints."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 1.0 / PITCH
    vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(coord.outputs["Object"], vor.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = hole * 0.85
    ramp.inputs["From Max"].default_value = hole
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Value"])
    metal = ramp.outputs["Result"]                     # 0 in a hole, 1 on the sheet
    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    nt.links.new(metal, col.inputs[0])
    col.inputs[6].default_value = (0.0004, 0.0005, 0.0007, 1.0)
    col.inputs[7].default_value = (*srgb(hex_code), 1.0)
    nt.links.new(col.outputs[2], bsdf.inputs["Base Color"])
    rough = nt.nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 1.0
    rough.inputs["To Max"].default_value = roughness
    nt.links.new(metal, rough.inputs["Value"])
    nt.links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.6
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.4
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(metal, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build(scene, floor_z, x0=-7.0, x1=18.0, half=3.4, ceiling=3.0, strut_x=1.42, lights=4, light_power=7.0):
    wall = perforated("Tunnel wall", "#0E1117")
    floor = perforated("Tunnel floor", "#0C0E12", hole=0.30, roughness=0.2)
    roof = perforated("Tunnel ceiling", "#0A0C10")
    kmesh.make("Floor", [(x0, -half, floor_z), (x1, -half, floor_z), (x1, half, floor_z), (x0, half, floor_z)],
               [(0, 1, 2, 3)], floor, smooth=False)
    kmesh.make("Wall right", [(x0, half, floor_z), (x1, half, floor_z), (x1, half, ceiling), (x0, half, ceiling)],
               [(0, 3, 2, 1)], wall, smooth=False)
    kmesh.make("Wall left", [(x0, -half, floor_z), (x1, -half, floor_z), (x1, -half, ceiling), (x0, -half, ceiling)],
               [(0, 1, 2, 3)], wall, smooth=False)
    kmesh.make("Ceiling", [(x0, -half, ceiling), (x1, -half, ceiling), (x1, half, ceiling), (x0, half, ceiling)],
               [(0, 3, 2, 1)], roof, smooth=False)
    # long strip lights along the flow
    glow = bpy.data.materials.new("Strip light")
    nt = glow.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*srgb(KEY), 1.0)
    em.inputs["Strength"].default_value = light_power
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    v, f = [], []
    for i in range(lights):
        y = -half + (i + 0.5) * 2 * half / lights
        bv, bf = kmesh.box(x0 + 0.5, x1 - 0.5, y - 0.045, y + 0.045, ceiling - 0.03, ceiling - 0.005, base=len(v))
        v += bv
        f += bf
    strips = kmesh.make("Strip lights", v, f, glow, smooth=False)
    strips.visible_shadow = False
    # a low turntable disc in the floor under the strut
    ring, r = 96, 1.1
    verts = [(strut_x + r * math.cos(2 * math.pi * i / ring), r * math.sin(2 * math.pi * i / ring), floor_z + z)
             for z in (0.0, 0.012) for i in range(ring)]
    faces = kmesh.grid_faces(2, ring) + [tuple(range(ring, 2 * ring))]
    disc_mat = bpy.data.materials.new("Turntable")
    bsdf = next(n for n in disc_mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*srgb("#111419"), 1.0)
    bsdf.inputs["Metallic"].default_value = 0.7
    bsdf.inputs["Roughness"].default_value = 0.35
    kmesh.make("Turntable", verts, faces, disc_mat, smooth=False)


def rake(x, y_half, z_low, z_high, floor_z, mat):
    """The smoke rake: a slim streamlined bar across the stream on two stems, at x."""
    v, f = [], []
    for zz in (z_low, z_high):
        bv, bf = kmesh.box(x - 0.025, x + 0.01, -y_half, y_half, zz - 0.006, zz + 0.006, base=len(v))
        v += bv
        f += bf
    for yy in (-y_half, y_half):
        bv, bf = kmesh.box(x - 0.02, x + 0.005, yy - 0.012, yy + 0.012, floor_z, z_high + 0.006, base=len(v))
        v += bv
        f += bf
    return kmesh.make("Smoke rake", v, f, mat, smooth=False)
