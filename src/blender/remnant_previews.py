"""Preview renders for remnants.py (3/4, top and game-distance views). Called by remnants.py with --previews DIR.

Parts are placed exactly as the page places them (rebuildHtRemnantInstances in files/avatar/index.html), converted
from three.js (Y-up) to Blender (Z-up), so the previews show the in-game arrangement, not a separate staging.
"""

import math
import os

import bpy
from mathutils import Matrix, Vector

C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # three.js (x, y, z) -> Blender (x, -z, y)


def three_matrix(pos, rot):
    rx, ry, rz = rot
    return Matrix.Translation(Vector(pos)) @ Matrix.Rotation(rx, 4, "X") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rz, 4, "Z")


def place(src, name, pos, rot, coll):
    ob = bpy.data.objects.new(name, src.data)
    ob.matrix_world = C @ three_matrix(pos, rot) @ C.inverted()
    coll.objects.link(ob)
    return ob


def vcol_material(name, blend=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Color"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    if blend:
        nt.links.new(attr.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    return mat


def flat_material(name, rgba, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.95
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    return mat


def tint_material(name, rgb):
    """Vertex colour x side tint, like the page's instanceColor."""
    mat = vcol_material(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = [n for n in nt.nodes if n.type == "ATTRIBUTE"][0]
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(attr.outputs["Color"], mul.inputs[6])
    mul.inputs[7].default_value = (*rgb, 1.0)
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    return mat


def srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h, k=1.0):
    return tuple(srgb_to_lin(((h >> s) & 255) / 255.0) * k for s in (16, 8, 0))


def ground(coll):
    bpy.ops.mesh.primitive_plane_add(size=60)
    g = bpy.context.active_object
    for c in g.users_collection:
        c.objects.unlink(g)
    coll.objects.link(g)
    g.data.materials.append(flat_material("ground", (0.11, 0.10, 0.065, 1)))
    return g


def camera(coll, loc, target, lens=50, ortho=None):
    cam = bpy.data.cameras.new("cam")
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    cam.lens = lens
    ob = bpy.data.objects.new("cam", cam)
    coll.objects.link(ob)
    ob.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


def setup_scene():
    sc = bpy.context.scene
    try:
        sc.render.engine = "BLENDER_EEVEE"
    except Exception:
        sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.render.resolution_x = 900
    sc.render.resolution_y = 600
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    w = sc.world or bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.5, 0.58, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.2
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(50), 0, math.radians(35))
    sc.collection.objects.link(so)
    return sc


def render(sc, cam, path):
    sc.camera = cam
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"[remnants] preview {path}")


def render_all(objs, out_dir, hull_y0):
    os.makedirs(out_dir, exist_ok=True)
    for ob in objs.values():  # the exported originals stay out of the shots
        for c in ob.users_collection:
            c.objects.unlink(ob)
    sc = setup_scene()
    wreck_mat = vcol_material("wreck")
    for k in ("wreck_hull", "wreck_turret", "wreck_barrel"):
        objs[k].data.materials.clear()
        objs[k].data.materials.append(wreck_mat)
    objs["scorch"].data.materials.clear()
    objs["scorch"].data.materials.append(vcol_material("scorch", blend=True))
    base_mat = vcol_material("soldier_base")
    objs["soldier_base"].data.materials.clear()
    objs["soldier_base"].data.materials.append(base_mat)

    def shots(name, coll, centre, dist):
        cx, cy, cz = centre
        for view, loc, lens in (
            ("34", (cx + dist * 0.75, cy - dist * 0.85, cz + dist * 0.55), 50),
            ("top", (cx + 0.01, cy, cz + dist * 1.6), 50),
            ("game", (cx + dist * 3.0, cy - dist * 3.5, cz + dist * 2.6), 50),
        ):
            for other in bpy.data.collections:
                if other.name.startswith("shot_"):
                    other.hide_render = other is not coll
            cam = camera(coll, loc, centre, lens)
            render(sc, cam, os.path.join(out_dir, f"{name}_{view}.png"))

    # wreck variants, seeds as in the page: s < 0.5 -> A (turret askew), else B (turret blown off)
    for name, s in (("wreck_A", 0.3), ("wreck_B", 0.62)):
        coll = bpy.data.collections.new("shot_" + name)
        sc.collection.children.link(coll)
        ground(coll)
        place(objs["scorch"], "scorch", (0, 0.06, 0), (0, s * 6.28, 0), coll)
        place(objs["wreck_hull"], "hull", (0, hull_y0, 0), (0.07 * (s - 0.5), 0, 0.09 * (0.5 - s)), coll)
        # same numbers as HT_REMNANT_REAL.place in files/avatar/index.html
        if s < 0.5:
            ty = (s - 0.25) * 2.4
            tx, tz = -0.69, 0.3
            place(objs["wreck_turret"], "turret", (tx, 1.82, tz), (0.2, ty, -0.18), coll)
            place(objs["wreck_barrel"], "barrel", (tx + 2.0 * math.cos(ty), 1.75, tz - 2.0 * math.sin(ty)), (0, ty, -0.2), coll)
        else:
            side = 1 if s < 0.75 else -1
            place(objs["wreck_turret"], "turret", (-1.66, 0.48, side * 3.1), (0.55 * side, 1.1 * (s - 0.5), 0.3), coll)
            place(objs["wreck_barrel"], "barrel", (-0.55, 0.25, side * 6.2), (0, side * 2.3, 0.08), coll)
        shots(name, coll, (0, 0, 0.9), 11.0)

    for side, hexv in (("west", 0x991B1B), ("east", 0x0E7490)):
        coll = bpy.data.collections.new("shot_soldier_" + side)
        sc.collection.children.link(coll)
        ground(coll)
        bpy.ops.mesh.primitive_circle_add(vertices=28, radius=2.1, fill_type="NGON")
        d = bpy.context.active_object
        for c in d.users_collection:
            c.objects.unlink(d)
        coll.objects.link(d)
        d.location.z = 0.03
        d.data.materials.append(flat_material("decal", (*hex_lin(0xB91C1C), 1), alpha=0.62))
        t = place(objs["soldier_tint"], "tint", (0, 0.02, 0), (0, 0.4, 0), coll)
        t.data = t.data.copy()
        t.data.materials.clear()
        t.data.materials.append(tint_material("tint_" + side, hex_lin(hexv, 0.8)))
        place(objs["soldier_base"], "base", (0, 0.02, 0), (0, 0.4, 0), coll)
        shots("soldier_" + side, coll, (0, 0, 0.2), 3.0)
