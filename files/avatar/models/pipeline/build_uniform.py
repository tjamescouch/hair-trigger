"""Stage B for game variants (commander): uniform, modelled gear, game budget.

Kaldera's stage B is bake_expressions.py (face morphs). The commander has no face morphs:
the game never drives her face. This stage instead
  1. bakes the body shape into the mesh (drops all shape keys) and deletes masked vertices,
  2. recolours the CC0 man's suit into an olive service uniform, darkens the hair to
     salt-and-pepper, and rescales every texture to the variant's `max_texture`,
  3. decimates to the game budget,
  4. models the gear from scratch: peaked officer's cap with visor, cord and badge, shoulder
     boards with stars, ribbon bars, belt with buckle, holster. Every piece is weighted to
     the rig (rigid to a bone, or weights copied from the suit), so it moves with the body.
  5. renders preview PNGs (rest pose as shipped, and an arms-down pose that checks the gear
     follows the bones).
Insignia are generic and fictional: plain five-pointed stars, invented ribbon colours.
The trim material `cmdr_gear_trim` (cap band, shoulder-board piping) is meant to be
recoloured per side by the game (West red-orange, East teal).
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variants import current, work_dir
from common import delete_masked_verts

V = current()
WORK = work_dir(V)

import bpy, bmesh, traceback
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree

IN_BLEND = WORK + f"/{V['name']}_stageA.blend"
OUT_BLEND = WORK + f"/{V['name']}_stageB.blend"
TEX_DIR = WORK + "/textures"
os.makedirs(TEX_DIR, exist_ok=True)

OLIVE = (0.30, 0.33, 0.19)       # service-uniform olive (sRGB)
KHAKI = (0.74, 0.68, 0.52)       # shirt
TRIM_WEST = (0.93, 0.36, 0.14)   # default trim: West red-orange (game recolours per side)


def srgb_to_lin(c):
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


# --------------------------------------------------------------------------- textures
def load_pixels(path, size):
    img = bpy.data.images.load(path, check_existing=False)
    if img.size[0] != size:
        img.scale(size, size)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(size, size, 4)
    bpy.data.images.remove(img)
    return px


def save_pixels(px, name, alpha):
    """Store an RGBA float array as a packed image: JPEG when opaque, PNG with alpha."""
    h, w, _ = px.shape
    img = bpy.data.images.new(name, w, h, alpha=alpha)
    img.pixels.foreach_set(np.clip(px, 0, 1).astype(np.float32).ravel())
    ext = ".png" if alpha else ".jpg"
    img.filepath_raw = f"{TEX_DIR}/{name}{ext}"
    img.file_format = 'PNG' if alpha else 'JPEG'
    if not alpha:
        bpy.context.scene.render.image_settings.quality = 88
    img.save()
    img.source = 'FILE'
    img.filepath = img.filepath_raw
    img.reload()
    img.pack()
    return img


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def recolour_suit(px):
    """Gradient-map the black suit / white shirt / striped tie into olive / khaki / dark olive."""
    rgb = px[..., :3]
    L = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sat = rgb.max(-1) - rgb.min(-1)
    n = px.shape[0]
    yy, xx = np.mgrid[0:n, 0:n] / n          # image rows run bottom-up in Blender
    top = 1.0 - yy
    tie_box = (xx > 0.35) & (xx < 0.49) & (top > 0.05) & (top < 0.32)
    tie = dilate(tie_box & (sat > 0.08), max(2, n // 256)) & tie_box
    shade = np.clip(L / 0.20, 0.35, 1.6) ** 0.8
    fabric = np.array(OLIVE, np.float32) * shade[..., None]
    shirt = np.array(KHAKI, np.float32) * np.clip(L / 0.92, 0.5, 1.05)[..., None]
    w = smoothstep(0.35, 0.65, L)[..., None]
    out = fabric * (1 - w) + shirt * w
    tie_col = np.array(OLIVE, np.float32) * 0.62 * np.clip(L / 0.5, 0.7, 1.2)[..., None]
    out = np.where(tie[..., None], tie_col, out)
    res = px.copy()
    res[..., :3] = out
    res[..., 3] = 1.0
    return res


def recolour_hair(px):
    """Salt-and-pepper charcoal; keeps the strand alpha."""
    L = px[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dark = np.array([0.075, 0.065, 0.06], np.float32)
    grey = np.array([0.50, 0.49, 0.48], np.float32)
    t = np.clip(L, 0, 1) ** 2.2 * 0.75
    res = px.copy()
    res[..., :3] = dark * (1 - t[..., None]) + grey * t[..., None]
    return res


def ribbon_atlas(n=64):
    """Nine invented ribbon patterns (fictional decorations), 3x3 cells."""
    pats = [
        [(0.55, 0.10, 0.12), (0.95, 0.85, 0.40), (0.55, 0.10, 0.12)],
        [(0.10, 0.25, 0.55), (0.92, 0.92, 0.90), (0.10, 0.25, 0.55), (0.92, 0.92, 0.90), (0.10, 0.25, 0.55)],
        [(0.15, 0.40, 0.20), (0.85, 0.65, 0.15), (0.15, 0.40, 0.20)],
        [(0.92, 0.80, 0.30), (0.45, 0.10, 0.30), (0.92, 0.80, 0.30)],
        [(0.75, 0.30, 0.10), (0.10, 0.10, 0.10), (0.75, 0.30, 0.10)],
        [(0.20, 0.55, 0.60), (0.95, 0.95, 0.95), (0.85, 0.20, 0.15), (0.95, 0.95, 0.95), (0.20, 0.55, 0.60)],
        [(0.35, 0.20, 0.50), (0.80, 0.80, 0.85), (0.35, 0.20, 0.50)],
        [(0.10, 0.30, 0.15), (0.90, 0.40, 0.10), (0.10, 0.30, 0.15), (0.90, 0.40, 0.10), (0.10, 0.30, 0.15)],
        [(0.65, 0.55, 0.20), (0.20, 0.20, 0.45), (0.65, 0.55, 0.20)],
    ]
    px = np.zeros((n, n, 4), np.float32)
    px[..., 3] = 1
    c = n // 3
    for i, pat in enumerate(pats):
        r, col = divmod(i, 3)
        y0, x0 = (2 - r) * c, col * c
        widths = np.linspace(0, c, len(pat) + 1).astype(int)
        for k, colr in enumerate(pat):
            px[y0:y0 + c, x0 + widths[k]:x0 + widths[k + 1], :3] = colr
    return px, pats


# --------------------------------------------------------------------------- materials
def principled(name, color=None, image=None, rough=0.8, metal=0.0, alpha_image=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_image:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            m.blend_method = 'CLIP' if hasattr(m, "blend_method") else None
    else:
        bsdf.inputs["Base Color"].default_value = (*srgb_to_lin(color), 1.0)
    m.use_backface_culling = not alpha_image
    return m


def first_image(obj):
    for m in obj.data.materials:
        if m and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image and "normal" not in n.image.name.lower():
                    return bpy.path.abspath(n.image.filepath)
    raise RuntimeError("no diffuse image on " + obj.name)


def set_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


# --------------------------------------------------------------------------- geometry
def mesh_obj(name, verts, faces, mats, face_mats=None, uvs=None, groups=None):
    """groups: {bone_name: [weight per vertex]}"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in mats:
        me.materials.append(m)
    if face_mats is not None:
        me.polygons.foreach_set("material_index", face_mats)
    uvl = me.uv_layers.new(name="UVMap")
    if uvs is not None:
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    if groups:
        for bone, ws in groups.items():
            vg = ob.vertex_groups.new(name=bone)
            for i, w in enumerate(ws):
                if w > 0:
                    vg.add([i], float(w), 'REPLACE')
    for p in me.polygons:
        p.use_smooth = False
    return ob


class Builder:
    """Accumulates verts/faces/material slots for one gear piece."""
    def __init__(self):
        self.v, self.f, self.fm, self.uv = [], [], [], []

    def add_vert(self, p, uv=(0.0, 0.0)):
        self.v.append(Vector(p))
        self.uv.append(uv)
        return len(self.v) - 1

    def face(self, idx, mat):
        self.f.append(list(idx))
        self.fm.append(mat)

    def loft(self, rings, mat_per_band, closed=True):
        """rings: list of lists of points (same length). Quads between consecutive rings."""
        ids = [[self.add_vert(p) for p in r] for r in rings]
        n = len(rings[0])
        for k in range(len(rings) - 1):
            for i in range(n if closed else n - 1):
                j = (i + 1) % n
                self.face([ids[k][i], ids[k][j], ids[k + 1][j], ids[k + 1][i]], mat_per_band[k])
        return ids

    def fan(self, ring_ids, centre, mat, flip=False):
        c = self.add_vert(centre)
        n = len(ring_ids)
        for i in range(n):
            j = (i + 1) % n
            self.face([ring_ids[i], ring_ids[j], c] if not flip else [ring_ids[j], ring_ids[i], c], mat)

    def bevel_box(self, size, frame, mat, bevel=0.004, segments=2):
        """A box with bevelled edges, placed by a 4x4 frame (local x,y,z axes, origin)."""
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
        bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bevel, segments=segments,
                        affect='EDGES', profile=0.5)
        bmesh.ops.transform(bm, matrix=frame, verts=bm.verts)
        base = len(self.v)
        for vv in bm.verts:
            self.add_vert(vv.co)
        for ff in bm.faces:
            self.face([base + vv.index for vv in ff.verts], mat)
        bm.free()

    def star(self, frame, R, mat, h=0.0018, lift=0.0016, ratio=0.45, points=5):
        """Faceted five-pointed star lying in the frame's xy plane, point along +y."""
        outline = []
        for k in range(points * 2):
            a = math.pi / 2 + k * math.pi / points
            r = R if k % 2 == 0 else R * ratio
            outline.append(Vector((r * math.cos(a), r * math.sin(a), 0)))
        bot = [self.add_vert(frame @ p) for p in outline]
        top = [self.add_vert(frame @ (p + Vector((0, 0, h)))) for p in outline]
        n = len(outline)
        for i in range(n):
            j = (i + 1) % n
            self.face([bot[i], bot[j], top[j], top[i]], mat)
        self.fan(top, frame @ Vector((0, 0, h + lift)), mat)
        self.face(list(reversed(bot)), mat)

    def disc(self, frame, R, mat, h=0.002, seg=12):
        ring = [Vector((R * math.cos(2 * math.pi * k / seg), R * math.sin(2 * math.pi * k / seg), 0)) for k in range(seg)]
        bot = [self.add_vert(frame @ p) for p in ring]
        top = [self.add_vert(frame @ (p * 0.8 + Vector((0, 0, h)))) for p in ring]
        for i in range(seg):
            j = (i + 1) % seg
            self.face([bot[i], bot[j], top[j], top[i]], mat)
        self.fan(top, frame @ Vector((0, 0, h * 1.3)), mat)

    def obj(self, name, mats, groups=None):
        ob = mesh_obj(name, self.v, self.f, mats, self.fm, self.uv, groups)
        # consistent outward normals: the game renders opaque materials single-sided
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ob.data)
        bm.free()
        return ob


def frame_from(origin, x, z):
    """Orthonormal frame with local +z along z and local +x close to x."""
    z = Vector(z).normalized()
    x = (Vector(x) - z * Vector(x).dot(z)).normalized()
    y = z.cross(x)
    m = Matrix.Identity(4)
    for r in range(3):
        m[r][0], m[r][1], m[r][2], m[r][3] = x[r], y[r], z[r], origin[r]
    return m


def bvh_of(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(obj, dg)


def radial_profile(bvhs, axis_xy, z_values, n_ang, r_far=0.6):
    """Max distance from the vertical axis at which any bvh is hit, per angle (rays inward)."""
    out = np.zeros(n_ang)
    for i in range(n_ang):
        a = 2 * math.pi * i / n_ang
        d = Vector((math.cos(a), math.sin(a), 0))
        best = 0.0
        for z in z_values:
            o = Vector((axis_xy[0], axis_xy[1], z)) + d * r_far
            for bvh in bvhs:
                hit = bvh.ray_cast(o, -d, r_far)
                if hit[0] is not None:
                    best = max(best, r_far - hit[3])
        out[i] = best
    return out


def smooth_circ(r, k=1):
    out = r.copy()
    for s in range(1, k + 1):
        out = np.maximum(out, 0.5 * (np.roll(r, s) + np.roll(r, -s)))
    return out


def decimate(obj, ratio):
    if ratio >= 1:
        return
    m = obj.modifiers.new("Decimate", 'DECIMATE')
    m.ratio = ratio
    m.use_collapse_triangulate = False
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_move_to_index(modifier=m.name, index=0)
    bpy.ops.object.modifier_apply(modifier=m.name)


def transfer_weights(dst, src):
    m = dst.modifiers.new("DT", 'DATA_TRANSFER')
    m.object = src
    m.use_vert_data = True
    m.data_types_verts = {'VGROUP_WEIGHTS'}
    m.vert_mapping = 'POLYINTERP_NEAREST'
    m.layers_vgroup_select_src = 'ALL'
    m.layers_vgroup_select_dst = 'NAME'
    bpy.context.view_layer.objects.active = dst
    bpy.ops.object.datalayout_transfer(modifier=m.name)
    bpy.ops.object.modifier_apply(modifier=m.name)


def tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


try:
    bpy.ops.wm.open_mainfile(filepath=IN_BLEND)
    for name in ("Cube", "Camera", "Light", "PreviewCam", "Key", "Fill"):
        o = bpy.data.objects.get(name)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    rig = bpy.data.objects["Human.rig"]
    body = bpy.data.objects["Human"]
    meshes = {o.name: o for o in bpy.data.objects if o.type == 'MESH'}
    find = lambda key: next(o for n, o in meshes.items() if key in n)
    suit, boots = find("elegantsuit"), find("shoes03")
    hair, brows, eyes = find("ponytail01"), find("eyebrow"), find("low-poly")

    # ---- 1. bake the body shape, drop every shape key, delete masked verts ----
    for o in meshes.values():
        if o.data.shape_keys:
            bpy.context.view_layer.objects.active = o
            o.select_set(True)
            bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    delete_masked_verts(body)

    # ---- 2. measurements on the rest pose (before decimation, so fits are exact) ----
    bw = [body.matrix_world @ v.co for v in body.data.vertices]
    brow_top = max((brows.matrix_world @ v.co).z for v in brows.data.vertices)
    head_top = max(p.z for p in bw)
    head_pts = [p for p in bw if p.z > brow_top]
    head_y = sum(p.y for p in head_pts) / len(head_pts)
    print("MEASURE brow_top %.3f head_top %.3f head_y %.3f" % (brow_top, head_top, head_y))
    bvh_body, bvh_hair, bvh_suit = bvh_of(body), bvh_of(hair), bvh_of(suit)

    # ---- 3. materials and textures ----
    T = V["max_texture"]
    skin_img = save_pixels(load_pixels(first_image(body), T), "cmdr_skin", False)
    suit_img = save_pixels(recolour_suit(load_pixels(first_image(suit), T)), "cmdr_uniform", False)
    hair_img = save_pixels(recolour_hair(load_pixels(first_image(hair), T // 2)), "cmdr_hair", True)
    boot_px = load_pixels(first_image(boots), T // 2)
    boot_px[..., :3] *= 0.8
    boot_img = save_pixels(boot_px, "cmdr_boots", False)
    eye_img = save_pixels(load_pixels(first_image(eyes), T // 4), "cmdr_eyes", False)
    brow_img = save_pixels(load_pixels(first_image(brows), T // 4), "cmdr_brows", True)
    rib_px, _ = ribbon_atlas(64)
    rib_img = save_pixels(rib_px, "cmdr_gear_ribbons", False)

    set_material(body, principled("cmdr_skin", image=skin_img, rough=0.6))
    set_material(suit, principled("cmdr_uniform", image=suit_img, rough=0.85))
    set_material(boots, principled("cmdr_boots", image=boot_img, rough=0.3))
    set_material(hair, principled("cmdr_hair", image=hair_img, rough=0.7, alpha_image=True))
    set_material(eyes, principled("cmdr_eyes", image=eye_img, rough=0.2))
    set_material(brows, principled("cmdr_brows", image=brow_img, rough=0.8, alpha_image=True))
    M_OLIVE = principled("cmdr_gear_olive", OLIVE, rough=0.85)
    M_LEATHER = principled("cmdr_gear_leather", (0.07, 0.045, 0.03), rough=0.35)
    M_GOLD = principled("cmdr_gear_gold", (0.88, 0.68, 0.30), rough=0.35, metal=0.7)
    M_VISOR = principled("cmdr_gear_visor", (0.02, 0.02, 0.022), rough=0.45)
    M_TRIM = principled("cmdr_gear_trim", TRIM_WEST, rough=0.6)
    M_RIB = principled("cmdr_gear_ribbons", image=rib_img, rough=0.7)
    GEAR_MATS = [M_OLIVE, M_LEATHER, M_GOLD, M_VISOR, M_TRIM, M_RIB]
    OL, LE, GO, VI, TR, RI = range(6)

    gear = []

    # ---- 4a. peaked officer's cap (rigid to the head bone) ----
    NA = 48
    zb = brow_top + 0.018                       # band bottom: just above the brows
    z_scan = np.linspace(zb, head_top + 0.02, 10)
    r_scalp = radial_profile([bvh_body], (0, head_y), z_scan, NA)
    r_hair = np.minimum(radial_profile([bvh_hair], (0, head_y), z_scan, NA), r_scalp + 0.025)
    r_cap = smooth_circ(np.maximum(r_scalp + 0.008, r_hair + 0.004), 2)
    H = max(0.10, head_top + 0.025 - zb)
    angs = [2 * math.pi * i / NA for i in range(NA)]
    dirs = [Vector((math.cos(a), math.sin(a), 0)) for a in angs]
    front = [max(0.0, -math.sin(a)) for a in angs]     # 1 at the face (-Y), 0 behind
    axis = Vector((0, head_y, 0))

    def ring(scale, dz, lift=0.0, extra=0.0):
        return [axis + d * (r_cap[i] * scale + extra) + Vector((0, 0, zb + dz + lift * front[i] ** 2))
                for i, d in enumerate(dirs)]
    cap = Builder()
    # band (trim colour), then the crown flaring out into the raised "saddle" at the front
    prof = [(1.0, 0.0, 0.0), (1.0, 0.040, 0.0), (1.02, 0.046, 0.004), (1.10, 0.060, 0.012),
            (1.20, H * 0.80, 0.022), (1.235, H * 0.88, 0.026), (1.22, H * 0.94, 0.027),
            (1.14, H * 0.985, 0.026), (0.95, H, 0.024)]
    rings_ = [ring(s, dz, lift) for s, dz, lift in prof]
    ids = cap.loft(rings_, [TR, OL, OL, OL, OL, OL, OL, OL])
    cap.fan(ids[-1], axis + Vector((0, 0, zb + H + 0.003)) + Vector((0, -0.01, 0.018)), OL)
    cap.fan(list(reversed(ids[0])), axis + Vector((0, 0, zb + 0.02)), OL)  # closes the inside
    # visor: front arc, 4 mm thick, angled down ~25 deg, bevelled lip
    vis = [i for i in range(NA) if front[i] > 0.25]
    vis.sort(key=lambda i: math.cos(angs[i]))
    depth = lambda i: 0.056 * ((front[i] - 0.25) / 0.75) ** 0.6
    top_in = [axis + dirs[i] * (r_cap[i] + 0.002) + Vector((0, 0, zb + 0.001)) for i in vis]
    top_out = [p + dirs[i] * depth(i) + Vector((0, 0, -depth(i) * 0.62)) for p, i in zip(top_in, vis)]
    t = Vector((0, 0, -0.004))
    rows = [top_in, top_out, [p + t * 0.5 + dirs[i] * 0.002 for p, i in zip(top_out, vis)],
            [p + t for p in top_out], [p + t for p in top_in]]
    cap.loft(rows, [VI, VI, VI, VI], closed=False)
    # chin cord: thin gold strip across the band above the visor, with side buttons
    cord = [i for i in vis if front[i] > 0.3]
    c_lo = [axis + dirs[i] * (r_cap[i] + 0.0035) + Vector((0, 0, zb + 0.008)) for i in cord]
    c_hi = [p + Vector((0, 0, 0.007)) for p in c_lo]
    c_lo_in = [axis + dirs[i] * (r_cap[i] + 0.0005) + Vector((0, 0, zb + 0.008)) for i in cord]
    c_hi_in = [p + Vector((0, 0, 0.007)) for p in c_lo_in]
    cap.loft([c_lo_in, c_lo, c_hi, c_hi_in], [GO, GO, GO], closed=False)
    for end in (cord[0], cord[-1]):
        p = axis + dirs[end] * (r_cap[end] + 0.004) + Vector((0, 0, zb + 0.0115))
        cap.disc(frame_from(p, Vector((0, 0, 1)).cross(dirs[end]), dirs[end]), 0.006, GO, h=0.003)
    # badge: fictional star in a ring, on the raised front of the crown
    fi = min(range(NA), key=lambda i: math.sin(angs[i]))
    fz = zb + 0.056
    p = axis + dirs[fi] * (r_cap[fi] * 1.07 + 0.003) + Vector((0, 0, fz))
    n = (dirs[fi] + Vector((0, 0, 0.35))).normalized()
    bf = frame_from(p, Vector((1, 0, 0)), n)
    cap.disc(bf, 0.019, GO, h=0.002, seg=20)
    cap.star(bf @ Matrix.Translation((0, 0, 0.0028)), 0.014, OL, h=0.0012, lift=0.0012)
    cap_obj = cap.obj("Gear.cap", GEAR_MATS, {"head": [1.0] * len(cap.v)})
    gear.append(cap_obj)
    # hair hidden under the cap is deleted (saves triangles, no poke-through)
    hw = hair.matrix_world
    kill = []
    for v in hair.data.vertices:
        p = hw @ v.co
        if p.z < zb + 0.004:
            continue
        rel = Vector((p.x, p.y - head_y, 0))
        a = math.atan2(rel.y, rel.x) % (2 * math.pi)
        i = int(round(a / (2 * math.pi) * NA)) % NA
        if rel.length < r_cap[i] * 1.15:
            kill.append(v.index)
    bpy.context.view_layer.objects.active = hair
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    for i in kill:
        hair.data.vertices[i].select = True
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.delete(type='VERT')
    bpy.ops.object.mode_set(mode='OBJECT')
    print("HAIR_UNDER_CAP_DELETED", len(kill))

    # ---- 4b. shoulder boards: dark field, trim piping, three stars (clavicle -> shoulder weights) ----
    for side, s in (("L", 1.0), ("R", -1.0)):
        cl = rig.data.bones["clavicle." + side]
        sh = rig.data.bones["shoulder01." + side]
        x0, x1 = s * 0.075, s * (abs(sh.tail_local.x) + 0.01)
        L = abs(x1 - x0)
        NU = 10
        ridge = []
        for k in range(NU + 1):
            x = x0 + (x1 - x0) * k / NU
            best = None
            for y in np.linspace(-0.09, 0.03, 25):
                hit = bvh_suit.ray_cast(Vector((x, y, 2.0)), Vector((0, 0, -1)), 1.0)
                if hit[0] is not None and (best is None or hit[0].z > best.z):
                    best = hit[0]
            ridge.append(best)
        yc = sum(p.y for p in ridge) / len(ridge)
        W, TH, RND = 0.052, 0.007, 0.026
        bd = Builder()

        def surf_z(u, v):
            k = min(NU, max(0, int(round(u / L * NU))))
            x = x0 + (x1 - x0) * u / L
            zs = []
            for vv in (-W / 2, -W / 4, 0.0, W / 4, W / 2):   # flat across: rest on the highest point
                hit = bvh_suit.ray_cast(Vector((x, yc + vv, 2.0)), Vector((0, 0, -1)), 1.0)
                zs.append(hit[0].z if hit[0] is not None else ridge[k].z)
            return max(zs) + 0.0025

        # outline: rounded (pointed-arch) inner end at u=0, square outer end at u=L
        outline = []
        for k in range(9):
            a = math.pi / 2 + math.pi * k / 8
            outline.append((RND * (1 + math.cos(a)) * 0.9, -W / 2 * math.sin(a)))
        outline = outline + [(L, -W / 2), (L, W / 2)]
        def P(u, v, dz):
            x = x0 + (x1 - x0) * u / L
            return Vector((x, yc + v, surf_z(u, v) + dz))
        cen = (sum(u for u, _ in outline) / len(outline), 0.0)
        inset = lambda uv, d: (uv[0] + (cen[0] - uv[0]) * d / max(1e-6, abs(cen[0] - uv[0]) + abs(uv[1])) * 0.4,
                               uv[1] * (1 - d / (W / 2)))
        r_bot = [P(u, v, 0) for u, v in outline]
        r_mid = [P(u, v, TH * 0.75) for u, v in outline]
        r_top = [P(*inset((u, v), 0.0025), TH) for u, v in outline]
        ids = bd.loft([r_bot, r_mid, r_top], [TR, VI])   # trim-colour piping, dark field
        cu = sum(u for u, _ in outline) / len(outline)
        bd.fan(ids[-1], P(cu, 0, TH), VI)
        bd.fan(ids[0], P(cu, 0, 0), OL)
        # button at the inner end, three stars along the board
        bd.disc(frame_from(P(RND * 0.75, 0, TH), Vector((1, 0, 0)), Vector((0, 0, 1))), 0.0065, GO, h=0.003)
        for k, u in enumerate((0.42, 0.62, 0.82)):
            uu = L * u
            slope = math.atan2(surf_z(uu + 0.01, 0) - surf_z(uu - 0.01, 0), 0.02)
            zdir = Vector((-math.sin(slope) * s, 0, math.cos(slope)))
            fr = frame_from(P(uu, 0, TH + 0.0003), Vector((0, 1, 0)), zdir)
            bd.star(fr @ Matrix.Rotation(math.pi / 2 * s, 4, 'Z'), 0.0115, GO)
        w_sh = []
        for p in bd.v:
            t_ = min(1, max(0, (abs(p.x) - abs(x0)) / L))
            w_sh.append(t_)
        gear.append(bd.obj("Gear.board." + side, GEAR_MATS,
                           {"clavicle." + side: [1 - w for w in w_sh], "shoulder01." + side: w_sh}))

    # ---- 4c. ribbon bars, 3 rows x 3, wearer's left breast (rigid to upper chest) ----
    rb = Builder()
    RW, RH, RT = 0.031, 0.0095, 0.003
    shoulder_z = max(p.z for p in [bvh_suit.ray_cast(Vector((0.11, y, 2.0)), Vector((0, 0, -1)), 1.0)[0]
                                   for y in (-0.06, -0.04, -0.02)] if p is not None)
    zc0 = shoulder_z - 0.115
    for r in range(3):
        for c in range(3):
            x = 0.088 + (c - 1) * (RW + 0.0015)
            z = zc0 + r * (RH + 0.0012)
            hit = bvh_suit.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0)), 2.0)
            p, nrm = hit[0], hit[1]
            nrm = Vector((nrm.x * 0.5, nrm.y, nrm.z * 0.3)).normalized()
            base = len(rb.v)
            rb.bevel_box((RW, RH, RT), frame_from(p + nrm * (RT / 2 + 0.0025), Vector((1, 0, 0)), nrm),
                         RI, bevel=0.0007, segments=1)
            cell = r * 3 + c
            cu, cv = (cell % 3) / 3, 1 - (cell // 3 + 1) / 3
            for i in range(base, len(rb.v)):
                loc = frame_from(p, Vector((1, 0, 0)), nrm).inverted() @ rb.v[i]
                rb.uv[i] = (cu + (loc.x / RW + 0.5) * (1 / 3), cv + (loc.y / RH + 0.5) * (1 / 3))
    gear.append(rb.obj("Gear.ribbons", GEAR_MATS, {"spine01": [1.0] * len(rb.v)}))

    # ---- 4d. belt + buckle (weights copied from the suit), holster (rigid to hips) ----
    zw, BH = 1.035 * (head_top / 1.75), 0.045
    # rays start 0.22 m out: inside the waist-high sleeves/hands of the rest (A) pose, so they only hit the torso
    rbelt = smooth_circ(radial_profile([bvh_suit], (0, 0.0), np.linspace(zw - BH / 2, zw + BH / 2, 5), NA, r_far=0.22), 2)
    by = 0.0
    bl = Builder()
    dz = lambda z: Vector((0, 0, z))
    bring = lambda off, z: [Vector((0, by, 0)) + d * (rbelt[i] + off) + dz(z) for i, d in enumerate(dirs)]
    TB = 0.005
    ids = bl.loft([bring(-0.004, zw - BH / 2), bring(0.002, zw - BH / 2), bring(TB, zw - BH / 2 + 0.003),
                   bring(TB, zw + BH / 2 - 0.003), bring(0.002, zw + BH / 2), bring(-0.004, zw + BH / 2)],
                  [LE] * 5)
    fi = min(range(NA), key=lambda i: math.sin(angs[i]))
    bp = Vector((0, by, zw)) + dirs[fi] * (rbelt[fi] + TB + 0.004)
    bfr = frame_from(bp, Vector((1, 0, 0)), dirs[fi])
    bl.bevel_box((0.056, 0.046, 0.006), bfr, GO, bevel=0.0025, segments=2)
    bl.star(bfr @ Matrix.Translation((0, 0, 0.003)), 0.013, OL, h=0.0012, lift=0.001)
    belt_obj = bl.obj("Gear.belt", GEAR_MATS)
    transfer_weights(belt_obj, suit)
    gear.append(belt_obj)

    hd = Vector((-math.cos(math.radians(15)), math.sin(math.radians(15)), 0))   # wearer's right hip
    hz = [zw - BH / 2 - 0.02 - k * 0.03 for k in range(5)]
    rh = 0.0
    for z in hz:
        hit = bvh_suit.ray_cast(Vector((0, 0, z)) + hd * 0.24, -hd, 0.24)
        if hit[0] is not None:
            rh = max(rh, 0.24 - hit[3])
    hl = Builder()
    tang = Vector((0, 0, 1)).cross(hd)
    HT, HWD, HHT = 0.034, 0.062, 0.15
    centre = hd * (rh + HT / 2 + 0.004) + Vector((0, 0, zw + 0.005 - HHT / 2))
    hfr = frame_from(centre, tang, hd)
    hfr = Matrix.Translation(centre) @ Matrix.Rotation(math.radians(-6), 4, tang) @ Matrix.Translation(-centre) @ hfr
    hl.bevel_box((HWD, HHT, HT), hfr, LE, bevel=0.009, segments=2)
    flap = hfr @ Matrix.Translation((0, HHT / 2 - 0.022, HT / 2 - 0.004))
    hl.bevel_box((HWD + 0.006, 0.05, 0.012), flap, LE, bevel=0.004, segments=2)
    hl.disc(flap @ Matrix.Translation((0, -0.012, 0.006)), 0.006, GO, h=0.003)
    gear.append(hl.obj("Gear.holster", GEAR_MATS, {"root": [1.0] * len(hl.v)}))

    # ---- 5. game budget: decimate, join gear, parent to the rig ----
    for key, ratio in V["decimate"].items():
        for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith("Human")]:
            if (key == "Human" and o.name == "Human") or (key != "Human" and key in o.name):
                decimate(o, ratio)
    bpy.ops.object.select_all(action='DESELECT')
    for g in gear:
        g.select_set(True)
    bpy.context.view_layer.objects.active = gear[0]
    bpy.ops.object.join()
    gobj = bpy.context.view_layer.objects.active
    gobj.name = "Human.gear"
    gobj.data.name = "Human.gear"
    # smooth shading (the bevels keep the silhouettes clean)
    for p in gobj.data.polygons:
        p.use_smooth = True
    gobj.parent = rig
    mod = gobj.modifiers.new("Armature", 'ARMATURE')
    mod.object = rig
    rename = {suit: "Human.uniform", boots: "Human.boots", hair: "Human.hair", brows: "Human.brows", eyes: "Human.eyes"}
    for o, nm in rename.items():
        o.name = nm
    tot = 0
    for o in bpy.data.objects:
        if o.type == 'MESH':
            t_ = tri_count(o); tot += t_
            print("TRIS", o.name, t_)
    print("TRIS_TOTAL", tot)

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # ---- 6. previews ----
    sc = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    sc.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in engines else 'BLENDER_EEVEE'
    sc.view_settings.view_transform = 'AgX' if 'AgX' in [i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items] else 'Filmic'
    world = sc.world or bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.6, 0.66, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.data.materials.append(principled("ground", (0.36, 0.34, 0.28), rough=1.0))
    tgt = bpy.data.objects.new("tgt", None); sc.collection.objects.link(tgt)
    tgt.location = (0, 0, 1.0)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN'))
    sun.data.energy = 3.5; sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    sc.collection.objects.link(sun)
    cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam); sc.camera = cam

    def shot(name, az, height, dist, lens, aim_z, res=(720, 900)):
        a = math.radians(az)
        cam.location = (math.sin(a) * dist, -math.cos(a) * dist, height)
        d = Vector((0, 0, aim_z)) - cam.location
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        cd.lens = lens
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = f"{WORK}/preview_{name}.png"
        bpy.ops.render.render(write_still=True)

    shot("rest_front", 0, 1.0, 4.2, 50, 0.9)
    # natural stance for the remaining shots: arms down (also checks the gear follows the bones)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    for side, sgn in (("L", 1), ("R", -1)):
        for bname, ang in (("upperarm01." + side, 32), ("lowerarm01." + side, 0)):
            pb = rig.pose.bones[bname]
            pb.rotation_mode = 'QUATERNION'
            ax = rig.data.bones[bname].matrix_local.to_3x3().inverted() @ Vector((0, 1, 0))
            pb.rotation_quaternion = Quaternion(ax, math.radians(ang * sgn))
    bpy.ops.object.mode_set(mode='OBJECT')
    shot("front", 0, 1.0, 4.2, 50, 0.9)
    shot("side", 90, 1.0, 4.2, 50, 0.9)
    shot("threequarter", 35, 1.2, 4.0, 50, 0.95)
    shot("head", 30, 1.65, 1.1, 60, 1.52, (720, 720))
    shot("chest", 15, 1.35, 1.2, 50, 1.25, (720, 720))
    shot("back", 160, 1.3, 3.5, 50, 1.0)
    shot("shoulder", 55, 1.95, 0.9, 50, 1.40, (720, 720))
    shot("game_distance", 40, 9.0, 30.0, 50, 0.9, (640, 400))
    print("DONE_OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
