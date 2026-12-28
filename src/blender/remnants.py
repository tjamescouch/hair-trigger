"""Remnant meshes for the opt-in "Keep destroyed units" setting (files/avatar/index.html, ensureHtRemnantMeshes).

Made from scratch in Blender (no downloaded assets), fully scripted and headless:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P src/blender/remnants.py -- \
        --out files/avatar/models/remnants.glb [--previews DIR]

Writes one small .glb with these named meshes (vertex colours only, no textures, no normals: the page shades the
wreck flat and computes smooth normals for the figure):

  wreck_hull     burnt-out tank hull with both tracks: one track intact with road wheels missing, the other broken
                 and thrown flat on the ground, scorched and buckled hatch, empty turret ring. Origin at the hull
                 centre, 0.95 m above the ground (the old box hull's centre), +X forward like the live tank.
  wreck_turret   charred turret with a blown-open cupola hatch. Origin at its centre (like the old box turret).
  wreck_barrel   gun barrel bent down near the middle. Origin at the breech, along +X (like the old cylinder).
                 The page places turret and barrel per wreck: on the hull, askew with the barrel drooping
                 (variant A), or blown off and lying beside the hull (variant B).
  scorch         irregular flat scorch mark (about 13 x 9 m) (RGBA vertex colours, alpha fades to 0 at the rim) for under a wreck.
  soldier_tint   helmet and uniform of a figure lying on its back: white vertex colours, tinted per side in game.
  soldier_base   face, hands, boots, belt and rifle of the same figure (fixed vertex colours).

The live tank (createCnCCombatUnit in index.html) is boxes: treads 5.2 x 1.1 x 0.92 at z = +-1.55, hull
4.6 x 1.15 x 2.35, turret 2.35 x 0.92 x 1.95, barrel 3.6 long; the heavy tank is the same model scaled 1.35, so
one wreck serves both (the page scales remnants by the unit's scale). Everything is modelled at real scale in
metres (LX, TURRET_SX/SY, BARREL_LEN, SOLDIER_LEN below): MBT wreck about 7 m over the tracks and 3.6 m wide,
figure 1.8 m. The live units were drawn oversized when this was made (troop about 2.9 m, tank 5.2 x 4 m).

Blender is Z-up; the glTF exporter writes Y-up, so Blender (x, y, z) becomes three.js (x, z, -y).
"""

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


OUT = arg("--out", os.path.join(os.path.dirname(__file__), "..", "..", "files", "avatar", "models", "remnants.glb"))
PREVIEWS = arg("--previews")

HULL_Y0 = 0.95  # hull origin height above the ground (matches the page's hull placement)

# Real scale, in metres. A main battle tank is about 7 m long over the tracks (9-10 m with the gun forward),
# 3.6 m wide and 2.3-2.4 m tall; a soldier is about 1.8 m. The old box tank was 5.2 m long and 4 m wide, so the
# wreck keeps its heights and is stretched along X (LX) and narrowed (track centres at 1.4 m). The page reads the
# same numbers (HT_REMNANT_REAL in files/avatar/index.html).
LX = 1.38            # hull/track length factor: tracks 5.08 m -> 7.0 m
TURRET_SX, TURRET_SY = 1.3, 0.95   # turret 2.35 x 1.95 m -> 3.05 x 1.85 m
BARREL_LEN = 5.0     # gun barrel length (m)
SOLDIER_LEN = 1.8    # head to heel of the lying figure (m)


# ---------------------------------------------------------------------------------------------------------------
# Small mesh-building kit: each part is built in its own bmesh, optionally bevelled, then appended to a target
# bmesh with a colour function evaluated per vertex (POINT colours keep vertices shared, so the file stays small).
# ---------------------------------------------------------------------------------------------------------------
class Builder:
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.col = {}  # vert index -> RGBA

    def add(self, part, color_fn, matrix=None):
        if matrix is not None:
            part.transform(matrix)
        remap = {}
        for v in part.verts:
            nv = self.bm.verts.new(v.co)
            remap[v.index] = nv
            self.col[len(self.bm.verts) - 1] = None
        part.verts.index_update()
        part.normal_update()
        self.bm.verts.index_update()
        for v in part.verts:
            n = v.normal.copy()
            c = color_fn(v.co.copy(), n)
            self.col[remap[v.index].index] = tuple(c) + ((1.0,) if len(c) == 3 else ())
        for f in part.faces:
            try:
                self.bm.faces.new([remap[v.index] for v in f.verts])
            except ValueError:
                pass
        part.free()

    def to_object(self, smooth=False, shift=Vector((0, 0, 0)), scale=(1.0, 1.0, 1.0)):
        me = bpy.data.meshes.new(self.name)
        bmesh.ops.translate(self.bm, verts=self.bm.verts, vec=shift)
        bmesh.ops.scale(self.bm, vec=scale, verts=self.bm.verts)
        self.bm.verts.index_update()
        self.bm.to_mesh(me)
        attr = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        for i, c in self.col.items():
            attr.data[i].color = c
        me.color_attributes.active_color = attr
        for p in me.polygons:
            p.use_smooth = smooth
        ob = bpy.data.objects.new(self.name, me)
        bpy.context.scene.collection.objects.link(ob)
        self.bm.free()
        return ob


def bevel(bm, width, segs=1, min_angle=0.5):
    bm.normal_update()
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > min_angle]
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=width, offset_type="OFFSET", segments=segs, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    return bm


def box(sx, sy, sz, bev=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bev:
        bevel(bm, bev)
    return bm


def cyl(r1, r2, depth, segs=12, bev=0.0):
    """Cylinder along Z, centred on the origin."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    if bev:
        bevel(bm, bev)
    return bm


def sphere(r, u=10, v=6):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r)
    return bm


def ico(r, sub=1):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    return bm


def prism(profile_xz, y0, y1, bev=0.0):
    """Extrude a closed XZ profile (counter-clockwise seen from -Y) between y0 and y1."""
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in profile_xz]
    b = [bm.verts.new((x, y1, z)) for x, z in profile_xz]
    n = len(profile_xz)
    bm.faces.new(a[::-1])
    bm.faces.new(b)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([a[i], a[j], b[j], b[i]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bev:
        bevel(bm, bev)
    return bm


def tube(points, radii, segs=10):
    """A tube through `points` (list of Vector) with per-point radius; capped at both ends."""
    bm = bmesh.new()
    rings = []
    for i, p in enumerate(points):
        d = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
        up = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
        s = d.cross(up).normalized()
        u = s.cross(d).normalized()
        ring = []
        for k in range(segs):
            a = 2 * math.pi * k / segs
            ring.append(bm.verts.new(p + radii[i] * (math.cos(a) * s + math.sin(a) * u)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for k in range(segs):
            k2 = (k + 1) % segs
            bm.faces.new([rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]])
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def limb(p0, p1, r0, r1, segs=8):
    return tube([Vector(p0), Vector(p1)], [r0, r1], segs)


def M(loc=(0, 0, 0), rot=(0, 0, 0), scale=None):
    m = Matrix.Translation(Vector(loc)) @ Matrix.Rotation(rot[2], 4, "Z") @ Matrix.Rotation(rot[1], 4, "Y") \
        @ Matrix.Rotation(rot[0], 4, "X")
    if scale is not None:
        m = m @ Matrix.Diagonal(Vector(tuple(scale) + (1.0,)))
    return m


# ---------------------------------------------------------------------------------------------------------------
# Colours (linear RGB). Burnt armour: charcoal, soot-black near the top and the turret ring, rust bloom on the
# flanks, a little grey-blue heat tint and dust near the ground, a few flecks of surviving olive paint.
# ---------------------------------------------------------------------------------------------------------------
def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def smooth(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


CHAR = (0.034, 0.030, 0.027)
SOOT = (0.006, 0.0055, 0.005)
RUST = (0.22, 0.068, 0.020)
RUST_DARK = (0.095, 0.034, 0.013)
ASH = (0.11, 0.105, 0.105)
HEAT = (0.035, 0.040, 0.055)
DUST = (0.10, 0.082, 0.058)
PAINT = (0.075, 0.08, 0.04)


def burnt(world_z_offset=0.0, rust_amt=1.0, soot_top=1.0):
    """Colour function for charred armour. `world_z_offset` converts part-local z to height above the ground."""
    def fn(p, n):
        z = p.z + world_z_offset
        q = p * 1.7
        r = noise.noise(q * 1.3 + Vector((3.1, 0.7, 5.2)))
        h = noise.noise(q * 0.6 + Vector((9.0, 2.0, 1.0)))
        c = CHAR
        c = mix(c, HEAT, 0.6 * smooth(0.1, 0.5, h))
        c = mix(c, PAINT, 0.8 * smooth(0.42, 0.55, noise.noise(q * 2.3 + Vector((1, 8, 2)))))
        side = 1.0 - abs(n.z)  # rust blooms on the flanks, where paint burnt off and water runs
        c = mix(c, RUST_DARK, rust_amt * smooth(-0.05, 0.25, r) * (0.5 + 0.5 * side))
        c = mix(c, RUST, rust_amt * smooth(0.25, 0.55, r) * side)
        c = mix(c, ASH, 0.5 * smooth(0.35, 0.6, noise.noise(q * 3.1 + Vector((4, 4, 4)))) * max(0.0, n.z))
        c = mix(c, SOOT, soot_top * smooth(0.9, 1.5, z) * (0.6 + 0.4 * max(0.0, n.z)))
        c = mix(c, DUST, 0.55 * (1 - smooth(0.05, 0.45, z)))
        return c
    return fn


def flat(c):
    return lambda p, n: c


def track_col(world_z_offset=0.0):
    def fn(p, n):
        r = noise.noise(p * 2.2 + Vector((7, 1, 3)))
        c = mix((0.016, 0.015, 0.014), RUST_DARK, smooth(-0.1, 0.3, r))
        c = mix(c, RUST, 0.6 * smooth(0.3, 0.6, r))
        return mix(c, DUST, 0.6 * (1 - smooth(0.02, 0.3, p.z + world_z_offset)))
    return fn


# ---------------------------------------------------------------------------------------------------------------
# Wreck hull (ground at z = 0 while building; shifted so the origin is HULL_Y0 above the ground)
# ---------------------------------------------------------------------------------------------------------------
TRACK_Y = 1.4
TRACK_W = 0.84
TRACK_CX = 2.1 * LX    # sprocket / idler x
TRACK_R = 0.44    # end radius of the track loop
TRACK_ZC = 0.45   # height of the loop's ends
WHEEL_X = (-2.3, -1.53, -0.77, 0.0, 0.77, 1.53, 2.3)


def track_path(n_links):
    """Points and tangent angles of link centres around the stadium-shaped loop (in the XZ plane)."""
    straight = 2 * TRACK_CX
    arc = math.pi * TRACK_R
    total = 2 * straight + 2 * arc
    out = []
    for i in range(n_links):
        s = total * i / n_links
        if s < straight:                       # bottom run, rear -> front
            out.append((-TRACK_CX + s, TRACK_ZC - TRACK_R, 0.0))
        elif s < straight + arc:                # front arc
            a = -math.pi / 2 + (s - straight) / TRACK_R
            out.append((TRACK_CX + TRACK_R * math.cos(a), TRACK_ZC + TRACK_R * math.sin(a), a + math.pi / 2))
        elif s < 2 * straight + arc:            # top run, front -> rear
            out.append((TRACK_CX - (s - straight - arc), TRACK_ZC + TRACK_R, math.pi))
        else:                                   # rear arc
            a = math.pi / 2 + (s - 2 * straight - arc) / TRACK_R
            out.append((-TRACK_CX + TRACK_R * math.cos(a), TRACK_ZC + TRACK_R * math.sin(a), a + math.pi / 2))
    return out, total / n_links


def build_hull():
    B = Builder("wreck_hull")
    col = burnt()

    # Hull body: a subdivided block shaped to a sloped glacis and a slightly bevelled rear, then dented.
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)

    def front_x(z):
        return 1.85 + (z - 0.45) / 0.5 * 0.5 if z <= 0.95 else 2.35 - (z - 0.95) / 0.45 * 0.75

    def rear_x(z):
        return -2.3 if z <= 1.15 else -2.3 + (z - 1.15) / 0.25 * 0.15

    for v in bm.verts:
        u, w, h = v.co
        z = 0.45 + (h + 1) / 2 * 0.95
        x = rear_x(z) + (u + 1) / 2 * (front_x(z) - rear_x(z))
        y = w * 1.0
        v.co = Vector((x * LX, y, z))
    for v in bm.verts:  # buckling: the top plate sags behind the turret ring, the flanks are dished in places
        x, y, z = v.co
        if z > 1.39:
            v.co.z -= 0.07 * max(0.0, noise.noise(Vector((x * 0.9, y * 0.9, 0.3)))) + 0.05 * math.exp(-((x / LX + 1.3) ** 2 + (y - 0.3) ** 2))
        if abs(y) > 0.98 and 0.6 < z < 1.3:
            v.co.y -= math.copysign(0.05 * max(0.0, noise.noise(Vector((x * 1.4, 0.0, z * 2.0)))), y)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bevel(bm, 0.035, min_angle=0.35)
    B.add(bm, col)

    # Empty turret ring: a raised collar and a soot-black hole.
    B.add(cyl(0.9, 0.86, 0.08, segs=20, bev=0.015), col, M((-0.15 * LX, 0.0, 1.43)))
    B.add(cyl(0.74, 0.74, 0.02, segs=20), flat((0.004, 0.0035, 0.003)), M((-0.15 * LX, 0.0, 1.465)))

    # Driver's hatch: dark opening, the plate blown open and buckled (two halves at different angles).
    B.add(box(0.46, 0.52, 0.03), flat((0.005, 0.004, 0.004)), M((1.15 * LX, 0.45, 1.39)))
    hinge = Vector((1.15 * LX, 0.71, 1.41))
    B.add(box(0.46, 0.27, 0.05, bev=0.012), burnt(rust_amt=1.4), M(hinge, (-1.95, 0.0, 0.1)) @ M((0, -0.135, 0)))
    B.add(box(0.46, 0.27, 0.05, bev=0.012), burnt(rust_amt=1.4),
          M(hinge, (-1.95, 0.0, 0.1)) @ M((0, -0.27, 0), (0.55, 0.1, 0.0)) @ M((0, -0.13, 0)))

    # Engine deck: louvres, one warped.
    for i, x in enumerate((-1.95 * LX, -1.7 * LX, -1.45 * LX)):
        B.add(box(0.14, 1.4, 0.05, bev=0.01), col, M((x, 0.0, 1.4 + (0.03 if i == 1 else 0)), (0.0 if i != 1 else 0.12, 0.0, 0.0)))
    # Front tow hooks and a mudguard stub.
    for y in (-0.7, 0.7):
        B.add(box(0.16, 0.12, 0.16, bev=0.02), col, M((2.3 * LX, y, 0.62)))

    # --- intact side (+Y in Blender = three.js -Z): full track loop, road wheels with two missing --------------
    pts, step = track_path(44)
    for (x, z, a) in pts:
        B.add(box(step * 0.86, TRACK_W, 0.07), track_col(), M((x, TRACK_Y, z), (0.0, -a, 0.0)))
    for x in WHEEL_X:
        if x in (0.77, -0.77):
            continue  # missing road wheels: the bare stub axle shows
        B.add(cyl(0.3, 0.3, 0.26, segs=10), burnt(rust_amt=1.3), M((x, TRACK_Y - 0.17, 0.33), (math.pi / 2, 0, 0)))
        B.add(cyl(0.3, 0.3, 0.26, segs=10), burnt(rust_amt=1.3), M((x, TRACK_Y + 0.17, 0.33), (math.pi / 2, 0, 0)))
    for x in (0.77, -0.77):
        B.add(cyl(0.06, 0.06, 0.5, segs=6), flat(RUST_DARK), M((x, TRACK_Y - 0.25, 0.33), (math.pi / 2, 0, 0)))
    for x in (TRACK_CX, -TRACK_CX):  # sprocket and idler
        B.add(cyl(0.36, 0.36, 0.5, segs=12, bev=0.02), burnt(rust_amt=1.2), M((x, TRACK_Y, TRACK_ZC), (math.pi / 2, 0, 0)))
    # fender over the intact track, dented
    B.add(box(4.7 * LX, 0.9, 0.05, bev=0.012), col, M((0.0, TRACK_Y, 0.97), (0.0, 0.0, 0.0)))

    # --- broken side (-Y = three.js +Z): lower run only, the rest thrown off and lying flat ---------------------
    ty = -TRACK_Y
    pts, step = track_path(44)
    for (x, z, a) in pts:
        if z < TRACK_ZC - TRACK_R + 0.01 and x < 1.2 * LX:   # bottom run still under the rear half
            B.add(box(step * 0.86, TRACK_W, 0.07), track_col(), M((x, ty, z), (0.0, -a, 0.0)))
    for (x, z, a) in pts:  # rear arc still wrapped round the idler
        if x < -TRACK_CX and z > TRACK_ZC - TRACK_R + 0.01:
            B.add(box(step * 0.86, TRACK_W, 0.07), track_col(), M((x, ty, z), (0.0, -a, 0.0)))
    # the thrown run: leaves the hull near the front and lies on the ground curving outwards and forwards
    px, py, heading = 1.35 * LX, ty, 0.0
    for i in range(14):
        heading += 0.13 + 0.03 * math.sin(i * 1.7)
        lift = 0.035 + (0.06 if i in (5, 6) else 0.0)  # a link riding up over another
        B.add(box(step * 0.86, TRACK_W, 0.07), track_col(),
              M((px, py - 0.25 - 0.06 * i, lift), (0.04 * math.sin(i), 0.0 if i not in (5, 6) else -0.2 * (1 if i == 5 else -1), -heading * 0.55)))
        px += step * math.cos(heading * 0.55)
        py -= step * math.sin(heading * 0.55)
    # road wheels: two left on, one fallen flat on the ground beside the hull, the others gone
    for x in (-2.3, -0.77):
        B.add(cyl(0.3, 0.3, 0.26, segs=10), burnt(rust_amt=1.3), M((x, ty + 0.17, 0.33), (math.pi / 2, 0, 0)))
    B.add(cyl(0.3, 0.3, 0.26, segs=10), burnt(rust_amt=1.3), M((0.77, ty - 0.17, 0.3), (math.pi / 2 + 0.25, 0, 0)))
    B.add(cyl(0.3, 0.3, 0.22, segs=10), burnt(rust_amt=1.5), M((0.7 * LX, ty - 1.15, 0.11), (0.12, 0.0, 0.0)))
    for x in (2.3, 1.53, 0.0, -1.53):
        B.add(cyl(0.06, 0.06, 0.4, segs=6), flat(RUST_DARK), M((x, ty + 0.2, 0.33), (math.pi / 2, 0, 0)))
    B.add(cyl(0.36, 0.36, 0.5, segs=12, bev=0.02), burnt(rust_amt=1.2), M((-TRACK_CX, ty, TRACK_ZC), (math.pi / 2, 0, 0)))
    B.add(cyl(0.36, 0.30, 0.42, segs=10, bev=0.02), burnt(rust_amt=1.2), M((TRACK_CX, ty, TRACK_ZC - 0.05), (math.pi / 2 - 0.3, 0, 0)))
    # fender: rear half torn away, front half folded up
    B.add(box(2.2 * LX, 0.9, 0.05, bev=0.012), col, M((-1.2 * LX, ty, 0.97)))
    B.add(box(1.7 * LX, 0.9, 0.05, bev=0.012), col, M((1.0 * LX, ty + 0.4, 0.97), (0.55, 0.12, 0.0)) @ M((0.0, -0.45, 0.0)))

    # loose debris
    for (x, y, s, r) in ((2.9, -2.3, 0.22, 0.3), (-2.8, -2.6, 0.16, 1.2), (1.9, 2.4, 0.12, 2.0), (-0.6, -3.1, 0.18, 0.7)):
        B.add(ico(s, 0), burnt(rust_amt=1.5), M((x * LX, y, s * 0.45), (r, r * 0.7, r * 1.3), (1.6, 1.0, 0.55)))

    return B.to_object(shift=Vector((0, 0, -HULL_Y0)))


def build_turret():
    """Origin at the turret's centre. Built 2.35 x 1.95 x 0.85, then scaled to real size; cupola hatch blown open."""
    B = Builder("wreck_turret")
    col = burnt(world_z_offset=1.82)
    bot = [(1.175, -0.62), (1.175, 0.62), (0.55, 0.975), (-1.0, 0.975), (-1.175, 0.75), (-1.175, -0.75), (-1.0, -0.975), (0.55, -0.975)]
    bm = bmesh.new()
    lo = [bm.verts.new((x, y, -0.425)) for x, y in bot]
    mid = [bm.verts.new((x * 1.0, y * 1.0, 0.05)) for x, y in bot]
    hi = [bm.verts.new((x * 0.86 - 0.05, y * 0.84, 0.425)) for x, y in bot]
    n = len(bot)
    bm.faces.new(lo[::-1])
    bm.faces.new(hi)
    for ra, rb in ((lo, mid), (mid, hi)):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new([ra[i], ra[j], rb[j], rb[i]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6 and e.verts[0].co.z > 0.4], cuts=1)
    for v in bm.verts:  # blast-warped roof
        if v.co.z > 0.4:
            v.co.z -= 0.06 * max(0.0, noise.noise(v.co * 1.3 + Vector((2, 2, 2))))
    bevel(bm, 0.03, min_angle=0.3)
    B.add(bm, col)
    # gun mantlet and a stub of the barrel collar
    B.add(box(0.3, 0.7, 0.42, bev=0.03), col, M((1.3, 0.0, -0.02)))
    B.add(cyl(0.27, 0.27, 0.25, segs=10, bev=0.015), col, M((1.5, 0.0, -0.02), (0.0, math.pi / 2, 0.0)))
    # commander's cupola, its hatch blown open and bent back
    B.add(cyl(0.32, 0.3, 0.2, segs=12, bev=0.015), col, M((-0.35, 0.42, 0.48)))
    B.add(cyl(0.22, 0.22, 0.01, segs=12), flat((0.004, 0.0035, 0.003)), M((-0.35, 0.42, 0.585)))
    B.add(cyl(0.3, 0.3, 0.05, segs=12, bev=0.01), burnt(world_z_offset=1.82, rust_amt=1.5),
          M((-0.65, 0.42, 0.6), (0.0, 1.9, 0.3)) @ M((0.3, 0.0, 0.0)))
    # stowage bin on the rear, crushed
    B.add(box(0.35, 1.5, 0.4, bev=0.02), col, M((-1.3, 0.0, -0.05), (0.08, 0.1, 0.0)))
    # smoke dischargers (some missing)
    for (y, k) in ((0.65, 0), (0.75, 1), (-0.7, 0)):
        B.add(cyl(0.06, 0.06, 0.3, segs=6), col, M((0.85, y * 1.15, 0.2), (0.0, math.pi / 2 - 0.5, 0.3 * k)))
    return B.to_object(scale=(TURRET_SX, TURRET_SY, 1.0))


def build_barrel():
    """Origin at the breech, along +X, built 3.6 long and stretched to BARREL_LEN, bent down past the middle."""
    B = Builder("wreck_barrel")
    pts, radii = [], []
    bend = math.radians(9.0)
    for i, s in enumerate((0.0, 0.35, 0.7, 1.4, 1.7, 1.85, 2.0, 2.6, 3.2, 3.4, 3.6)):
        if s <= 1.7:
            p = Vector((s, 0.0, 0.0))
        else:
            d = s - 1.7
            p = Vector((1.7 + d * math.cos(bend), 0.0, -d * math.sin(bend)))
        r = 0.22 - 0.05 * (s / 3.6)
        if 1.75 < s < 2.05:
            r += 0.06  # bore evacuator
        if s >= 3.35:
            r += 0.045  # muzzle
        pts.append(p)
        radii.append(r)
    bm = tube(pts, radii, segs=10)
    B.add(bm, burnt(world_z_offset=1.75, rust_amt=1.4))
    B.add(cyl(0.11, 0.11, 0.02, segs=10), flat((0.004, 0.0035, 0.003)), M(pts[-1] + Vector((0.005, 0, 0)), (0.0, math.pi / 2 + bend, 0.0)))
    return B.to_object(scale=(BARREL_LEN / 3.6, 1.0, 1.0))


def build_scorch():
    """Irregular scorch mark, about 4.6 m across, alpha fading to the rim."""
    B = Builder("scorch")
    bm = bmesh.new()
    segs = 28
    rings = (0.0, 0.35, 0.68, 1.0)
    vs = []
    for ri, rr in enumerate(rings):
        ring = []
        for k in range(segs if ri else 1):
            a = 2 * math.pi * k / segs
            rad = 4.3 * rr * (1.0 + 0.22 * noise.noise(Vector((math.cos(a) * 1.4, math.sin(a) * 1.4, 0.5))))
            ring.append(bm.verts.new((rad * math.cos(a) * 1.5, rad * math.sin(a), 0.0)))
        vs.append(ring)
    for k in range(segs):
        bm.faces.new([vs[0][0], vs[1][k], vs[1][(k + 1) % segs]])
    for ri in range(1, len(rings) - 1):
        for k in range(segs):
            k2 = (k + 1) % segs
            bm.faces.new([vs[ri][k], vs[ri + 1][k], vs[ri + 1][k2], vs[ri][k2]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    def fn(p, n):
        d = math.hypot(p.x / 1.5, p.y) / 4.3
        g = noise.noise(p * 0.9 + Vector((5, 1, 0)))
        a = 0.88 * (1 - smooth(0.25, 1.0, d)) * (0.85 + 0.15 * g)
        c = mix((0.006, 0.005, 0.004), (0.035, 0.024, 0.015), smooth(0.2, 0.9, d + 0.2 * g))
        return c + (max(0.0, a),)
    B.add(bm, fn)
    return B.to_object()


# ---------------------------------------------------------------------------------------------------------------
# Fallen soldier: lying on the back, head to +X, head turned a little to one side, one arm across the body, one
# knee fallen outwards. Stylised and chunky like the live troop; no injuries, no blood.
# ---------------------------------------------------------------------------------------------------------------
SKIN = (0.42, 0.25, 0.17)
BOOT = (0.022, 0.020, 0.018)
BELT = (0.055, 0.040, 0.025)
RIFLE = (0.035, 0.036, 0.040)
WHITE = (1.0, 1.0, 1.0)
TROUSER = (0.72, 0.72, 0.72)
HELMET = (0.82, 0.82, 0.82)


def build_soldier():
    T = Builder("soldier_tint")
    S = Builder("soldier_base")

    def shade(c, k=0.85):
        # a little ambient occlusion toward the ground so the figure reads at a distance
        return lambda p, n: tuple(ci * (k + (1 - k) * smooth(0.05, 0.45, p.z)) for ci in c)

    # torso (jacket): flattened, tapering toward the waist
    torso = tube([Vector((-0.05, 0, 0.25)), Vector((0.35, 0, 0.27)), Vector((0.75, 0, 0.28)), Vector((0.93, 0, 0.27))],
                 [0.3, 0.33, 0.36, 0.3], segs=12)
    bmesh.ops.scale(torso, vec=(1.0, 1.0, 0.62), verts=torso.verts, space=Matrix.Translation((0, 0, -0.27)))
    T.add(torso, shade(WHITE))
    # collar
    T.add(cyl(0.17, 0.15, 0.1, segs=10), shade(WHITE), M((0.98, 0.0, 0.27), (0.0, math.pi / 2, 0.0)))
    # neck + head (skin), head turned 0.35 rad toward +Y
    S.add(cyl(0.11, 0.11, 0.16, segs=8), shade(SKIN), M((1.06, 0.0, 0.26), (0.0, math.pi / 2, 0.0)))
    head_c = Vector((1.3, 0.02, 0.25))
    turn = 0.35
    S.add(sphere(0.22, 12, 8), shade(SKIN), M(head_c, (turn, 0, 0), (1.12, 1.0, 0.95)))
    # nose hint (stylised, no features beyond this)
    S.add(sphere(0.045, 6, 4), shade(SKIN), M(head_c, (turn, 0, 0)) @ M((0.02, 0.0, 0.215)))
    # helmet: a dome over the top/back of the head with a short brim, strap in base colour
    helm = sphere(0.3, 14, 9)
    bmesh.ops.delete(helm, geom=[v for v in helm.verts if v.co.z < -0.02], context="VERTS")
    rim = [e for e in helm.edges if len(e.link_faces) == 1]
    ext = bmesh.ops.extrude_edge_only(helm, edges=rim)
    nv = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    for v in nv:
        v.co.x *= 1.14
        v.co.y *= 1.14
        v.co.z -= 0.035
    helm.normal_update()
    # dome axis points from the head toward +X (top of the head), tilted a little up and to the turned side
    T.add(helm, shade(HELMET), M(head_c + Vector((0.02, 0.0, 0.05)), (turn, math.pi / 2 - 0.55, 0.0)))
    S.add(tube([Vector((0, -0.2, 0)), Vector((0, 0, -0.2)), Vector((0, 0.2, 0))], [0.025, 0.025, 0.025], segs=5),
          flat(BELT), M(head_c, (turn, 0, 0)) @ M((0.05, 0, 0)))

    # belt
    S.add(cyl(0.32, 0.32, 0.1, segs=12), flat(BELT), M((0.0, 0.0, 0.25), (0.0, math.pi / 2, 0.0), (0.62, 1.0, 1.0)))

    # arms: left (+Y) relaxed out at the side, right (-Y) bent across the stomach
    def arm(sh, el, wr, hand_rot):
        T.add(limb(sh, el, 0.13, 0.12), shade(WHITE))
        T.add(sphere(0.125, 8, 6), shade(WHITE), M(el))
        T.add(limb(el, wr, 0.12, 0.105), shade(WHITE))
        S.add(sphere(0.1, 8, 6), shade(SKIN), M(Vector(wr) + (Vector(wr) - Vector(el)).normalized() * 0.08, hand_rot, (1.25, 0.85, 0.6)))
        T.add(sphere(0.135, 8, 6), shade(WHITE), M(sh))

    arm((0.85, 0.38, 0.27), (0.42, 0.66, 0.15), (0.02, 0.8, 0.11), (0.0, 0.0, 0.3))
    arm((0.85, -0.38, 0.27), (0.42, -0.52, 0.22), (0.3, -0.02, 0.5), (0.0, 0.3, 1.4))

    # legs: left straight and a little out, right knee bent and fallen outward
    def leg(hip, knee, ankle, toe_dir):
        T.add(limb(hip, knee, 0.19, 0.155), shade(TROUSER))
        T.add(sphere(0.155, 8, 6), shade(TROUSER), M(knee))
        T.add(limb(knee, ankle, 0.15, 0.125), shade(TROUSER))
        a = Vector(ankle)
        S.add(limb(a + Vector((0.08, 0, 0)), a - Vector((0.1, 0, 0)), 0.14, 0.135), flat(BOOT))
        tip = a + Vector(toe_dir).normalized() * 0.32
        S.add(limb(a - Vector((0.06, 0, 0)), tip, 0.12, 0.1), flat(BOOT))

    leg((-0.08, 0.19, 0.24), (-0.66, 0.3, 0.17), (-1.22, 0.36, 0.14), (-0.15, 0.35, 0.9))
    leg((-0.08, -0.19, 0.24), (-0.58, -0.58, 0.19), (-1.12, -0.42, 0.13), (-0.1, -0.85, 0.5))

    # rifle on the ground beside the left hand
    rm = M((-0.15, 1.12, 0.06), (0.0, 0.0, 0.35))
    S.add(box(1.05, 0.08, 0.1, bev=0.01), flat(RIFLE), rm)
    S.add(box(0.3, 0.07, 0.16, bev=0.01), flat((0.06, 0.035, 0.018)), rm @ M((-0.62, 0, -0.01)))
    S.add(box(0.08, 0.06, 0.16), flat(RIFLE), rm @ M((0.05, 0, -0.1)))
    S.add(cyl(0.025, 0.025, 0.45, segs=6), flat(RIFLE), rm @ M((0.72, 0, 0.02), (0.0, math.pi / 2, 0.0)))

    # built about 3.1 m from helmet to heel (the old troop's size); scaled uniformly to a real 1.8 m person
    k = SOLDIER_LEN / 3.1
    t = T.to_object(smooth=True, scale=(k, k, k))
    s = S.to_object(smooth=True, scale=(k, k, k))
    return t, s


# ---------------------------------------------------------------------------------------------------------------
def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def main():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    objs = [build_hull(), build_turret(), build_barrel(), build_scorch(), *build_soldier()]
    for ob in objs:
        print(f"[remnants] {ob.name}: {tri_count(ob)} triangles, {len(ob.data.vertices)} vertices")
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(OUT), export_format="GLB", use_selection=True,
                              export_vertex_color="ACTIVE", export_all_vertex_colors=False,
                              export_normals=False, export_texcoords=False, export_materials="NONE",
                              export_yup=True, export_apply=True, export_extras=False)
    print(f"[remnants] wrote {OUT} ({os.path.getsize(OUT)} bytes)")
    if PREVIEWS:
        import importlib.util
        spec = importlib.util.spec_from_file_location("remnant_previews", os.path.join(os.path.dirname(__file__), "remnant_previews.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.render_all({ob.name: ob for ob in objs}, PREVIEWS, HULL_Y0)


main()
