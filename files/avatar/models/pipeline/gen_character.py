"""Stage A: generate a character's base with MPFB2, save .blend, render preview.

The character is chosen by `-- --variant NAME` (see variants.py); default kaldera.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variants import current, work_dir

V = current()
WORK = work_dir(V)

import bpy, traceback

OUT_BLEND = WORK + f"/{V['name']}_stageA.blend"
OUT_PREVIEW = WORK + "/preview_stageA.png"

try:
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

    human_info = V["human_info"]

    settings = HumanService.get_default_deserialization_settings()
    settings["subdiv_levels"] = V["subdiv_levels"]

    basemesh = HumanService.deserialize_from_dict(human_info, settings)
    print("BASEMESH:", basemesh.name)

    # Smooth subdivide body suit & hair meshes before VRM bake so body silhouette has zero low-poly facets
    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue
        levels = [lv for key, lv in V["subdivide"].items() if key in obj.name.lower()]
        if levels:
            sub = obj.modifiers.new(name="SmoothSubdiv", type='SUBSURF')
            sub.levels = max(levels)
            sub.render_levels = sub.levels
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=sub.name)

    for obj in bpy.data.objects:
        print("OBJ:", obj.name, obj.type)

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # ---- preview render: head & shoulders, front ----
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    # find head height: use basemesh bound box top
    top = max((basemesh.matrix_world @ v.co).z for v in basemesh.data.vertices)
    cam.location = (0, -0.65, top - 0.12)
    cam.rotation_euler = (1.5708, 0, 0)
    cam_data.lens = 85

    key = bpy.data.objects.new("Key", bpy.data.lights.new("Key", 'AREA'))
    key.data.energy = 40; key.data.size = 1.0
    key.location = (0.6, -1.0, top + 0.1); key.rotation_euler = (1.2, 0, 0.5)
    scene.collection.objects.link(key)
    fill = bpy.data.objects.new("Fill", bpy.data.lights.new("Fill", 'AREA'))
    fill.data.energy = 15; fill.data.size = 1.5
    fill.location = (-0.7, -0.9, top - 0.1); fill.rotation_euler = (1.35, 0, -0.6)
    scene.collection.objects.link(fill)

    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 64
    scene.render.resolution_x = 768
    scene.render.resolution_y = 960
    scene.render.filepath = OUT_PREVIEW
    bpy.ops.render.render(write_still=True)
    print("DONE_OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
