"""Helpers shared by the pipeline stages (run inside Blender)."""
import bpy
import numpy as np


def delete_masked_verts(basemesh):
    """Delete the basemesh vertices MPFB hides with MASK modifiers (helper geometry and
    skin under clothes) for real, and remove those modifiers: VRM/glTF has no masks."""
    n_bm = len(basemesh.data.vertices)
    mask_keep = None
    for mod in list(basemesh.modifiers):
        if mod.type == 'MASK':
            vg = basemesh.vertex_groups.get(mod.vertex_group)
            if vg is None:
                basemesh.modifiers.remove(mod)
                continue
            in_group = np.zeros(n_bm, dtype=bool)
            for v in basemesh.data.vertices:
                for g in v.groups:
                    if g.group == vg.index and g.weight > 0:
                        in_group[v.index] = True
                        break
            keep = ~in_group if mod.invert_vertex_group else in_group
            mask_keep = keep if mask_keep is None else (mask_keep & keep)
            basemesh.modifiers.remove(mod)
    if mask_keep is not None:
        delete_idx = [i for i in range(n_bm) if not mask_keep[i]]
        print("deleting", len(delete_idx), "masked verts of", n_bm)
        bpy.context.view_layer.objects.active = basemesh
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        for i in delete_idx:
            basemesh.data.vertices[i].select = True
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.delete(type='VERT')
        bpy.ops.object.mode_set(mode='OBJECT')
