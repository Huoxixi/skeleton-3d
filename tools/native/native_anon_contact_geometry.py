# SPDX-License-Identifier: GPL-3.0-only
"""Inspect actual posed hand surfaces, with the wrist attachment excluded from sleeve tests."""
import bpy
import numpy as np
from native_anon_hair_contact import points, transform_points, triangulate, tree_at
from native_anon_performance_mesh import DIGITS,SIDES


def surface(obj, graph):
    mesh = obj.evaluated_get(graph)
    return transform_points(points(mesh.data), mesh.matrix_world)


class RenderSurfaces:
    """Expose the subdivision of visible material surfaces used in the final picture."""
    def __init__(self, objects):
        self.changed = []
        for obj in objects:
            for mod in obj.modifiers:
                if mod.type == 'SUBSURF':
                    self.changed.append((mod, mod.show_viewport, mod.levels))
                    mod.show_viewport = mod.show_render
                    mod.levels = mod.render_levels
                elif mod.type == 'SOLIDIFY' and mod.name.startswith('OH_'):
                    self.changed.append((mod, mod.show_viewport, None))
                    mod.show_viewport = False
        bpy.context.view_layer.update()

    def restore(self):
        for mod, enabled, levels in self.changed:
            mod.show_viewport = enabled
            if levels is not None:
                mod.levels = levels
        bpy.context.view_layer.update()


def mesh_parts(scene, rig, skin):
    graph = bpy.context.evaluated_depsgraph_get()
    rest_pose = rig.data.pose_position
    rig.data.pose_position = 'REST'
    bpy.context.view_layer.update()
    evaluated = skin.evaluated_get(graph)
    triangles, _ = triangulate(evaluated.data)
    xyz = transform_points(points(evaluated.data), rig.matrix_world.inverted() @ evaluated.matrix_world)
    groups = [g.name for g in skin.vertex_groups]
    weights = np.zeros((len(xyz),2,6))
    for v in evaluated.data.vertices:
        for g in v.groups:
            name = groups[g.group]
            for side,suffix in enumerate(SIDES):
                if not name.endswith('.'+suffix):
                    continue
                if name=='手首.'+suffix:
                    weights[v.index,side,5]+=g.weight
                for k,prefix in enumerate(DIGITS):
                    if name.startswith(prefix):
                        weights[v.index,side,k]+=g.weight
    parts=[]
    for side,suffix in enumerate(SIDES):
        palm = rig.data.bones['手首.'+suffix].head_local
        axis = rig.data.bones['中指１.'+suffix].head_local - palm
        along = (xyz-np.asarray(palm)) @ np.asarray(axis)/axis.length_squared
        w = weights[:,side]
        face_weight=w[triangles].mean(1)
        hand=(face_weight.sum(1)>.55) & (along[triangles].mean(1)>.24)
        fingers=[triangles[(face_weight[:,k]>.55)&hand] for k in range(5)]
        # Palm interiors can be tested against the distal finger surfaces separately.
        interior=triangles[(face_weight[:,5]>.95)&hand]
        tips=[triangles[(face_weight[:,k]>.96)&hand] for k in range(5)]
        parts.append(dict(hand=triangles[hand],fingers=fingers,palm=interior,tips=tips))
    rest_body=triangles[(weights[triangles].sum((2,3)).mean(1)<.18)]
    rig.data.pose_position=rest_pose
    bpy.context.view_layer.update()
    return parts,rest_body


OBJECTS=('ano_face_clothes.001','ano_glassses','ano_dress shangban ','ano_dress xiaban','ano_hair','ano_face_clothes')
NAMES=('face','glasses','bodice','skirt','hair','sleeves','body','opposite_hand','between_fingers','finger_palm')


class ContactGeometry:
    def __init__(self,scene,rig):
        self.scene=scene
        self.rig=rig
        self.skin=scene.objects['ano_body.001']
        self.objects=[scene.objects[n] for n in OBJECTS]
        self.graph=bpy.context.evaluated_depsgraph_get()
        self.display=RenderSurfaces([self.skin,*self.objects])
        self.parts,self.body=mesh_parts(scene,rig,self.skin)
        self.tris=[triangulate(o.evaluated_get(self.graph).data)[0] for o in self.objects]
        for part in self.parts:
            part['ids']=np.unique(part['hand'])
            part['surface']=np.searchsorted(part['ids'],part['hand']).tolist()

    def restore(self):
        self.display.restore()

    def frame(self):
        xyz=surface(self.skin,self.graph)
        obs=[tree_at(surface(o,self.graph),t.tolist()) for o,t in zip(self.objects,self.tris)]
        obs.append(tree_at(xyz,self.body.tolist()))
        hands=[tree_at(xyz[part['ids']],part['surface']) for part in self.parts]
        return xyz,obs,hands

    def counts(self,xyz,obs,hands):
        counts=[]
        for j,part in enumerate(self.parts):
            hand=hands[j]
            inter=[len({a for a,_ in hand.overlap(t)}) for t in [*obs,hands[1-j]]]
            fingers=[tree_at(xyz[t].reshape(-1,3),np.arange(t.size).reshape(-1,3).tolist()) for t in part['fingers']]
            palm=tree_at(xyz,part['palm'].tolist())
            cross=0
            for k,finger in enumerate(fingers):
                for m in range(k+1,len(fingers)):
                    pairs=np.asarray(finger.overlap(fingers[m]),dtype=int)
                    if len(pairs):
                        a=part['fingers'][k][pairs[:,0]]
                        b=part['fingers'][m][pairs[:,1]]
                        shared=(a[:,:,None]==b[:,None,:]).any(axis=(1,2))
                        cross+=np.count_nonzero(~shared)
            folded=sum(len(tree_at(xyz,t.tolist()).overlap(palm)) for t in part['tips'])
            counts.append([*inter,cross,folded])
        return counts
