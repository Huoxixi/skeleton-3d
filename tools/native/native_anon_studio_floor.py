# SPDX-License-Identifier: GPL-3.0-only
"""Give the ground a readable back edge, panel joints and heel/forefoot contact shadows."""
import bpy
import numpy as np
from native_anon_contact_geometry import RenderSurfaces,surface
from native_anon_sole import sole_patches


def back_panel(scene, name, z0, z1, y, rgb):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([(-62,y,z0),(62,y,z0),(62,y,z1),(-62,y,z1)],[],[(0,1,2,3)])
    obj=bpy.data.objects.new(name,mesh)
    scene.collection.objects.link(obj)
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value=(*rgb,1)
    shader.inputs['Emission Color'].default_value=(*rgb,1)
    shader.inputs['Emission Strength'].default_value=.34
    shader.inputs['Roughness'].default_value=.95
    mesh.materials.append(mat)


def finish_floor(scene,rig,shoe):
    floor=scene.objects['Dance floor']
    graph=floor.data.materials[0].node_tree
    shader=next(n for n in graph.nodes if n.type=='BSDF_PRINCIPLED')
    grid=next(n for n in graph.nodes if n.type=='MIX_RGB' and n.inputs[0].is_linked
              and n.inputs[0].links[0].from_node.type=='MATH'
              and n.inputs[0].links[0].from_node.operation=='MAXIMUM')
    grid.inputs[1].default_value=(.185,.239,.286,1)
    grid.inputs[2].default_value=(.119,.168,.201,1)
    for n in graph.nodes:
        if n.type=='MATH' and n.operation=='PINGPONG':
            axis=n.inputs[0].links[0].from_socket.name
            n.inputs[1].default_value=1.75 if axis=='X' else .61
        if n.type=='MATH' and n.operation=='LESS_THAN':
            n.inputs[1].default_value=.012
    back_panel(scene,'Studio back wall',0,42,7.8,(.12,.175,.224))
    back_panel(scene,'Studio skirting',0,.125,7.78,(.08,.113,.142))
    # Keep shadow ellipses centered under the actual subdivisions on both
    # ends of the shoe; heel shadows disappear independently during toe-off.
    display=RenderSurfaces([shoe])
    geom=graph.nodes.new('ShaderNodeNewGeometry')
    color=grid.outputs[0]
    tracks=[]
    try:
        deps=bpy.context.evaluated_depsgraph_get();patches=sole_patches(rig,shoe,deps)
        for frame in range(scene.frame_start,scene.frame_end+1):
            scene.frame_set(frame)
            xyz=surface(shoe,deps)
            tracks.append([[np.mean(xyz[idx],axis=0) for idx in ends[-2:]] for ends in patches])
    finally:
        display.restore()
    tracks=np.array(tracks)
    for j in range(2):
        for k in range(2):
            dist=graph.nodes.new('ShaderNodeVectorMath');dist.operation='DISTANCE'
            graph.links.new(geom.outputs['Position'],dist.inputs[0])
            fall=graph.nodes.new('ShaderNodeMapRange')
            fall.interpolation_type='SMOOTHERSTEP';fall.clamp=True
            fall.inputs['From Max'].default_value=.32 if k==0 else .27
            fall.inputs['To Min'].default_value=.83;fall.inputs['To Max'].default_value=0
            graph.links.new(dist.outputs['Value'],fall.inputs[0])
            power=graph.nodes.new('ShaderNodeMath');power.operation='MULTIPLY'
            graph.links.new(fall.outputs[0],power.inputs[0])
            mix=graph.nodes.new('ShaderNodeMixRGB');mix.inputs[2].default_value=(.014,.021,.027,1)
            graph.links.new(color,mix.inputs[1]);graph.links.new(power.outputs[0],mix.inputs[0]);color=mix.outputs[0]
            for f,pt in enumerate(tracks[:,j,k],start=scene.frame_start):
                dist.inputs[1].default_value=(pt[0],pt[1],0.)
                dist.inputs[1].keyframe_insert('default_value',frame=f)
                power.inputs[1].default_value=float(np.exp(-max(0.,pt[2])/.12))
                power.inputs[1].keyframe_insert('default_value',frame=f)
    graph.links.new(color,shader.inputs['Base Color'])
    scene.frame_set(scene.frame_start)
