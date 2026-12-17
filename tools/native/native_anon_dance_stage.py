# SPDX-License-Identifier: GPL-3.0-only
"""Move the native root from observed support, and transfer measured shot framing."""
import struct
from pathlib import Path
import bpy
import numpy as np
from mathutils import Quaternion,Vector
from native_anon_performance_mesh import camera_axes


def stabilized_feet(data):
    size=data['size']
    result=np.empty_like(data['feet'])
    for i,(feet,params) in enumerate(zip(data['feet'],data['camera'])):
        x,y,log_scale,roll=params;c,s=np.cos(roll),np.sin(roll)
        result[i]=(feet-size*(.5+np.array([x,y])))/np.exp(log_scale) @ np.array([[c,-s],[s,c]])+size*.5
    return result


def support_offsets(data,snapshot,span,aspect,fps):
    sole=snapshot['soles']
    feet=stabilized_feet(data)
    height=data['size'][1]; n=len(feet)
    for j in range(2):
        seen=np.flatnonzero(np.isfinite(feet[:,j,0]))
        for a,b in zip(seen,seen[1:]):
            if not 1<b-a<=round(.16*fps) or np.any(data['owners'][a:b+1]!=data['owners'][a]) or data['cuts'][a+1:b+1].any():continue
            if np.linalg.norm(feet[b,j]-feet[a,j])>.014*height:continue
            for i in range(a+1,b):
                feet[i,j]=feet[a,j]+(feet[b,j]-feet[a,j])*(i-a)/(b-a)
    speed=np.linalg.norm(np.diff(feet,axis=0),axis=-1)
    speed=np.vstack((speed[:1],speed))
    min_z=sole[:,:,:,2].min(2)
    clearance=np.maximum(min_z-np.min(min_z,axis=1,keepdims=True),0.)
    near=(min_z<.085)&(clearance<.08)
    valid=(speed<height*.006*30/fps)&near
    # Require multiple neighboring observations to qualify a stance.
    for j in range(2):
        valid[:,j]&=np.convolve(valid[:,j].astype(int),[1,1,1,1,1],mode='same')>=3 if n>=5 else False
    weights=np.zeros(n); step=np.zeros((n,2)); sides=np.full(n,-1,int)
    for i in range(1,n):
        opts=np.flatnonzero(valid[i]&valid[i-1])
        if not len(opts) or data['cuts'][i] or data['owners'][i]<0 or data['owners'][i]!=data['owners'][i-1]:continue
        score=speed[i,opts]/height+clearance[i,opts]*.065
        if sides[i-1]>=0:score+=(opts!=sides[i-1])*.0014
        j=opts[np.argmin(score)]
        z=np.maximum(sole[i,j,:,2]-min_z[i,j],sole[i-1,j,:,2]-min_z[i-1,j])
        contact=np.argsort(z)[:14]
        step[i]=-np.median(sole[i,j,contact,:2]-sole[i-1,j,contact,:2],axis=0)
        weights[i]=45.;sides[i]=j
    reference=np.zeros((n,2))
    # Native retargeting already carries screen-space center X; remove its camera component once.
    reference[:,0]=-data['camera'][:,0]*span/aspect*data['size'][0]/height
    targets=np.diff(reference,axis=0,prepend=reference[:1])
    targets[weights>0]=step[weights>0]
    screen_weight=np.where(weights>0,.018,.23); weight=np.where(weights>0,weights,1.6)
    weight[0]=0;weight[data['cuts']]=0
    # Banded least-squares stance solve with a weak reference during stance and a smooth release.
    diagonal=screen_weight+weight+np.r_[weight[1:],0]
    rhs=screen_weight[:,None]*reference+weight[:,None]*targets-np.vstack((weight[1:,None]*targets[1:],np.zeros((1,2))))
    upper=-weight[1:]
    for i in range(1,n):
        scale=upper[i-1]/diagonal[i-1];diagonal[i]-=scale*upper[i-1];rhs[i]-=scale*rhs[i-1]
    result=np.zeros_like(rhs);result[-1]=rhs[-1]/diagonal[-1]
    for i in range(n-2,-1,-1):result[i]=(rhs[i]-upper[i]*result[i+1])/diagonal[i]
    return result,sides,step


def contact_light(floor,tracks,first):
    graph=floor.data.materials[0].node_tree
    shader=next(n for n in graph.nodes if n.type=='BSDF_PRINCIPLED')
    color=shader.inputs['Base Color']
    base=color.links[0].from_socket
    geo=graph.nodes.new('ShaderNodeNewGeometry')
    result=base
    for j in range(2):
        delta=graph.nodes.new('ShaderNodeVectorMath');delta.operation='SUBTRACT'
        graph.links.new(geo.outputs['Position'],delta.inputs[0])
        scale=graph.nodes.new('ShaderNodeVectorMath');scale.operation='MULTIPLY';scale.inputs[1].default_value=(3.6,2.4,0)
        graph.links.new(delta.outputs[0],scale.inputs[0])
        length=graph.nodes.new('ShaderNodeVectorMath');length.operation='LENGTH'
        graph.links.new(scale.outputs[0],length.inputs[0])
        falloff=graph.nodes.new('ShaderNodeMapRange');falloff.interpolation_type='SMOOTHERSTEP';falloff.clamp=True
        falloff.inputs['From Max'].default_value=1.05;falloff.inputs['To Min'].default_value=.72;falloff.inputs['To Max'].default_value=0
        graph.links.new(length.outputs['Value'],falloff.inputs[0])
        power=graph.nodes.new('ShaderNodeMath');power.operation='MULTIPLY';graph.links.new(falloff.outputs[0],power.inputs[0])
        mix=graph.nodes.new('ShaderNodeMixRGB');mix.inputs[2].default_value=(.011,.018,.030,1)
        graph.links.new(result,mix.inputs[1]);graph.links.new(power.outputs[0],mix.inputs[0])
        result=mix.outputs[0]
        for i,vertices in enumerate(tracks[:,j]):
            z=vertices[:,2];low=vertices[z<=np.quantile(z,.23)]
            center=low.mean(0);center[2]=0
            delta.inputs[1].default_value=center;delta.inputs[1].keyframe_insert('default_value',frame=first+i)
            power.inputs[1].default_value=float(np.exp(-max(0.,z.min())/.13))
            power.inputs[1].keyframe_insert('default_value',frame=first+i)
    graph.links.new(result,color)


def preserve_baked_skirt(scene,skirt,cache):
    """Freeze the baked cloth output in object space before translating its parent."""
    from native_anon_hair_contact import points
    cache=Path(cache).resolve()
    mods=list(skirt.modifiers)
    cloth=next(i for i,m in enumerate(mods) if m.type=='CLOTH')
    following=[(m,m.show_viewport) for m in mods[cloth+1:]]
    start=scene.frame_current
    tmp=cache.with_suffix('.pc2.part')
    try:
        for m,_ in following:m.show_viewport=False
        with tmp.open('wb') as stream:
            stream.write(struct.pack('<12siiffi',b'POINTCACHE2\0',1,len(skirt.data.vertices),1.,1.,scene.frame_end))
            for f in range(1,scene.frame_end+1):
                scene.frame_set(f)
                mesh=skirt.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
                xyz=points(mesh)
                if len(xyz)!=len(skirt.data.vertices):raise ValueError('Cloth point count changed')
                stream.write(xyz.astype('<f4').tobytes())
        tmp.replace(cache)
    finally:
        for m,enabled in following:m.show_viewport=enabled
        scene.frame_set(start)
    for m in mods[:cloth+1]:m.show_viewport=m.show_render=False
    m=skirt.modifiers.new('Baked skirt in dancer space','MESH_CACHE')
    m.cache_format='PC2';m.filepath=bpy.path.relpath(str(cache));m.forward_axis='POS_Y';m.up_axis='POS_Z'
    m.frame_start=1.;m.interpolation='NONE'
    skirt.modifiers.move(len(skirt.modifiers)-1,0)


def apply_stage(scene,rig,snapshot,data):
    cam=scene.camera; floor=scene.objects['Dance floor']; first=scene.frame_start
    basis=camera_axes(cam)
    origin=np.asarray(cam.location).copy(); rotation=cam.rotation_euler.to_quaternion()
    span=cam.data.ortho_scale;aspect=scene.render.resolution_x/scene.render.resolution_y
    fps=scene.render.fps/scene.render.fps_base
    delta,stance,step=support_offsets(data,snapshot,span,aspect,fps)
    # The local model objects and their native caches share this parent. Keep the local poses intact.
    root=rig.parent
    if root is None:
        root=bpy.data.objects.new('Dance placement',None);scene.collection.objects.link(root);rig.parent=root
    root_base=np.asarray(root.location).copy()
    inv=np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
    cam.rotation_mode='QUATERNION'
    for i,params in enumerate(data['camera']):
        dx,dy,zoom,roll=params
        z=np.exp(zoom); frame=first+i
        rig_delta=np.r_[delta[i],-snapshot['lowest'][i] if abs(snapshot['lowest'][i])<.015 else 0.]
        root.location=root_base+inv@rig_delta
        root.keyframe_insert('location',frame=frame)
        cam.rotation_quaternion=rotation@Quaternion((0,0,1),float(roll))
        cam.data.ortho_scale=span/z
        screen_width=span/aspect*data['size'][0]/data['size'][1]
        live_axes=np.asarray(cam.rotation_quaternion.to_matrix())@np.diag([1.,-1.,-1.])
        cam.location=origin-live_axes[:,0]*screen_width*dx/z-live_axes[:,1]*(span/aspect)*dy/z
        cam.keyframe_insert('location',frame=frame);cam.keyframe_insert('rotation_quaternion',frame=frame)
        cam.data.keyframe_insert('ortho_scale',frame=frame)
    moved=snapshot['soles'].copy();moved[:,:,:,:2]+=delta[:,None,None,:]
    contact_light(floor,moved,first)
    scene.frame_set(first)
    return dict(placement=delta,stance=stance,desired=step)
