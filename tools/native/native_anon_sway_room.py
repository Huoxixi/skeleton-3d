# SPDX-License-Identifier: GPL-3.0-only
"""Broaden the common lateral sway slightly, inside the existing clothing clearances."""
import shutil
from pathlib import Path
import bpy
import numpy as np
from native_anon_bound_hair import smooth_unit
from native_anon_hair_contact import points,transform_points,triangulate,tree_at

def room_for_sway(scene,rig,hair,path):
    cache=next(m for m in hair.modifiers if m.type=='MESH_CACHE' and m.show_render)
    source=Path(bpy.path.abspath(cache.filepath))
    path=Path(path).resolve();tmp=path.with_suffix('.pc2.part')
    shutil.copyfile(source,tmp)
    rest=transform_points(points(hair.data),rig.matrix_world.inverted()@hair.matrix_world)
    head=rig.data.bones['頭'].head_local.z
    unit=float(rest[:,2].max()-head)
    z=(rest[:,2]-head)/unit
    weight=smooth_unit((.98-z)/2.18)
    tips=(z<-1.0)&(z>-1.28)
    chest=rig.pose.bones['上半身2']; inverse=chest.bone.matrix_local.inverted()
    start,end=scene.frame_start,scene.frame_end
    shape=(end,len(rest),3)
    mapped=np.memmap(tmp,offset=32,dtype='<f4',mode='r+',shape=shape)
    verts=[];local_basis=[]
    for f in range(1,end+1):
        scene.frame_set(f)
        cm=rig.matrix_world@chest.matrix@inverse
        mat=cm.inverted()@hair.matrix_world
        xyz=transform_points(mapped[f-1,tips],mat)
        verts.append(np.median((xyz-rest[tips])[:,:2],axis=0))
        local_basis.append(np.asarray((hair.matrix_world.inverted()@cm).to_3x3())[:,:2])
    xy=np.asarray(verts);offset=np.clip((xy-np.median(xy[start-1:],axis=0))*[.19,.13],[-.034*unit,-.016*unit],[.034*unit,.016*unit])
    # All layers share this signal. Its gain rises continuously toward the ends.
    if end>=5:
        offset=np.column_stack([np.convolve(np.pad(v,2,mode='edge'),[.05,.19,.52,.19,.05],mode='valid') for v in offset.T])
    from native_anon_contact_geometry import RenderSurfaces
    obs=[scene.objects[n] for n in ('ano_face_clothes.001','ano_glassses','ano_dress shangban ','ano_face_clothes')]
    display=RenderSurfaces(obs)
    graph=bpy.context.evaluated_depsgraph_get()
    surfaces=[triangulate(o.evaluated_get(graph).data)[0].tolist() for o in obs]
    tris,polys=triangulate(hair.data)
    group=hair.vertex_groups['頭'].index
    mobile=np.array([1.-next((g.weight for g in v.groups if g.group==group),0.) for v in hair.data.vertices])
    active=mobile[tris].max(axis=1)>.23
    tris,polys=tris[active].tolist(),polys[active]
    def fit(i,factors):
        scene.frame_set(i+1)
        ax=local_basis[i]@offset[i];field=weight[:,None]*ax
        world=hair.matrix_world.inverted()
        obstacles=[]
        for ob,faces in zip(obs,surfaces):
            ob=ob.evaluated_get(graph);obstacles.append(tree_at(transform_points(points(ob.data),world@ob.matrix_world),faces))
        def counts(v):
            tree=tree_at(v,tris)
            return np.array([len({polys[a] for a,_ in tree.overlap(o)}) for o in obstacles])
        original=counts(mapped[i])
        for t in factors:
            if t<=0 or np.all(counts(mapped[i]+t*field)<=original):return t
        return 0.
    fractions=np.ones(end)
    try:
        for i in range(start-1,end):fractions[i]=fit(i,(1.,.65,.32,0.))
        # Taper on both sides of a contact; never raise a clearance budget.
        for step in (1,-1):
            for i in (range(1,end) if step==1 else range(end-2,-1,-1)):
                fractions[i]=min(fractions[i],fractions[i-step]+.21)
        for i in range(end):
            t=fractions[i]
            if 0<t<1:t=fit(i,(t,t*.5,0.))
            fractions[i]=t;mapped[i]+=t*weight[:,None]*(local_basis[i]@offset[i])
        mapped.flush()
    finally:
        del mapped
        display.restore();scene.frame_set(start)
    tmp.replace(path)
    cache.filepath=bpy.path.relpath(str(path));bpy.context.view_layer.update()
    return dict(lateral_span_before_after=[float(np.ptp(xy[start-1:,0])/unit),
                float(np.ptp((xy+fractions[:,None]*offset*np.median(weight[tips]))[start-1:,0])/unit)],
                peak_extra_head_units=float(np.max(np.linalg.norm(fractions[:,None]*offset,axis=1))/unit))
